#!/usr/bin/env python3
"""Generate HF reference embeddings for embedding parity regression tests.

Writes JSON golden fixtures to crates/embed/tests/fixtures/embed_parity_v1/.
Each fixture file contains the HF-computed embedding vector, the tokenizer
input_ids, pooling strategy, and prompt prefix used.

Run once to generate fixtures, then commit them. The Rust test
crates/embed/tests/embed_parity_vs_hf.rs loads these fixtures and compares
lattice's computed embeddings against them.

Usage:
    uv run --with transformers --with torch --with numpy \
        scripts/gen_embed_parity_goldens.py [--only <fixture.json>]

EmbeddingGemma 2 (opt in):
    With the versions in embeddinggemma2_snapshot() and LATTICE_EMBEDDINGGEMMA2_MODEL_DIR
    set to a local download, --only embeddinggemma_2.json writes the generic, query and
    passage fixtures together. The default run excludes all three.

Requirements:
    - Model weights in ~/.lattice/models/{slug}/ (for E5, Qwen)
    - BAAI/bge-small-en-v1.5 loaded from HF hub (cached automatically)
    - transformers, torch, numpy via uv
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

try:
    from transformers import AutoModel, AutoTokenizer
except ImportError:
    print("ERROR: transformers not installed. Run with:")
    print("  uv run --with transformers --with torch --with numpy scripts/gen_embed_parity_goldens.py")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Fixture inputs — fixed set so goldens are reproducible.
# These are the same inputs used by the Rust parity test.
# ---------------------------------------------------------------------------
INPUTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Pure Rust transformer inference engine.",
    "Café résumé naïve façade — Unicode test.",
    "   leading whitespace and    multiple    spaces   ",
    "短い日本語のテストです。",
]

# A paragraph longer than paraphrase-multilingual-MiniLM-L12-v2's reference limit
# (sentence-transformers max_seq_length 128), so its golden covers truncation.
PARAPHRASE_LONG_INPUT = " ".join(
    ["Retrieval quality depends on whether the document and the query are embedded under the same length limit."] * 12
)
# sentence_bert_config.json max_seq_length of the pinned checkpoint.
PARAPHRASE_MAX_SEQ_LENGTH = 128

HOME = os.environ["HOME"]
REPO_ROOT = Path(__file__).parent.parent
FIXTURE_DIR = REPO_ROOT / "crates" / "embed" / "tests" / "fixtures" / "embed_parity_v1"


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm < 1e-9:
        return vec
    return vec / norm


BGE_SMALL_EN_V15_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


def generate_bge_small_goldens() -> list[dict]:
    """
    BAAI/bge-small-en-v1.5: CLS-token pooling + L2 normalize, no prompt prefix.

    Reference: https://huggingface.co/BAAI/bge-small-en-v1.5
    "Use the CLS token embedding and normalize to unit length."
    """
    model_id = "BAAI/bge-small-en-v1.5"
    revision = BGE_SMALL_EN_V15_REVISION
    print(f"Loading {model_id}@{revision} from HF hub...")

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModel.from_pretrained(model_id, revision=revision)
    model.eval()

    print(f"  model type: {type(model).__name__}, hidden_size: {model.config.hidden_size}")

    goldens = []
    for text in INPUTS:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            outputs = model(**inputs)
        # CLS token = position 0
        cls_vec = outputs.last_hidden_state[0, 0].numpy()
        embedding = l2_normalize(cls_vec)

        goldens.append({
            "model_id": model_id,
            "source_revision": revision,
            "pooling": "cls",
            "prompt_prefix": "",
            "input": text,
            "input_ids": inputs["input_ids"][0].tolist(),
            "embedding": embedding.tolist(),
            "embedding_dim": len(embedding),
        })
        print(f"  [{len(goldens)}/5] '{text[:40]}...' → dim={len(embedding)}, norm={np.linalg.norm(embedding):.6f}")

    return goldens


def generate_e5_small_goldens() -> list[dict]:
    return generate_e5_goldens("multilingual-e5-small")


def generate_e5_base_goldens() -> list[dict]:
    """multilingual-e5-base is an XLM-RoBERTa checkpoint, so it needs its config.json."""
    return generate_e5_goldens("multilingual-e5-base")


def generate_e5_goldens(slug: str) -> list[dict]:
    """
    intfloat/multilingual-e5-*: mean pooling + L2 normalize, 'passage: ' prefix.

    Reference: https://huggingface.co/intfloat/multilingual-e5-small
    "For documents, prepend 'passage: ' before embedding."
    The query side uses 'query: ', but for this golden set we generate passage
    embeddings (matching what embed_passage() produces in lattice).
    """
    model_path = Path(HOME) / ".lattice" / "models" / slug
    if not (model_path / "model.safetensors").exists():
        print(f"ERROR: {slug} not found at {model_path}")
        print("Download it first: see scripts instructions")
        sys.exit(1)

    model_id = f"intfloat/{slug}"
    revision = source_revision_of(model_path)
    print(f"Loading {model_id} from {model_path} (source_revision={revision})...")

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModel.from_pretrained(str(model_path))
    model.eval()

    print(f"  model type: {type(model).__name__}, hidden_size: {model.config.hidden_size}")

    prompt_prefix = "passage: "
    goldens = []
    for text in INPUTS:
        prompted = prompt_prefix + text
        inputs = tokenizer(prompted, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            outputs = model(**inputs)

        # Masked mean pool
        last_hidden = outputs.last_hidden_state  # [1, seq_len, hidden]
        attention_mask = inputs["attention_mask"].unsqueeze(-1).float()  # [1, seq_len, 1]
        pooled = (last_hidden * attention_mask).sum(dim=1) / attention_mask.sum(dim=1)
        mean_vec = pooled[0].numpy()
        embedding = l2_normalize(mean_vec)

        goldens.append({
            "model_id": model_id,
            "source_revision": revision,
            "pooling": "mean",
            "prompt_prefix": prompt_prefix,
            "input": text,
            "input_ids": inputs["input_ids"][0].tolist(),
            "embedding": embedding.tolist(),
            "embedding_dim": len(embedding),
        })
        print(f"  [{len(goldens)}/5] '{text[:40]}...' → dim={len(embedding)}, norm={np.linalg.norm(embedding):.6f}")

    return goldens


def find_hf_cache_snapshot(model_id: str) -> Path | None:
    """Return the first existing snapshot dir for a HF model ID, or None."""
    # e.g. "sentence-transformers/all-MiniLM-L6-v2"
    # → "~/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/<hash>/"
    slug = "models--" + model_id.replace("/", "--")
    snapshots_dir = Path(HOME) / ".cache" / "huggingface" / "hub" / slug / "snapshots"
    if snapshots_dir.exists():
        children = sorted(snapshots_dir.iterdir())
        if children:
            return children[-1]  # latest snapshot
    return None


def source_revision_of(model_path: Path) -> str:
    """Best-effort provenance for a golden's `source_revision` field.

    HF cache snapshot dirs are named after the exact commit they were
    resolved from (`snapshots/<sha>/`), so that directory name doubles as a
    revision pin. `.lattice/models/<slug>/` snapshots carry no such marker —
    lattice's own downloader resolves against a mutable ref by design (see
    issue #1100) — so record that plainly rather than inventing a revision.
    """
    if model_path.parent.name == "snapshots" and len(model_path.name) == 40:
        return model_path.name
    return f"unpinned:{model_path}"


def generate_all_minilm_l6_v2_goldens() -> list[dict]:
    """
    sentence-transformers/all-MiniLM-L6-v2: mean pooling + L2 normalize, no prompt prefix.

    Reference: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
    "Map sentences & paragraphs to a 384-dimensional dense vector space."
    WordPiece tokenizer (BERT-base-uncased style), mean pooling with attention mask.
    """
    model_id = "sentence-transformers/all-MiniLM-L6-v2"
    # Use the HF cache snapshot for full tokenizer config; weights are there too.
    model_path = find_hf_cache_snapshot(model_id)
    if model_path is None or not (model_path / "model.safetensors").exists():
        # Fallback: .lattice/models/ (weights only — will fail without tokenizer config)
        model_path = Path(HOME) / ".lattice" / "models" / "all-minilm-l6-v2"
        if not (model_path / "model.safetensors").exists():
            print(f"ERROR: all-MiniLM-L6-v2 not found in HF cache or .lattice/models/")
            sys.exit(1)

    revision = source_revision_of(model_path)
    print(f"Loading {model_id} from {model_path} (source_revision={revision})...")

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModel.from_pretrained(str(model_path))
    model.eval()

    print(f"  model type: {type(model).__name__}, hidden_size: {model.config.hidden_size}")

    prompt_prefix = ""
    goldens = []
    for text in INPUTS:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            outputs = model(**inputs)

        # Masked mean pool (sentence-transformers convention)
        last_hidden = outputs.last_hidden_state  # [1, seq_len, hidden]
        attention_mask = inputs["attention_mask"].unsqueeze(-1).float()  # [1, seq_len, 1]
        pooled = (last_hidden * attention_mask).sum(dim=1) / attention_mask.sum(dim=1)
        mean_vec = pooled[0].numpy()
        embedding = l2_normalize(mean_vec)

        goldens.append({
            "model_id": model_id,
            "source_revision": revision,
            "pooling": "mean",
            "prompt_prefix": prompt_prefix,
            "input": text,
            "input_ids": inputs["input_ids"][0].tolist(),
            "embedding": embedding.tolist(),
            "embedding_dim": len(embedding),
        })
        print(f"  [{len(goldens)}/5] '{text[:40]}...' → dim={len(embedding)}, norm={np.linalg.norm(embedding):.6f}")

    return goldens


def generate_paraphrase_multilingual_minilm_l12_v2_goldens() -> list[dict]:
    """
    sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2: mean pooling + L2 normalize.

    Reference: https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
    "Maps sentences & paragraphs to a 384 dimensional dense vector space."
    SentencePiece tokenizer (XLM-R style), mean pooling with attention mask, no prompt prefix.
    """
    model_id = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    # Use the HF cache snapshot for full tokenizer config; weights are there too.
    model_path = find_hf_cache_snapshot(model_id)
    if model_path is None or not (model_path / "model.safetensors").exists():
        # Fallback: .lattice/models/
        model_path = Path(HOME) / ".lattice" / "models" / "paraphrase-multilingual-minilm-l12-v2"
        if not (model_path / "model.safetensors").exists():
            print(f"ERROR: paraphrase-multilingual-MiniLM-L12-v2 not found in HF cache or .lattice/models/")
            sys.exit(1)

    revision = source_revision_of(model_path)
    print(f"Loading {model_id} from {model_path} (source_revision={revision})...")

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModel.from_pretrained(str(model_path))
    model.eval()

    print(f"  model type: {type(model).__name__}, hidden_size: {model.config.hidden_size}")

    prompt_prefix = ""
    goldens = []
    paraphrase_inputs = INPUTS + [PARAPHRASE_LONG_INPUT]
    for text in paraphrase_inputs:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=PARAPHRASE_MAX_SEQ_LENGTH)
        with torch.no_grad():
            outputs = model(**inputs)

        # Masked mean pool (sentence-transformers convention)
        last_hidden = outputs.last_hidden_state  # [1, seq_len, hidden]
        attention_mask = inputs["attention_mask"].unsqueeze(-1).float()  # [1, seq_len, 1]
        pooled = (last_hidden * attention_mask).sum(dim=1) / attention_mask.sum(dim=1)
        mean_vec = pooled[0].numpy()
        embedding = l2_normalize(mean_vec)

        goldens.append({
            "model_id": model_id,
            "source_revision": revision,
            "pooling": "mean",
            "prompt_prefix": prompt_prefix,
            "input": text,
            "input_ids": inputs["input_ids"][0].tolist(),
            "embedding": embedding.tolist(),
            "embedding_dim": len(embedding),
        })
        print(f"  [{len(goldens)}/{len(paraphrase_inputs)}] '{text[:40]}...' → dim={len(embedding)}, norm={np.linalg.norm(embedding):.6f}")

    return goldens


def generate_qwen_goldens() -> list[dict]:
    """
    Qwen/Qwen3-Embedding-0.6B: last-token pooling + L2 normalize.

    Reference: https://huggingface.co/Qwen/Qwen3-Embedding-0.6B
    "Use last-token pooling." For queries, a task instruction is prepended.
    For documents (passage side), no prefix is used.

    We generate document embeddings (no prefix) here to match embed_passage()
    behavior (Qwen document_instruction() returns None).
    """
    model_path = Path(HOME) / ".lattice" / "models" / "qwen3-embedding-0.6b"
    if not (model_path / "model.safetensors").exists():
        print(f"ERROR: Qwen3-Embedding-0.6B not found at {model_path}")
        sys.exit(1)

    model_id = "Qwen/Qwen3-Embedding-0.6B"
    revision = source_revision_of(model_path)
    print(f"Loading {model_id} from {model_path} (source_revision={revision})...")

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModel.from_pretrained(str(model_path))
    model.eval()

    print(f"  model type: {type(model).__name__}")

    prompt_prefix = ""  # passage side for Qwen: no prefix (document_instruction() = None)
    goldens = []
    for text in INPUTS:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=8192)
        seq_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model(**inputs)

        # Last token pool (position = seq_len - 1).
        # Qwen3 outputs BFloat16 on CPU; cast to f32 before converting to numpy.
        last_token_vec = outputs.last_hidden_state[0, seq_len - 1].float().numpy()
        embedding = l2_normalize(last_token_vec)

        goldens.append({
            "model_id": model_id,
            "source_revision": revision,
            "pooling": "last_token",
            "prompt_prefix": prompt_prefix,
            "input": text,
            "input_ids": inputs["input_ids"][0].tolist(),
            "embedding": embedding.tolist(),
            "embedding_dim": len(embedding),
        })
        print(f"  [{len(goldens)}/5] '{text[:40]}...' → dim={len(embedding)}, norm={np.linalg.norm(embedding):.6f}")

    return goldens


def write_fixture(filename: str, goldens: list[dict]) -> None:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIXTURE_DIR / filename
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(goldens, f, indent=2, ensure_ascii=False)
    size_kb = out_path.stat().st_size / 1024
    print(f"Wrote {len(goldens)} goldens to {out_path} ({size_kb:.1f} KB)")


EG2_REVISION = "914f7f89142e33e77833254d9c9b90c3cef7303b"
EG2_FILES = {
    ".gitattributes": (1301, "bcdccfaa66bc1240c7192dbd374cfb39b695bb1d8ff6b7ce0113aa5e9ac21a44"),
    "1_Pooling/config.json": (90, "8759bdf7c77efc7df7723f64856a593c8943b71ee38baf2a88771fbaf78438f9"),
    "2_Normalize/config.json": (97, "cdb09dfca347a56aa2d691744e38d5ad3c7cbc2834e7181272b9a15328b82524"),
    "chat_template.jinja": (1016, "4b852efc0b9960283e735363331e6f325b33bc74bdbaa076f595bc4e9b94d85e"),
    "config_sentence_transformers.json": (1565, "031e56a498d33c349ab489a21885bcfe25b4fcba841149dc99e1e90d4a7c28f5"),
    "config.json": (4455, "b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3"),
    "model.safetensors": (1488915288, "197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79"),
    "modules.json": (413, "3d02572a0455b832de67fb8e63a54981bc7e8b46e337c95e917bd8122a533bfd"),
    "preprocessor_config.json": (511, "ea2ae257e901064abdd98dceb19f2b0da06af600bed15e0f99f5c85c37ee9d78"),
    "processor_config.json": (1788, "168f6a08522f3ce5dea596d94d003af2fd691742d4f41fe1f9d8cce76bfbf69c"),
    "README.md": (21730, "b677a0ee2818c36f091b65fd3d9b4baea9f04d53b02b49cae916c74bf9682037"),
    "sentence_bert_config.json": (747, "b1bcd9f2dce3ae863b359e87d0710b5dbc3314a59ecb4e2f97c7778fc8e4b228"),
    "tokenizer_config.json": (1599, "17bd5d6e9364ca49a534e1502076593317c298d4a663623091ed45388f004874"),
    "tokenizer.json": (32170510, "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4"),
    "tokenizer.model": (4689013, "e594c8a90eb08d8bda498ff4747977dc827ae0c3c56b5c0d41a605a22d02ef03"),
}
EG2_PROMPTS = {
    "embeddinggemma_2.json": "",
    "embeddinggemma_2_query.json": "task: search result | query: ",
    "embeddinggemma_2_passage.json": "title: none | text: ",
}


def embeddinggemma2_snapshot() -> Path:
    import hashlib
    from importlib.metadata import version

    import transformers

    if sys.version_info[:2] != (3, 12):
        raise ValueError("EmbeddingGemma 2 requires Python 3.12")
    for name, pin in {
        "transformers": "5.19.0",
        "torch": "2.14.1",
        "tokenizers": "0.23.3",
        "safetensors": "0.8.0",
        "numpy": "2.5.5",
    }.items():
        found = version(name)
        if found != pin:
            raise ValueError(f"expected {name}=={pin}, found {found}")

    # The wheel reports a version, not its source commit. Check both model files at
    # huggingface/transformers c4c4605f961877852b89b97478536bb3a26b6fd1.
    module = Path(transformers.__file__).parent / "models" / "embedding_gemma2"
    for name, digest in {
        "configuration_embedding_gemma2.py": "d85a68e7eac4c53ec3c95cc85b7b2907cbbed3f1f8ce3c3b5069dec891aefd01",
        "modeling_embedding_gemma2.py": "132d8714852fa8f0c376af797229e7b48fe94e0cf6cae6f6640681e934062923",
    }.items():
        if hashlib.sha256((module / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"unexpected transformers source for {name}")

    key = "LATTICE_EMBEDDINGGEMMA2_MODEL_DIR"
    root = Path(os.environ.get(key, ""))
    if not root.is_absolute() or not root.is_dir():
        raise ValueError(f"set {key} to the absolute path of the downloaded snapshot")
    records = root / ".cache" / "huggingface" / "download"
    paths = list(records.rglob("*.metadata"))
    if len(paths) < 14:
        raise ValueError("missing download records for EmbeddingGemma 2")
    for path in paths:
        name = path.relative_to(records).as_posix().removesuffix(".metadata")
        with path.open(encoding="utf-8") as record:
            if name not in EG2_FILES or record.readline().strip() != EG2_REVISION:
                raise ValueError(f"unexpected download revision for {name}")

    files = {p.relative_to(root).as_posix() for p in root.rglob("*")
             if not p.is_relative_to(root / ".cache") and p.is_file()}
    if files != EG2_FILES.keys():
        raise ValueError(f"unexpected snapshot files: {sorted(files ^ EG2_FILES.keys())}")
    for name, (size, digest) in EG2_FILES.items():
        with (root / name).open("rb") as f:
            if os.fstat(f.fileno()).st_size != size or hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"unexpected snapshot contents for {name}")
    return root


def embeddinggemma2_row(tokenizer, model, prefix: str, text: str) -> dict:
    prompted = prefix + text
    body = tokenizer.encode(prompted, add_special_tokens=False)
    inputs = tokenizer(prompted, return_tensors="pt", return_attention_mask=True)
    ids = inputs["input_ids"][0].tolist()
    mask = inputs["attention_mask"]
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    if (not body or bos in body or eos in body or len(ids) > 8192
            or any(i < 0 or i >= model.config.text_config.vocab_size for i in body)
            or inputs["input_ids"].shape != (1, len(ids))
            or ids != [bos, *body, eos] or mask.shape != (1, len(ids)) or not (mask == 1).all()):
        raise ValueError(f"expected unpadded BOS + body + EOS for {prompted!r}")

    hidden = model(input_ids=inputs["input_ids"], attention_mask=mask).last_hidden_state
    if hidden.shape != (1, len(ids), 768) or hidden.dtype != torch.float32:
        raise ValueError("expected one f32 vector of width 768 per token")
    # Every token is unmasked, including the prompt and both wrapping tokens.
    vector = torch.nn.functional.normalize(hidden.mean(dim=1), dim=-1)[0]
    norm = torch.linalg.vector_norm(vector).item()
    if not 1.0 - 1e-5 <= norm <= 1.0 + 1e-5:
        raise ValueError(f"invalid embedding norm for {prompted!r}")
    return {
        "model_id": "google/embeddinggemma-2",
        "source_revision": EG2_REVISION,
        "pooling": "mean",
        "prompt_prefix": prefix,
        "input": text,
        "input_ids": ids,
        "embedding": vector.tolist(),
        "embedding_dim": 768,
    }


def write_embeddinggemma2_fixtures() -> None:
    from tempfile import TemporaryDirectory

    root = embeddinggemma2_snapshot()
    options = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(root, **options)
    model, issues = AutoModel.from_pretrained(root, dtype=torch.float32, output_loading_info=True, **options)
    if any(issues.values()):
        raise ValueError(f"EmbeddingGemma 2 checkpoint mismatch: {issues}")
    model.cpu().eval()
    config = model.config.text_config
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    if model.config.model_type != "embedding_gemma2" or config.embedding_dim != 768:
        raise ValueError("unexpected EmbeddingGemma 2 config")
    if (bos is None or eos is None or bos == eos or bos != config.bos_token_id
            or config.eos_token_id not in (eos, [eos])):
        raise ValueError("inconsistent EmbeddingGemma 2 special tokens")
    if len(INPUTS) != 5 or len(set(INPUTS)) != 5:
        raise ValueError("expected five distinct inputs")

    with torch.inference_mode():
        rows = {
            name: [embeddinggemma2_row(tokenizer, model, prefix, text) for text in INPUTS]
            for name, prefix in EG2_PROMPTS.items()
        }
    if any(len({tuple(r["input_ids"]) for r in trio}) != 3 for trio in zip(*rows.values(), strict=True)):
        raise ValueError("expected distinct generic, query and passage token sequences")
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=FIXTURE_DIR) as staging:
        for name, group in rows.items():
            if (FIXTURE_DIR / name).is_dir():
                raise ValueError(f"expected a fixture file for {name}")
            data = json.dumps(group, ensure_ascii=False, indent=2, allow_nan=False)
            (Path(staging) / name).write_text(data, encoding="utf-8")
        for name in rows:
            (Path(staging) / name).replace(FIXTURE_DIR / name)
            print(f"Wrote {len(rows[name])} goldens to {FIXTURE_DIR / name}")


def main() -> None:
    print("=== Generating HF parity goldens ===")
    print(f"Fixture output dir: {FIXTURE_DIR}")
    print()

    # `--only <fixture.json>` regenerates one fixture and leaves the others untouched.
    if len(sys.argv) > 1:
        if len(sys.argv) != 3 or sys.argv[1] != "--only":
            sys.exit("usage: gen_embed_parity_goldens.py [--only <fixture.json>]")
        if sys.argv[2] == "embeddinggemma_2.json":
            write_embeddinggemma2_fixtures()
            return
        generators = {
            "multilingual_e5_base.json": generate_e5_base_goldens,
            "paraphrase_multilingual_minilm_l12_v2.json": generate_paraphrase_multilingual_minilm_l12_v2_goldens,
        }
        if sys.argv[2] not in generators:
            sys.exit(f"--only accepts: {', '.join(sorted([*generators, 'embeddinggemma_2.json']))}")
        write_fixture(sys.argv[2], generators[sys.argv[2]]())
        return

    # BGE-small-en-v1.5
    print("--- BGE-small-en-v1.5 (CLS + L2 norm, no prefix) ---")
    bge_goldens = generate_bge_small_goldens()
    write_fixture("bge_small_en_v15.json", bge_goldens)
    print()

    # multilingual-e5-small
    print("--- multilingual-e5-small (mean + L2 norm, 'passage: ' prefix) ---")
    e5_goldens = generate_e5_small_goldens()
    write_fixture("multilingual_e5_small.json", e5_goldens)
    print()

    # multilingual-e5-base (XLM-RoBERTa)
    print("--- multilingual-e5-base (mean + L2 norm, 'passage: ' prefix) ---")
    e5_base_goldens = generate_e5_base_goldens()
    write_fixture("multilingual_e5_base.json", e5_base_goldens)
    print()

    # all-MiniLM-L6-v2
    print("--- all-MiniLM-L6-v2 (mean + L2 norm, no prefix) ---")
    minilm_l6_goldens = generate_all_minilm_l6_v2_goldens()
    write_fixture("all_minilm_l6_v2.json", minilm_l6_goldens)
    print()

    # paraphrase-multilingual-MiniLM-L12-v2
    print("--- paraphrase-multilingual-MiniLM-L12-v2 (mean + L2 norm, no prefix) ---")
    paraphrase_goldens = generate_paraphrase_multilingual_minilm_l12_v2_goldens()
    write_fixture("paraphrase_multilingual_minilm_l12_v2.json", paraphrase_goldens)
    print()

    # Qwen3-Embedding-0.6B
    print("--- Qwen3-Embedding-0.6B (last-token + L2 norm, no prefix) ---")
    qwen_goldens = generate_qwen_goldens()
    write_fixture("qwen3_embedding_0_6b.json", qwen_goldens)
    print()

    print("=== Done. Fixture summary ===")
    for fname, goldens in [
        ("bge_small_en_v15.json", bge_goldens),
        ("multilingual_e5_small.json", e5_goldens),
        ("multilingual_e5_base.json", e5_base_goldens),
        ("all_minilm_l6_v2.json", minilm_l6_goldens),
        ("paraphrase_multilingual_minilm_l12_v2.json", paraphrase_goldens),
        ("qwen3_embedding_0_6b.json", qwen_goldens),
    ]:
        path = FIXTURE_DIR / fname
        size_kb = path.stat().st_size / 1024
        print(f"  {fname}: {len(goldens)} entries, {size_kb:.1f} KB, dim={goldens[0]['embedding_dim']}")

    print()
    print("Run the Rust regression test:")
    print("  cargo test -p lattice-embed --test embed_parity_vs_hf")


if __name__ == "__main__":
    main()
