"""Compare lattice backward gradients with PyTorch autograd in float64.

Reads the case directories written by `e2_parity_dump.rs`, rebuilds each
forward in PyTorch from the same inputs, takes autograd gradients of
`sum(output * upstream)` (or of the scalar loss when no upstream is recorded),
and reports the normwise error max|lattice - reference| / max|reference| for
every gradient lattice wrote. Every recorded input is an autograd leaf, so a
gradient added on the Rust side is compared here without any change.

Usage:
    python3 e2_parity_compare.py CASES_DIR [--tol 1e-4] [--mutate]

Only the case directories listed in CASES_DIR/cases.txt (written by the dump
once every case is written) are compared. The list must be a regular file, not
a link, and every file a case names must be a plain file name inside its own
case directory; anything else stops the run.

`--mutate` negates every lattice gradient before comparing; in that mode each
row must fail, which shows the comparison can fail on this run's data.
Exit status is 0 when every row has the expected outcome and at least one row
was compared, 1 otherwise.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

DTYPES = {"f32": "<f4", "u32": "<u4"}
MANIFEST = "cases.txt"


def load(path, dtype="f32"):
    return np.fromfile(path, dtype=DTYPES[dtype])


def member(directory, name):
    """The entry `name` of `directory`, refusing anything but a plain name in it."""
    path = Path(name)
    if path.is_absolute() or len(path.parts) != 1 or path.name in (".", ".."):
        sys.exit(f"{directory}: {name!r} is not a plain name inside the directory")
    full = directory / path
    if full.is_symlink():
        sys.exit(f"{directory}: {name!r} is a symbolic link")
    return full


def member_file(directory, name):
    """The regular file `name` of `directory`; a link, a directory, a pipe or
    any other special file is refused, so reading it cannot leave the
    directory or block."""
    full = member(directory, name)
    if not full.is_file():
        sys.exit(f"{directory}: {name!r} is not a regular file")
    return full


def listed_cases(cases_dir):
    manifest = cases_dir / MANIFEST
    if not manifest.exists() and not manifest.is_symlink():
        sys.exit(f"{manifest} is missing; write the cases with e2_parity_dump first")
    manifest = member_file(cases_dir, MANIFEST)
    case_dirs = []
    for name in manifest.read_text().split():
        case_dir = member(cases_dir, name)
        if not case_dir.is_dir():
            sys.exit(f"case {name} is listed in {MANIFEST} but is not a directory")
        if not (case_dir / "meta.json").exists():
            sys.exit(f"case {name} is listed in {MANIFEST} but has no meta.json")
        member_file(case_dir, "meta.json")
        case_dirs.append(case_dir)
    return case_dirs


def linear(t, p):
    return t["w"] @ t["x"], {}


def lora(t, p):
    return p["scale"] * (t["b"] @ (t["a"] @ t["x"])), {}


def rmsnorm(t, p):
    x = t["x"]
    return x * t["w"] / torch.sqrt((x * x).mean() + p["eps"]), {}


def rope_rotate(z, cos, sin, rope_dim):
    half = rope_dim // 2
    z0 = z[..., :half]
    z1 = z[..., half:rope_dim]
    rest = z[..., rope_dim:]
    return torch.cat([z0 * cos - z1 * sin, z0 * sin + z1 * cos, rest], dim=-1)


def rope(t, p):
    return rope_rotate(t["x"], t["cos"], t["sin"], p["rope_dim"]), {}


def swiglu(t, p):
    gate = t["w_gate"] @ t["x"]
    up = t["w_up"] @ t["x"]
    m = torch.nn.functional.silu(gate) * up
    return t["w_down"] @ m, {"m": m}


def cross_entropy(t, p):
    cs = p["completion_start"]
    logits = t["logits"]
    targets = t["targets"].long()
    logp = torch.log_softmax(logits[cs:], dim=-1)
    picked = logp.gather(1, targets[cs:].unsqueeze(1))
    return -picked.sum() / (logits.shape[0] - cs), {}


def gqa(t, p):
    s, hd = p["seq_len"], p["head_dim"]
    nq, nkv, rd = p["num_q_heads"], p["num_kv_heads"], p["rope_dim"]
    sc, eps = p["lora_scale"], p["eps"]
    x = t["x"]
    qg = x @ t["w_q"].T + sc * (x @ t["lora_a_q"].T) @ t["lora_b_q"].T
    qg = qg.view(s, nq, 2, hd)
    q, gate = qg[:, :, 0, :], qg[:, :, 1, :]
    k = (x @ t["w_k"].T).view(s, nkv, hd)
    v = (x @ t["w_v"].T + sc * (x @ t["lora_a_v"].T) @ t["lora_b_v"].T).view(s, nkv, hd)

    def head_norm(z, w):
        return z * (1.0 + w) / torch.sqrt((z * z).mean(dim=-1, keepdim=True) + eps)

    q = head_norm(q, t["q_norm_w"])
    k = head_norm(k, t["k_norm_w"])
    cos = t["cos"].unsqueeze(1)
    sin = t["sin"].unsqueeze(1)
    q = rope_rotate(q, cos, sin, rd)
    k = rope_rotate(k, cos, sin, rd)
    groups = nq // nkv
    k = k.repeat_interleave(groups, dim=1)
    v = v.repeat_interleave(groups, dim=1)
    scores = torch.einsum("thd,shd->hts", q, k) / math.sqrt(hd)
    mask = torch.triu(torch.ones(s, s, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    ctx = torch.einsum("hts,shd->thd", probs, v) * torch.sigmoid(gate)
    return ctx.reshape(s, nq * hd) @ t["w_o"].T, {}


def gdn(t, p):
    s = p["seq_len"]
    nkh, nvh = p["num_key_heads"], p["num_value_heads"]
    kd, vd, ks = p["key_dim"], p["value_dim"], p["kernel_size"]
    sc = p["lora_scale"]
    x = t["x"]

    def proj(w, name):
        return x @ w.T + sc * (x @ t[f"lora_a_{name}"].T) @ t[f"lora_b_{name}"].T

    qkv = proj(t["w_qkv"], "qkv")
    z = proj(t["w_z"], "z")
    beta = torch.sigmoid(proj(t["w_b"], "b"))
    alpha = proj(t["w_a"], "a")
    g = torch.exp(-torch.exp(t["a_log"]) * torch.nn.functional.softplus(alpha + t["dt_bias"]))

    padded = torch.cat([torch.zeros(ks - 1, qkv.shape[1], dtype=qkv.dtype), qkv], dim=0)
    conv = torch.stack([(padded[i : i + ks] * t["conv_w"].T).sum(dim=0) for i in range(s)])
    c = torch.nn.functional.silu(conv)

    ratio = nvh // nkh
    q_total = nkh * kd
    states = [torch.zeros(kd, vd, dtype=x.dtype) for _ in range(nvh)]
    rows = []
    for i in range(s):
        heads = []
        for h in range(nvh):
            kh = h // ratio
            q = c[i, kh * kd : (kh + 1) * kd]
            k = c[i, q_total + kh * kd : q_total + (kh + 1) * kd]
            v = c[i, 2 * q_total + h * vd : 2 * q_total + (h + 1) * vd]
            q_hat = q / torch.sqrt((q * q).sum() + 1e-6)
            k_hat = k / torch.sqrt((k * k).sum() + 1e-6)
            prev = states[h]
            delta = (v - (prev.T @ k_hat) * g[i, h]) * beta[i, h]
            state = g[i, h] * prev + torch.outer(k_hat, delta)
            states[h] = state
            o = (state.T @ q_hat) * p["scale"]
            rms = torch.sqrt((o * o).mean() + p["rms_eps"])
            gate = torch.nn.functional.silu(z[i, h * vd : (h + 1) * vd])
            heads.append(o / rms * t["norm_w"] * gate)
        rows.append(torch.cat(heads))
    gated = torch.stack(rows)
    return gated @ t["w_out"].T + sc * (gated @ t["lora_a_out"].T) @ t["lora_b_out"].T, {}


FORWARDS = {
    "linear": linear,
    "lora": lora,
    "rmsnorm": rmsnorm,
    "rope": rope,
    "swiglu": swiglu,
    "cross_entropy": cross_entropy,
    "gqa": gqa,
    "gdn": gdn,
}


def normwise(lattice, reference):
    denom = float(np.max(np.abs(reference)))
    diff = float(np.max(np.abs(lattice - reference)))
    return diff / denom if denom > 0.0 else diff


def run_case(case_dir, tol, mutate):
    meta = json.loads(member_file(case_dir, "meta.json").read_text())
    forward = FORWARDS[meta["op"]]
    tensors = {}
    for name, spec in meta["inputs"].items():
        raw = load(member_file(case_dir, spec["file"]), spec["dtype"]).reshape(spec["shape"])
        if spec["dtype"] == "f32":
            tensors[name] = torch.tensor(raw.astype(np.float64), requires_grad=True)
        else:
            tensors[name] = torch.tensor(raw.astype(np.int64))
    out, inter = forward(tensors, meta["params"])
    for value in inter.values():
        value.retain_grad()
    if meta["upstream"] is None:
        loss = out
    else:
        up = load(member_file(case_dir, meta["upstream"]["file"])).reshape(meta["upstream"]["shape"])
        loss = (out * torch.tensor(up.astype(np.float64))).sum()
    loss.backward()

    targets = [(leaf, tensors[leaf], f) for leaf, f in meta["grads"].items()]
    targets += [(name, inter[name], f) for name, f in meta["intermediate_grads"].items()]
    rows = []
    for name, tensor, file in targets:
        reference = tensor.grad.detach().numpy().reshape(-1)
        got = load(member_file(case_dir, file)).astype(np.float64)
        if got.size != reference.size:
            rows.append((case_dir.name, name, float("nan"), "SIZE", False))
            continue
        if mutate:
            got = -got
        err = normwise(got, reference)
        passed = err <= tol
        expected = (not passed) if mutate else passed
        rows.append((case_dir.name, name, err, "PASS" if passed else "FAIL", expected))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cases_dir", type=Path)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--mutate", action="store_true")
    args = parser.parse_args()

    case_dirs = listed_cases(args.cases_dir)
    print(f"torch {torch.__version__}, cases {len(case_dirs)}, tol {args.tol}, mutate {args.mutate}")
    rows = []
    for case_dir in case_dirs:
        rows.extend(run_case(case_dir, args.tol, args.mutate))
    for case, name, err, verdict, _ in rows:
        print(f"{case:14} d{name:10} err={err:.3e} {verdict}")
    ok = bool(rows) and all(expected for *_, expected in rows)
    print(f"rows {len(rows)}, unexpected {sum(1 for *_, e in rows if not e)}, result {'OK' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
