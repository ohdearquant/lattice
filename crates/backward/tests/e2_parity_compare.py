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
import errno
import json
import math
import os
import stat
import sys
from pathlib import Path

import numpy as np
import torch

DTYPES = {"f32": "<f4", "u32": "<u4"}
MANIFEST = "cases.txt"


def load(data, dtype="f32"):
    return np.frombuffer(data, dtype=DTYPES[dtype])


def plain_name(label, name):
    """Refuse anything but a plain name inside a directory."""
    path = Path(name)
    if path.is_absolute() or len(path.parts) != 1 or path.name in (".", ".."):
        sys.exit(f"{label}: {name!r} is not a plain name inside the directory")


def open_case(root_fd, label, name):
    """Open the case directory `name` inside the directory open as `root_fd`.

    The directory is opened once, relative to `root_fd` and without following a
    link, and every later read goes through the returned descriptor, so a path
    swapped after this call cannot move a read outside the cases directory."""
    plain_name(label, name)
    try:
        return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd)
    except OSError as error:
        if error.errno == errno.ENOENT:
            sys.exit(f"case {name} is listed in {MANIFEST} but does not exist")
        sys.exit(f"case {name} is listed in {MANIFEST} but is not a directory: {error.strerror}")


def read_member(dir_fd, label, name):
    """The bytes of the regular file `name` in the directory open as `dir_fd`.

    The file is opened once, relative to `dir_fd`, without following a link and
    without blocking, and the open descriptor is checked before it is read, so
    a link, a directory, a pipe or any other special file is refused even if
    the name is replaced while the run is reading."""
    plain_name(label, name)
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    except OSError as error:
        if error.errno == errno.ENOENT:
            sys.exit(f"{label}: {name!r} is missing")
        sys.exit(f"{label}: {name!r} cannot be opened as a regular file: {error.strerror}")
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        sys.exit(f"{label}: {name!r} is not a regular file")
    with os.fdopen(fd, "rb") as handle:
        return handle.read()


def listed_cases(cases_dir):
    """The (name, descriptor) pairs of the cases named in the manifest."""
    try:
        root_fd = os.open(cases_dir, os.O_RDONLY | os.O_DIRECTORY)
    except OSError as error:
        sys.exit(f"{cases_dir}: cannot open as a directory: {error.strerror}")
    if MANIFEST not in os.listdir(root_fd):
        sys.exit(f"{cases_dir / MANIFEST} is missing; write the cases with e2_parity_dump first")
    manifest = read_member(root_fd, cases_dir, MANIFEST).decode()
    cases = []
    for name in manifest.split():
        case_fd = open_case(root_fd, cases_dir, name)
        if "meta.json" not in os.listdir(case_fd):
            sys.exit(f"case {name} is listed in {MANIFEST} but has no meta.json")
        cases.append((name, case_fd))
    return cases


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


def run_case(case, tol, mutate):
    case_name, case_fd = case
    label = f"case {case_name}"
    meta = json.loads(read_member(case_fd, label, "meta.json"))
    forward = FORWARDS[meta["op"]]
    tensors = {}
    for name, spec in meta["inputs"].items():
        raw = load(read_member(case_fd, label, spec["file"]), spec["dtype"]).reshape(spec["shape"])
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
        up = load(read_member(case_fd, label, meta["upstream"]["file"])).reshape(meta["upstream"]["shape"])
        loss = (out * torch.tensor(up.astype(np.float64))).sum()
    loss.backward()

    targets = [(leaf, tensors[leaf], f) for leaf, f in meta["grads"].items()]
    targets += [(name, inter[name], f) for name, f in meta["intermediate_grads"].items()]
    rows = []
    for name, tensor, file in targets:
        reference = tensor.grad.detach().numpy().reshape(-1)
        got = load(read_member(case_fd, label, file)).astype(np.float64)
        if got.size != reference.size:
            rows.append((case_name, name, float("nan"), "SIZE", False))
            continue
        if mutate:
            got = -got
        err = normwise(got, reference)
        passed = err <= tol
        expected = (not passed) if mutate else passed
        rows.append((case_name, name, err, "PASS" if passed else "FAIL", expected))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cases_dir", type=Path)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--mutate", action="store_true")
    args = parser.parse_args()

    cases = listed_cases(args.cases_dir)
    print(f"torch {torch.__version__}, cases {len(cases)}, tol {args.tol}, mutate {args.mutate}")
    rows = []
    for case in cases:
        rows.extend(run_case(case, args.tol, args.mutate))
    for case, name, err, verdict, _ in rows:
        print(f"{case:14} d{name:10} err={err:.3e} {verdict}")
    ok = bool(rows) and all(expected for *_, expected in rows)
    print(f"rows {len(rows)}, unexpected {sum(1 for *_, e in rows if not e)}, result {'OK' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
