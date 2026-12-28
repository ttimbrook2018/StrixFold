#!/usr/bin/env python3
"""Generate deterministic PR3 loop-adapter fixture cases and their manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

SEED = 122
HC = 4
D = 5120
ENTRY_RANK = 128
LORA_RANK = 16
LORA_SCALE = 2.0
WO_A_GROUPS = 4
WO_A_GIN = 4096
WO_A_GOUT = 1024
WO_B_K = 4096
W2_K = 1152
ROW_N = 5120
REP_K = 5120
REP_N = 1280
COL_K = 1280
COL_N = 16384


def bf16_bits(x):
    """Round float32 values to BF16 using the reference round-to-nearest-even rule."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    u = arr.view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_values(bits):
    """Decode BF16 bit patterns to float32 values."""
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def rand_bf16(rng, shape, sigma):
    """Draw deterministic BF16 values."""
    return bf16_bits(rng.normal(0.0, sigma, shape).astype(np.float32))


def rand_f32(rng, shape, sigma):
    """Draw deterministic float32 values."""
    return rng.normal(0.0, sigma, shape).astype(np.float32)


def dtype_name(arr):
    """Safetensors dtype label for an array."""
    if arr.dtype == np.float32:
        return "F32"
    if arr.dtype == np.uint16:
        return "BF16"
    raise ValueError(arr.dtype)


def write_safetensors(path, tensors):
    """Write one safetensors file from name-ordered arrays."""
    header = {}
    body = bytearray()
    for name, arr in tensors.items():
        data = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dtype_name(arr),
            "shape": list(arr.shape),
            "data_offsets": [len(body), len(body) + len(data)],
        }
        body.extend(data)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(body))


def seed_for(name):
    """Stable per-case seed from its name."""
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "little")


def manifest_case(path, tensors):
    """Manifest entry with every tensor's SHA-256."""
    sha = {name: hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest() for name, arr in tensors.items()}
    return {"file": path.name, "sha256": sha}


def lora_a(x_bits, a):
    """Reference LoRA A product over [rows, groups, k] inputs."""
    rows, groups, k = x_bits.shape
    t = np.empty((groups, rows, LORA_RANK), dtype=np.float32)
    a64 = a.astype(np.float64)
    for g in range(groups):
        for start in range(0, rows, 256):
            end = min(rows, start + 256)
            xg = bf16_values(x_bits[start:end, g, :]).astype(np.float64)
            t[g, start:end] = (xg @ a64[g]).astype(np.float32)
    return t


def lora_b_delta(t, b, scale, chunk=64):
    """Reference LoRA B local BF16 deltas: float64 multiply-add rounded once per step to f32 (tolerance-checked vs __fmaf_rn)."""
    groups, rows, rank = t.shape
    n = b.shape[2]
    delta = np.empty((rows, groups, n), dtype=np.uint16)
    for g in range(groups):
        for start in range(0, rows, chunk):
            end = min(rows, start + chunk)
            acc = np.zeros((end - start, n), dtype=np.float32)
            for i in range(rank):
                prod = t[g, start:end, i][:, None].astype(np.float64) * b[g, i, None, :].astype(np.float64)
                acc = (prod + acc.astype(np.float64)).astype(np.float32)
            v = (acc.astype(np.float64) * np.float64(scale)).astype(np.float32)
            delta[start:end, g, :] = bf16_bits(v)
    return delta


def oracle_out(base, delta):
    """Add a BF16 base and BF16 delta with one final BF16 rounding."""
    return bf16_bits(bf16_values(base) + bf16_values(delta))


def reduce_out(base, d0, d1):
    """Row-local reduction: base + bf16(delta0 + delta1)."""
    d = bf16_bits(bf16_values(d0) + bf16_values(d1))
    return bf16_bits(bf16_values(base) + bf16_values(d))


def gen_entry(rng, rows):
    """Entry transform fixture from independent reference arithmetic."""
    anchor = rand_bf16(rng, (rows, HC, D), 1.0)
    s = rand_bf16(rng, (rows, HC, D), 1.0)
    a = rand_f32(rng, (2 * D, ENTRY_RANK), 0.02)
    b = rand_f32(rng, (ENTRY_RANK, D), 0.02)
    gs = rand_f32(rng, (HC, D), 0.5)
    gm = rand_f32(rng, (HC, D), 0.5)
    nrows = rows * HC
    anchor_flat = anchor.reshape(nrows, D)
    s_flat = s.reshape(nrows, D)
    out_flat = np.empty((nrows, D), dtype=np.uint16)
    mid = np.empty((nrows, ENTRY_RANK), dtype=np.float32)
    stat = np.empty((nrows, 4), dtype=np.float32)
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    gs64 = gs.astype(np.float64)
    gm64 = gm.astype(np.float64)
    for start in range(0, nrows, 128):
        end = min(nrows, start + 128)
        ar = bf16_values(anchor_flat[start:end]).astype(np.float64)
        sr = bf16_values(s_flat[start:end]).astype(np.float64)
        sa = np.sum(ar * ar, axis=1)
        ss = np.sum(sr * sr, axis=1)
        ra = np.sqrt(sa / D + 1e-6)
        rs = np.sqrt(ss / D + 1e-6)
        ns = sr / rs[:, None]
        na = ar / ra[:, None]
        sn = np.sum(ns * ns, axis=1)
        rn = np.sqrt(sn / D + 1e-6)
        mid_b = (ns @ a64[:D] + na @ a64[D:]).astype(np.float32)
        stat_b = np.stack([ra, rs, rn, ra / rn], axis=1).astype(np.float32)
        mid[start:end] = mid_b
        stat[start:end] = stat_b
        av = bf16_values(anchor_flat[start:end])
        sv = bf16_values(s_flat[start:end])
        delta = (mid_b.astype(np.float64) @ b64).astype(np.float32)
        streams = np.arange(start, end) % HC
        rs_b = stat_b[:, 1].astype(np.float64)[:, None]
        q_b = stat_b[:, 3].astype(np.float64)[:, None]
        av64 = av.astype(np.float64)
        sv64 = sv.astype(np.float64)
        delta64 = delta.astype(np.float64)
        s_hat = (sv64 / rs_b) * q_b
        gated_s = np.tanh(gs64[streams]) * (s_hat - av64)
        gated_delta = gm64[streams] * delta64
        out_flat[start:end] = bf16_bits((av64 + gated_s + gated_delta).astype(np.float32))
    return {
        "anchor": anchor,
        "s": s,
        "a": a,
        "b": b,
        "gs": gs,
        "gm": gm,
        "mid": mid,
        "stat": stat,
        "out": out_flat.reshape(rows, HC, D),
    }


def gen_lora(rng, rows, k, n):
    """Replicated or column-parallel LoRA fixture."""
    x = rand_bf16(rng, (rows, k), 0.5)
    a = rand_f32(rng, (k, LORA_RANK), 0.05)
    b = rand_f32(rng, (LORA_RANK, n), 0.05)
    base = rand_bf16(rng, (rows, n), 1.0)
    t = lora_a(x.reshape(rows, 1, k), a.reshape(1, k, LORA_RANK))
    delta = lora_b_delta(t, b.reshape(1, LORA_RANK, n), LORA_SCALE)[:, 0, :]
    out = oracle_out(base, delta)
    return {
        "x": x,
        "a": a,
        "b": b,
        "base": base,
        "t": t[0],
        "delta": delta,
        "out": out,
    }


def gen_woa(rng, rows):
    """Grouped wo_a fixture."""
    x = rand_bf16(rng, (rows, WO_A_GROUPS, WO_A_GIN), 0.5)
    a = rand_f32(rng, (WO_A_GROUPS, WO_A_GIN, LORA_RANK), 0.05)
    b = rand_f32(rng, (WO_A_GROUPS, LORA_RANK, WO_A_GOUT), 0.05)
    base = rand_bf16(rng, (rows, WO_A_GROUPS, WO_A_GOUT), 1.0)
    t = lora_a(x, a)
    delta = lora_b_delta(t, b, LORA_SCALE)
    out = oracle_out(base, delta)
    return {
        "x": x,
        "a": a,
        "b": b,
        "base": base,
        "t": t,
        "delta": delta,
        "out": out,
    }


def gen_row_local(rng, rows, k):
    """Row-parallel wo_b or w2 fixture with two local deltas and their reduction."""
    x = rand_bf16(rng, (rows, k), 0.5)
    a0 = rand_f32(rng, (k, LORA_RANK), 0.05)
    a1 = rand_f32(rng, (k, LORA_RANK), 0.05)
    b = rand_f32(rng, (LORA_RANK, ROW_N), 0.05)
    base = rand_bf16(rng, (rows, ROW_N), 1.0)
    t0 = lora_a(x.reshape(rows, 1, k), a0.reshape(1, k, LORA_RANK))[0]
    t1 = lora_a(x.reshape(rows, 1, k), a1.reshape(1, k, LORA_RANK))[0]
    local0 = lora_b_delta(t0.reshape(1, rows, LORA_RANK), b.reshape(1, LORA_RANK, ROW_N), LORA_SCALE)[:, 0, :]
    local1 = lora_b_delta(t1.reshape(1, rows, LORA_RANK), b.reshape(1, LORA_RANK, ROW_N), LORA_SCALE)[:, 0, :]
    out = reduce_out(base, local0, local1)
    return {
        "x": x,
        "a0": a0,
        "a1": a1,
        "b": b,
        "base": base,
        "t0": t0,
        "t1": t1,
        "local0": local0,
        "local1": local1,
        "out": out,
    }


def numpy_hazard():
    """A message when this numpy build reuses the left operand as ufunc output, else None."""
    def probe():
        a = np.ones((512, 512), dtype=np.float64)
        return a * a is a
    if not probe():
        return None
    return (f"numpy {np.__version__} on Python {sys.version_info.major}.{sys.version_info.minor} reuses the left "
            "operand as ufunc output (temporary elision); run with numpy>=2 on a supported Python")


def main():
    """Write PR3 fixture files and pr3_cases.json."""
    hazard = numpy_hazard()
    if hazard:
        raise SystemExit(hazard)
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="loop-fixtures")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = {}
    specs = [("entry", "", gen_entry), ("rep", "", gen_lora), ("col", "", gen_lora), ("woa", "", gen_woa), ("wob", "", gen_row_local), ("w2", "", gen_row_local)]
    for kind, _label, _fn in specs:
        for rows in (1, 5, 2048):
            name = f"{kind}_{'t1' if rows == 1 else 'prefill' if rows == 5 else 'chunk'}"
            rng = np.random.default_rng([SEED, rows, seed_for(name)])
            if kind == "entry":
                tensors = gen_entry(rng, rows)
            elif kind == "rep":
                tensors = gen_lora(rng, rows, REP_K, REP_N)
            elif kind == "col":
                tensors = gen_lora(rng, rows, COL_K, COL_N)
            elif kind == "woa":
                tensors = gen_woa(rng, rows)
            elif kind == "wob":
                tensors = gen_row_local(rng, rows, WO_B_K)
            else:
                tensors = gen_row_local(rng, rows, W2_K)
            path = out / f"pr3_{name}_case.safetensors"
            write_safetensors(path, tensors)
            cases[name] = manifest_case(path, tensors)
    (out / "pr3_cases.json").write_text(json.dumps({"cases": cases}, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
