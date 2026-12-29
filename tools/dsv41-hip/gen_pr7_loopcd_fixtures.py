#!/usr/bin/env python3
"""Generate deterministic PR7 LoopCD-Hidden fixture cases and their manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

SEED = 7
HC = 4
D = 5120
OMEGA = 0.3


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


def loop_cd_out(final_bits, ref_bits, omega):
    """LoopCD-Hidden reference output over row-streams."""
    final_f32 = bf16_values(final_bits).reshape(-1, D)
    ref_f32 = bf16_values(ref_bits).reshape(-1, D)
    out = np.empty(final_f32.shape, dtype=np.uint16)
    omega64 = float(omega)
    for start in range(0, final_f32.shape[0], 128):
        end = min(final_f32.shape[0], start + 128)
        mf = final_f32[start:end].astype(np.float64)
        rf = ref_f32[start:end].astype(np.float64)
        pushed = omega64 * (mf - rf) + mf
        rms_f = np.sqrt(np.sum(mf * mf, axis=1) / D + 1e-6)
        rms_p = np.sqrt(np.sum(pushed * pushed, axis=1) / D + 1e-6)
        scale = rms_f / rms_p
        out[start:end] = bf16_bits((pushed * scale[:, None]).astype(np.float32))
    return out.reshape(final_bits.shape)


def gen_case(rng, rows):
    """Generate one LoopCD-Hidden fixture case."""
    final = rand_bf16(rng, (rows, HC, D), 1.0)
    ref = rand_bf16(rng, (rows, HC, D), 1.0)
    omega = np.array([OMEGA], dtype=np.float32)
    out = loop_cd_out(final, ref, omega[0])
    return {"final": final, "ref": ref, "omega": omega, "out": out}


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
    """Write PR7 fixture files and pr7_cases.json."""
    hazard = numpy_hazard()
    if hazard:
        raise SystemExit(hazard)
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="loop-fixtures")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = {}
    for rows in (1, 5, 2048):
        name = f"loopcd_{'t1' if rows == 1 else 'prefill' if rows == 5 else 'chunk'}"
        rng = np.random.default_rng([SEED, rows, seed_for(name)])
        tensors = gen_case(rng, rows)
        path = out / f"pr7_{name}_case.safetensors"
        write_safetensors(path, tensors)
        cases[name] = manifest_case(path, tensors)
    (out / "pr7_cases.json").write_text(json.dumps({"cases": cases}, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
