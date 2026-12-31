#!/usr/bin/env python3
"""fixtures.py exact|broken [--arch 86|89]: sums whose right answer is known, and builds that are wrong on purpose.

  linears: rows with one to three nonzero inputs, so every column sum is exact to an ulp or two, large and of both signs; svh +-1, fp32
     out. The bound is the epilogue's own rounding, thousands of times below what losing the sums' part under bf16's last bit does.
     The fixture proves that of itself: the same outputs computed from bf16 sums must break the bound.
  index weights: dots that are exact in fp32 in any order, many on or one step beside a bf16 midpoint: compared bit for bit.
  broken builds: each must fail, in the check that is about its defect."""
import argparse, contextlib, io, sys
from pathlib import Path
import numpy as np
import fill as F                                                                                     # noqa: E402
from fill import H, W, X, RF, bf, b16, Buf, D, C, I64, F32                                           # noqa: E402

# what is wrong: (module, layer, a check that must be among the failures, the right text, the wrong one)
BROKEN = {
    "fill_mix leaves out a column": ("fill_mix", 5, "attn partial dots = HIP's order", "            unpack(xr[k + u], x);\n", "            unpack(xr[k + u], x);\n            if (k + u == 77 && c == 3) x[2] = 0.f;\n"),
    "fill_mix0 adds a tile twice": ("fill_mix", 0, "attn partial dots = HIP's order", "        mix_block(h, b / NB, b % NB, xs, ts);\n",
                                    "        mix_block(h, b / NB, b % NB, xs, ts);\n        if (b % NB == 7 && threadIdx.x == 5) gp<float>(a.part)[((int64_t)(b / NB * RB) * NB + 7) * 32 + 5] += ts[0][5][1];\n"),
    "one Sinkhorn step alone": ("fill_mix", 5, "attn comb", "        sinkhorn_row(a, row);\n", "        tf_ds_card_fill_finish_args b = a;\n        b.iters = 1;\n        sinkhorn_row(b, row);\n"),
    "a codebook step one fp16 ulp off": ("fill_gemm", 5, "attn.wq_a", "w[t][q] = decode2(v[2 * q], v[2 * q + 1]);\n", "w[t][q] = decode2(v[2 * q], v[2 * q + 1]) ^ (j == 5 && q == 1);\n"),
    "the epilogue's sums rounded to bf16 first": ("fill_gemm", 5, "attn.wo_b, rank 0's half", "float v[4] = {u.x, u.y, u.z, u.w};", "float v[4] = {bf16r(u.x), bf16r(u.y), bf16r(u.z), bf16r(u.w)};"),
    "a sum that depends on the cut": ("fill_gemm", 5, "cut ", "float v[4] = {u.x, u.y, u.z, u.w};", "float v[4] = {row == 0 && lane == 0 ? __uint_as_float(__float_as_uint(u.x) ^ 1u) : u.x, u.y, u.z, u.w};"),
    "the running sum not rescaled at one block": ("fill_attn", 5, "attention", "al_s[u][h] = alpha;", "al_s[u][h] = b == 4 && u == 1 ? 1.f : alpha;"),
    "the stream's floor ignored": ("fill_attn", 5, "attention", "floor = max(a.floor, (int64_t)0);", "floor = 0;"),
    "a pair's first row taken twice": ("fill_attn", 2, "pairs compressed", "    const float kk[2][4] =", "    k[1] = k[0];\n    const float kk[2][4] ="),
    "the ring's last row left out": ("fill_attn", 5, "cut ", "    if (i >= n) return;\n    gp<uint4>(a.ring)", "    if (i >= n - 1) return;\n    gp<uint4>(a.ring)"),
    "Engram's columns of rank 0 twice": ("fill_gemm", 1, "rotated for engram.wkv", "const int rank = c / 24;", "const int rank = 0;"),
    "decode's kernels, at these widths: the window's norm takes the wrong weight": ("attn", 5, "window rows", "gp<const uint2>(a.wk) + tid, w)", "gp<const uint2>(a.w) + tid, w)"),
    "a pair's position one too high": ("attn", 2, "latents stored", "gp<const int64_t>(a.gpos)[r]);", "gp<const int64_t>(a.gpos)[r] + 1);"),
    "an index weight's sum a step short": ("index", 2, "index weights", "j < 20; ++j", "j < 19; ++j"),
    "the score's relu gone": ("index", 2, "index scores", "d[s][e] = fmaxf(d[s][e], 0.f)", "d[s][e] = fmaxf(d[s][e], -1.f)"),
    "two of a list's ids swapped": ("index", 2, "selection", "return (int64_t)(t0 + j);", "return (int64_t)(t0 + (j ^ 1));"),
    "the Engram gate's sign lost": ("mix", 1, "Engram gate", "dot < 0.f ? mag : -mag", "mag"),
    "an input rotation's sign wrong": ("dense", 2, "rotated for idx wk", "load4(L.suh, F16, k, s);\n    rot128_in(v, s, lane);", "load4(L.suh, F16, k, s);\n    s[0] = -s[0];\n    rot128_in(v, s, lane);"),
    "a query's rotation a lane short": ("attn", 2, "index query", "if (lane >= 16) {\n        const int64_t t", "if (lane >= 17) {\n        const int64_t t"),
}


def linears(st, k):
    g, ok = np.random.default_rng(3), True
    for l, name in ((5, "attn.wo_a.slice.3"), (0, "attn.wo_a.slice.3"), (2, "attn.indexer.wk")):
        tr, _, _, K, N, b = st.linear(l, name)
        K2 = 2 * b
        M, w = 1000, X.decode(tr, b).astype(np.float64)
        x = np.zeros((M, K), np.float16)
        for r in range(M):
            at = g.choice(K, 1 + r % 3, False)
            x[r, at] = g.choice([-1, 1], at.size) * (1 + g.integers(0, 1024, at.size) / 1024) * 2. ** g.integers(-3, 3, at.size)
        sv = g.choice([-1., 1.], N).astype(np.float16)
        B = [Buf(a.nbytes, a) for a in (W.strips(tr), sv, x)] + [Buf(M * N * 4)]
        a, n = F.SS["tf_ds_exl3_gargs"](), C.c_int(0)
        k.sh.s_gemm_add(C.byref(a), C.byref(n), M, K, K, N, K2, B[0].p, B[1].p, B[2].p, K, B[3].p, N, F32)
        B[3].poison()
        H.launch(k.fn("fill_gemm", f"tf_ds_card_fill_gemm_k{K2}"), (n.value,), 256, (a,), 0, name); H.sync()
        got, y = B[3].down((M, N), np.float32), x.astype(np.float64) @ w
        size = np.repeat((np.abs(x.astype(np.float64)) @ np.abs(w)).reshape(M, -1, 128).sum(-1), 128, -1) / np.sqrt(128)
        e, bound = X.fwht(y) * sv, X.gamma(12) * size
        good = got.shape == e.shape and np.isfinite(got).all() and (np.abs(got - e) <= bound).all()
        lost = X.fwht(RF.bf16(y)) * sv
        proof = float((np.abs(lost - e) > bound).mean())
        small = int((np.abs(e) < 2. ** -9 * size).sum())
        ok &= good and proof > .9 and small > 0
        print(("PASS" if good and proof > .9 and small else "FAIL") + f" sparse sums, K2 {K2}: max error {float((np.abs(got - e) / bound).max()):.3f} of the bound; without the sums' low part {100 * proof:.1f} % of the outputs would break it; "
              f"{small} of {e.size} outputs cancel below 2^-9 of their terms")
        Buf.drop()
    return ok


def index_weights(k):
    g, M = np.random.default_rng(4), 1024
    at = np.sort(g.choice(D, 12, False))
    w, x = np.zeros((32, D), np.float16), np.zeros((M, D))
    w[:, at[0]] = g.choice([-1, 1], 32)
    w[:, at[1]] = 2. ** -8                                    # half a bf16 step of [1, 2)
    w[:, at[2:]] = g.choice([0, 0, -1, 1], (32, 10)) * 2. ** -g.integers(9, 15, (32, 10))
    x[:, at[0]] = 1 + g.integers(0, 128, M) / 128
    x[:, at[1:]] = g.choice([-1, 0, 1], (M, 11))
    e = x @ w.astype(np.float64).T
    assert (e == e.astype(np.float32)).all()
    want = b16(RF.bf16(e) * 0.015625)
    B = [Buf(M * D * 2, b16(x)), Buf(w.nbytes, w), Buf(M * 64)]
    B[2].poison()
    H.launch(k.fn("index", "tf_ds_card_index_wts"), (M, 4), 256, (B[0].p, I64(D), B[1].p, B[2].p, 0.015625), 0, "wts"); H.sync()
    got = B[2].down((M, 32), np.uint16)
    d = np.abs(np.abs(e - RF.bf16(e)) - X.ulp_bf16(e) / 2)
    ok = np.array_equal(got, want)
    print(("PASS" if ok else "FAIL") + f" exact index weights: {(got != want).sum()} of {want.size} differ in a bit; {(d == 0).sum()} ties, {((d > 0) & (d <= 2. ** -13)).sum()} within 2^-13 of one")
    Buf.drop()
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("exact", "broken")); ap.add_argument("--arch", default=F.H.SM[0]); ap.add_argument("--only", default="")
    o = ap.parse_args()
    only = [s for s in o.only.split(",") if s]
    if o.only and (o.what != "broken" or not only or any(s not in map(str, range(len(BROKEN))) for s in only)): ap.error(f"--only takes numbers from 0 to {len(BROKEN) - 1}, for broken")
    st, k = W.Store(), F.Kernels(o.arch)
    ok = linears(st, k) & index_weights(k) if o.what == "exact" else True
    caught = n = 0
    for i, (name, (mod, l, what, old, new)) in enumerate(BROKEN.items() if o.what == "broken" else ()):
        if only and str(i) not in only: continue
        with contextlib.redirect_stdout(io.StringIO()):
            _, m, _, bad = F.check(st, l, F.Kernels(o.arch, (f"fill-broken{i}", mod, [(old, new)])), 261746, False, [(768, 640, 640)])
        hit = any(b.startswith(what) for b in bad)
        caught, n = caught + hit, n + 1
        print(("PASS" if hit else "FAIL") + f" {name}, layer {l}: {len(bad)} of {m} checks fail" + (f", among them '{what}'" if hit else f", but not '{what}': {bad[:4]}"), flush=True)
    if n: print(f"{caught} of {n} broken builds caught")
    sys.exit(not (ok and caught == n))
