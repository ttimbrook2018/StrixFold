"""The card's dense linears on the packs' real tensors. test_dense.py FATBIN [decode|full|folds|pair|quick ...] (default: the first four; quick: one tensor; part=0/3: a third of them)
decode  every weight of the tensors read back through the production kernel (one-hot rows, the K split's partials) = the CPU decode, bit for bit
full    error against float64; a row's bits for 1..16 rows, any place, any neighbours; 20 repeats
folds   RoPE, bias, output and input types
pair    a group of 8 (wo_a 0-7) with the next rotation folded in, into wo_b: in two launches and in one (stress=N launches a row count)
expect=RE;RE  for a build broken on purpose: exit 0 only if every pattern matches a failed check and no other check failed"""
import re, sys, time
from common import *

cu = Cuda()
kit = Kit(cu, sys.argv[1])
what = sys.argv[2:] or ["decode", "full", "folds", "pair"]
pack = Pack()
rng = np.random.default_rng(7)
fails = []
ROWS = range(1, 17)


def check(name, ok, note=""):
    if not ok:
        fails.append(name)
        print("FAIL", name, note, flush=True)


# one tensor of every shape and width of a round, the split ones whole; wo_a from both ranks
NAMES = ["layers.12.attn.wq_a", "layers.0.attn.wq_a", "layers.12.attn.wkv", "layers.39.attn.wkv", "layers.12.attn.wq_b", "layers.0.attn.wq_b",
         "layers.12.attn.wo_a.slice.0", "layers.0.attn.wo_a.slice.3", ("layers.12.attn.wo_a.slice.4", 1), ("layers.39.attn.wo_a.slice.7", 1),
         "layers.12.attn.wo_b", "layers.39.attn.wo_b", "layers.8.attn.compressor.wkv", "layers.8.attn.compressor.wgate", "layers.20.attn.indexer.wq_b",
         "layers.20.attn.indexer.wk", "layers.12.ffn.shared_experts.w1", "layers.12.ffn.shared_experts.w3", "layers.12.ffn.shared_experts.w2",
         "layers.14.engram.wkv", ("head", 0), ("head", 1), "head"]


class Lin:
    def __init__(s, spec, need_w=True):
        s.name, rank = spec if isinstance(spec, tuple) else (spec, None)
        tr, s.suh, s.svh = pack.linear(s.name, rank is None, rank or 0)
        s.label = s.name + ("" if rank is None else f"@r{rank}")
        s.K, s.N, s.k2 = tr.shape[0] * 16, tr.shape[1] * 16, tr.shape[2] // 8
        s.W = decode(tr) if need_w else None
        s.gT, s.gsuh, s.gsvh = cu.up(strips(tr)), cu.up(s.suh), cu.up(s.svh)
        s.cnt = cu.up(np.zeros(s.N // 128, np.int32))
        s.bufs = [s.gT, s.gsuh, s.gsvh, s.cnt]

    def buf(s, n):
        s.bufs.append(cu.alloc(n))
        return s.bufs[-1]

    def run(s, x, xdt=BF16, ydt=F32, discard=1, **kw):
        M = x.shape[0]
        if not hasattr(s, "gx"):
            s.gx, s.gxh, s.gy, s.gz = s.buf(16 * 4 * s.K), s.buf(32 * s.K), s.buf(64 * s.N), s.buf(16 * max(sk_of(s.K, s.N), 2) * s.N * 4)
        cu.put(s.gx, x)
        cu.fill(s.gxh, 0xFF, 32 * s.K)
        cu.fill(s.gy, 0xFF, 64 * s.N)
        kit.rot_many(M, [(s.gx, s.K, xdt, s.gsuh, s.gxh, s.K)])
        kit.glinear(s.k2, M, [dict(xh=s.gxh, T=s.gT, svh=s.gsvh, y=s.gy, counters=s.cnt, K=s.K, N=s.N, y_dtype=ydt, **kw)], s.gz, discard)
        return cu.get(s.gy, (M, s.N), NP[ydt])

    def close(s):
        cu.sync()
        check(s.label + " counters left zero", not cu.get(s.cnt, (s.N // 128,), np.int32).any())
        for b in s.bufs:
            cu.free(b)


def t_decode(L):
    """xh = one-hot rows: split q's partial of row r is W[k] exactly, for the split holding k, and 0 elsewhere."""
    sk = max(sk_of(L.K, L.N), 2)
    if (L.K // 16) % sk:
        return
    xh, z, y = L.buf(32 * L.K), L.buf(16 * sk * L.N * 4), L.buf(64 * L.N)
    ks = np.arange(L.K) if L.N <= 8192 else np.unique(np.concatenate([np.arange(48), rng.integers(0, L.K, 144), np.arange(L.K - 16, L.K)]))
    ks = ks[:len(ks) // 16 * 16]
    bad = n = 0
    for i in range(0, len(ks), 16):
        k = ks[i:i + 16]
        a = np.zeros((16, L.K), np.float16)
        a[np.arange(16), k] = 1
        cu.put(xh, a)
        kit.glinear(L.k2, 16, [dict(xh=xh, T=L.gT, svh=L.gsvh, y=y, counters=L.cnt, K=L.K, N=L.N, y_dtype=F32, SK=sk)], z, 0)
        Z = cu.get(z, (sk, 16, L.N), np.float32)
        want = np.zeros_like(Z)
        want[k // (L.K // sk), np.arange(16)] = L.W[k].astype(np.float32)
        bad += int((Z != want).sum())
        n += 16 * L.N
    check(L.label + " decode", bad == 0, f"{bad} values differ")
    print(f"decode {L.label:36s} K {L.K} N {L.N} {L.k2 / 2} bits: {n} weights read back, {bad} differ", flush=True)


def t_full(L):
    x = rows_of(rng, 16, L.K)
    ref = exact(bf16_val(x), L.W, L.suh, L.svh)
    base = L.run(x)
    e = base - ref
    nrmse = np.sqrt((e ** 2).sum(1) / (ref ** 2).sum(1))
    check(L.label + " finite", np.isfinite(base).all())
    check(L.label + " nrmse", nrmse.max() < 1e-3, nrmse.max())     # numerics.json exl3.linear, fp16 rotated input
    bad = 0
    for M in ROWS:
        for t in range(3):                                          # the first rows; random rows in any order; among other rows
            pick = np.arange(M) if t == 0 else rng.permutation(16)[:M]
            xs = x[pick].copy()
            keep = np.ones(M, bool)
            if t == 2 and M > 1:
                keep = rng.random(M) < 0.5
                keep[rng.integers(M)] = True
                xs[~keep] = rows_of(rng, M, L.K)[~keep]
                xs[~keep] = bf16_bits(bf16_val(xs[~keep]) * 1000)
            y = L.run(xs)
            bad += int((y.view(np.uint32)[keep] != base.view(np.uint32)[pick[keep]]).any(1).sum())
    check(L.label + " row invariance", bad == 0, f"{bad} rows")
    rep = sum(L.run(x[:M]).tobytes() != base[:M].tobytes() for M in (3, 16) for _ in range(10))
    check(L.label + " repeats", rep == 0)
    print(f"full   {L.label:36s} SK {sk_of(L.K, L.N):2d} nrmse max {nrmse.max():.3e} mean {nrmse.mean():.3e} rows differing {bad} repeats differing {rep}", flush=True)


def rope_ref(y, cos, sin, pos, hd, rd):
    """on y fp32: the last rd columns of each head, pairs of the bf16 values, fused once (float64 is exact enough to round once)"""
    M, N = y.shape
    v = bf16_val(bf16_bits(y)).reshape(M, N // hd, hd)
    out = y.reshape(M, N // hd, hd).copy()
    xe, xo = v[..., hd - rd::2], v[..., hd - rd + 1::2]
    c, s = cos[pos][:, None], sin[pos][:, None]
    f = np.float32
    out[..., hd - rd::2] = (xe.astype(np.float64) * c - (xo * s).astype(f).astype(np.float64)).astype(f)
    out[..., hd - rd + 1::2] = (xe.astype(np.float64) * s + (xo * c).astype(f).astype(np.float64)).astype(f)
    return out.reshape(M, N)


def t_folds():
    # RoPE on wq_b, bf16 out
    L = Lin("layers.12.attn.wq_b", False)
    hd, rd, P = 512, 64, 4096
    th = np.outer(np.arange(P), 10000.0 ** (-np.arange(rd // 2) / (rd // 2)))
    cos, sin = np.cos(th).astype(np.float32), np.sin(th).astype(np.float32)
    pos = rng.integers(0, P, 16)
    gc, gs, gp = cu.up(cos), cu.up(sin), cu.up(pos.astype(np.int64))
    x = rows_of(rng, 16, L.K)
    plain = L.run(x)
    for M in (1, 3, 16):
        y = L.run(x[:M], ydt=BF16, rcos=gc, rsin=gs, rpos=gp, rhd=hd, rrd=rd)
        check(f"rope {M}", np.array_equal(y, bf16_bits(rope_ref(plain[:M], cos, sin, pos[:M], hd, rd))))
        check(f"bf16 {M}", np.array_equal(L.run(x[:M], ydt=BF16), bf16_bits(plain[:M])))
        check(f"fp16 {M}", np.array_equal(L.run(x[:M], ydt=F16), plain[:M].astype(np.float16)))
    # input types give the same bits for the same values; bias
    xv = bf16_val(x)
    check("fp32 input", np.array_equal(L.run(xv, xdt=F32), plain))
    xf = xv.astype(np.float16)
    check("fp16 input", np.array_equal(L.run(xf, xdt=F16), L.run(xf.astype(np.float32), xdt=F32)))
    bias = rng.standard_normal(L.N).astype(np.float16)
    yb = L.run(x, bias=cu.up(bias))
    check("bias", np.allclose(yb, plain.astype(np.float64) + bias, rtol=1e-6, atol=1e-5) and not np.array_equal(yb, plain))
    L.close()
    # heads narrower than a block: a head's own rotary suffix, twice in 128 columns; the tables end at the last position used
    L = Lin("layers.20.attn.indexer.wk", False)
    x = rows_of(rng, 16, L.K)
    plain = L.run(x)
    for hd, rd in ((64, 32), (64, 64), (128, 64)):
        for M in (1, 3, 16):
            q = pos[:M] % 7
            y = L.run(x[:M], ydt=BF16, rcos=cu.up(cos[:, :rd // 2]), rsin=cu.up(sin[:, :rd // 2]), rpos=cu.up(q.astype(np.int64)), rhd=hd, rrd=rd)
            check(f"rope heads of {hd}, {M}", np.array_equal(y, bf16_bits(rope_ref(plain[:M], cos[:, :rd // 2], sin[:, :rd // 2], q, hd, rd))))
    L.close()
    print("folds  RoPE, output and input types, bias: done", flush=True)


def t_pair(layer, k2=None):
    """wo_a's eight slices into u [M, 8192] and wo_b's rotated input, then wo_b; against rot_many of u, and one launch a slice.
    Then both in one launch: the bits of two, over poison and over another input's old rows, the rows' buffer 0, 8 or 24 bytes
    past a 512-byte boundary (a reader's sector then holds words of the next split too)."""
    A = [Lin((f"layers.{layer}.attn.wo_a.slice.{i}", i // 4), False) for i in range(8)]
    B = Lin(f"layers.{layer}.attn.wo_b", False)
    if k2 is None: k2 = A[0].k2
    check(f"layer {layer} is K2 {k2}", all(l.k2 == k2 for l in A + [B]))
    u, y, y2 = (cu.alloc(16 * 8192 * 4) for _ in range(3))
    xb, xb2 = (cu.alloc(16 * 8192 * 2 + 512) for _ in range(2))
    z, ctl = cu.alloc(16 * 4 * (16 * 8192 + 16 * 5120)), cu.up(np.zeros(66, np.int32))
    gx, xh = ([[cu.alloc(16 * 4096 * 2) for _ in A] for _ in range(2)] for _ in range(2))
    x = [[rows_of(rng, 16, 4096) for _ in A] for _ in range(2)]
    for t in range(2):
        for i in range(8):
            cu.put(gx[t][i], x[t][i])
    whole = np.concatenate([a.run(x[0][i], ydt=BF16) for i, a in enumerate(A)], 1)
    bad = runs = 0
    for M in range(1, 17):
        group = lambda t, dst: [dict(xh=xh[t][i], T=a.gT, svh=a.gsvh, y=u + i * 2048, ldy=8192, y_dtype=BF16, counters=a.cnt, K=4096, N=1024,
                                     rsuh=B.gsuh, rxh=dst, ldr=8192, roff=1024 * i) for i, a in enumerate(A)]
        last = lambda src, dst: [dict(xh=src, T=B.gT, svh=B.gsvh, y=dst, y_dtype=F32, counters=B.cnt, K=8192, N=5120)]
        want = []
        for t in (1, 0):
            kit.rot_many(M, [(gx[t][i], 4096, BF16, a.gsuh, xh[t][i], 4096) for i, a in enumerate(A)])
            kit.glinear(k2, M, group(t, xb), z)
            kit.rot_many(M, [(u, 8192, BF16, B.gsuh, xb2, 8192)])
            kit.glinear(k2, M, last(xb, y), z)
            kit.glinear(k2, M, last(xb2, y2), z)
            want.insert(0, cu.get(y, (M, 5120), np.uint32))
            check(f"wo_b, layer {layer}, {M}", np.array_equal(want[0], cu.get(y2, (M, 5120), np.uint32)))
            check(f"fold = rot_many, layer {layer}, {M}", np.array_equal(cu.get(xb, (M, 8192), np.uint16), cu.get(xb2, (M, 8192), np.uint16)))
        check(f"group of 8 = one launch each, layer {layer}, {M}", np.array_equal(cu.get(u, (M, 8192), np.uint16), whole[:M]))
        for i in range(STRESS if M <= 4 else STRESS // 4):
            t, rows = i & 1, xb2 + (0, 8, 24)[i % 3]
            if i % 8 == 7:
                cu.fill(xb2, 0x7E, 16 * 8192 * 2 + 512)
            cu.fill(y2, 0xFF, M * 5120 * 4)
            kit.glinear(k2, M, group(t, rows) + last(rows, y2), z, ctl=ctl)
            bad += not np.array_equal(cu.get(y2, (M, 5120), np.uint32), want[t])
            runs += 1
    check(f"pair = two launches, layer {layer}", bad == 0, f"{bad} of {runs}")
    check(f"pair leaves ctl zero, layer {layer}", not cu.get(ctl, (66,), np.int32).any())
    for p in [u, y, y2, xb, xb2, z, ctl] + sum(gx + xh, []):
        cu.free(p)
    for a in A + [B]:
        a.close()
    print(f"pair   layer {layer}, K2 {k2}: {runs} fused launches at 1-16 rows, {bad} differ from two launches", flush=True)


t0 = time.time()
if "decode" in what or "full" in what:
    part, parts = next((map(int, w[5:].split("/")) for w in what if w.startswith("part=")), (0, 1))
    for n in (NAMES[part::parts] if "quick" not in what else NAMES[:1]):
        L = Lin(n)
        if "decode" in what:
            t_decode(L)
        if "full" in what:
            t_full(L)
        L.close()
if "folds" in what:
    t_folds()
STRESS = next((int(w[7:]) for w in what if w.startswith("stress=")), 48)
if "pair" in what:
    t_pair(12)
    t_pair(0)
print(f"{len(fails)} failures, {time.time() - t0:.0f} s")
want = next((w[7:].split(";") for w in what if w.startswith("expect=")), None)
if want is None:
    sys.exit(bool(fails))
ok = all(any(re.search(p, f) for f in fails) for p in want) and all(any(re.search(p, f) for p in want) for f in fails)
print("caught, by the checks it should be" if ok else f"NOT caught as expected: wanted {want}, failed {sorted(set(fails))}")
sys.exit(not ok)
