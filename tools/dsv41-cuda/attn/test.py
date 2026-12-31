#!/usr/bin/env python3
"""attn.cu against float64 (tools/dsv41-hip/tri/refs.py and t_attn.py's error bound), a row's bits at every row count
and among other rows, 20 repeats, the caches' bytes, positions and pool rows at the end of a 2,097,152-position pool, and
broken variants that must fail. Usage: test.py [86|89] [test names] (without a number: cuda.py's choice for the card). Real norms, sinks and rotations when TF_CARD_WEIGHTS
is set (../extract.py), else drawn ones."""
import sys
from pathlib import Path

import ml_dtypes
import numpy as np

import card as C
from card import SHAPE, Buf

sys.path.insert(0, str(C.REPO / "tools/dsv41-hip/tri"))
import refs as R  # noqa: E402

ROWS = (1, 2, 3, 4, 6, 8, 16)
N = 16  # the rows every test prepares; smaller launches take the first of them
POOL = 2097152
HD, H = 512, 64
SCALE = float(np.float32(512 ** -0.5))
EPS = 1e-20
rng = np.random.default_rng(29)
fails, count = [], 0


def rec(what, ok, **kw):
    global count
    count += 1
    if not ok:
        fails.append(what)
    print(f"[{'PASS' if ok else 'FAIL'}] {what} " + " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in kw.items()), flush=True)


def bits(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).view(np.uint16)


def val(b):
    return np.asarray(b, np.uint16).view(ml_dtypes.bfloat16).astype(np.float64)


def rand(shape, s=1.0):
    return bits(rng.standard_normal(shape) * s)


def ulp(a, p, emin):
    a = np.abs(a)
    e = np.floor(np.log2(np.where(a > 0, a, 1.0)))
    return np.where(a > 0, np.ldexp(1.0, (np.maximum(e, emin) - p).astype(int)), 2.0 ** (emin - p))


def ulp_bf16(a):
    return ulp(a, 7, -126)


def grade(got, exact, bound=None, u=ulp_bf16, frac=1e-2, rnd=R.bf16, max_ulp=1):
    """common.py's cmp_rounded: within max_ulp + half an output ulp of the exact value, or within a bound plus half an ulp; at most `frac` not nearest."""
    err = np.abs(got - exact)
    m = dict(nl2=float(np.linalg.norm(err) / np.linalg.norm(exact)), not_nearest=float(np.mean(got != rnd(exact))))
    if bound is None:
        m["max_ulp"] = float((err / u(exact)).max())
        ok = m["max_ulp"] <= max_ulp + 0.5
    else:
        m["err_over_allowed"] = float((err / (bound + 0.5 * u(np.abs(exact) + bound) * (1 + 2.0 ** -6))).max())
        ok = m["err_over_allowed"] <= 1
    return bool(ok and np.isfinite(got).all() and m["not_nearest"] <= frac), m


def ulp_f16(a):
    return ulp(a, 10, -14)


def rot_exact(v):
    """The rotation of v's 128-value blocks, and the bound of its fp32 butterflies (8 additions deep, one product)."""
    b = v.reshape(*v.shape[:-1], -1, 128)
    a = np.broadcast_to(np.abs(b).sum(-1, keepdims=True), b.shape) * gamma(9) / np.sqrt(128)
    return (b @ R.H128.T / np.sqrt(128)).reshape(v.shape), a.reshape(v.shape)


def gamma(m, u=2.0 ** -24):
    return m * u / (1 - m * u)


# ---- real tensors -----------------------------------------------------------------------------------------------------------
try:
    WEIGHTS = C.H.Weights()
except FileNotFoundError:
    WEIGHTS = None


def real(key):
    """A tensor of rank 0 by its name before the first |, or None."""
    return WEIGHTS and WEIGHTS(key)


def tables(pos, theta):
    """cos, sin fp32 [POOL, 32] with only the rows used filled in."""
    out = []
    for f in (np.cos, np.sin):
        b = Buf(POOL * 32 * 4)
        for p in sorted(set(int(x) for x in np.ravel(pos))):
            b.up(row(f, p, theta), p * 128)
        out.append(b)
    return out


def row(f, p, theta):
    return f(p / theta ** (np.arange(0, 64, 2) / 64)).astype(np.float32)


def rows_of(f, pos, theta):
    return np.stack([row(f, int(p), theta) for p in pos]).astype(np.float64)


# ---- the sparse attention -----------------------------------------------------------------------------------------------------
class Attn:
    """N rows of one layer kind: rows of several streams, one window still filling, the pool's last rows picked."""

    def __init__(s, picks, theta=10000.0):
        s.picks = picks
        s.ring_size, s.streams = 144, 4
        s.q = rand((N, H, HD), 0.35)
        sk = real("layers.2.attn.attn_sink" if picks else "layers.0.attn.attn_sink")
        s.sink = sk if sk is not None else rng.standard_normal(H).astype(np.float32) * 2
        s.pos = rng.integers(200, POOL - 200, N)
        s.pos[0], s.pos[1], s.pos[2] = POOL - 1, 37, POOL - 2
        s.ring = rand((s.ring_size * s.streams, HD))
        s.rbase = rng.integers(0, s.streams, N) * s.ring_size
        s.rbase[0] = (s.streams - 1) * s.ring_size
        s.cbase = np.where(np.arange(N) % 3 == 0, POOL // 2, rng.integers(0, 1000, N))
        s.b = dict(q=Buf.of(s.q), sink=Buf.of(s.sink), pos=Buf.of(s.pos), wsrc=Buf.of(s.ring), rbase=Buf.of(s.rbase), cbase=Buf.of(s.cbase))
        s.keys = []
        ws = val(s.ring)
        for r in range(N):
            wp = np.arange(s.pos[r] - 127, s.pos[r] + 1)
            s.keys.append([ws[wp[wp >= 0] % s.ring_size + s.rbase[r]]])
        if picks:
            # 1500 pool rows: the last ones, some low ones, the rest anywhere; the pool itself is poison
            at = np.unique(np.concatenate([np.arange(POOL - 700, POOL), np.arange(2000, 2300), rng.integers(4000, POOL - 1000, 500)]))
            mag = np.exp(rng.uniform(-1, 1, (len(at), 1)) - 6 * (rng.random((len(at), 1)) < 0.05))
            deq, codes, sc = R.fp4_quant_rows(val(rand((len(at), HD))) * 0.35 * mag, 16, True)
            deq = R.bf16(deq)
            packed = R.fp4_pack(codes)
            s.b["comp"], s.b["csc"] = Buf(POOL * 256), Buf(POOL * 32)
            for i, a in enumerate(at):
                s.b["comp"].up(packed[i], int(a) * 256)
                s.b["csc"].up(sc[i], int(a) * 32)
            s.idx = np.full((N, picks), -1, np.int64)
            for r in range(N):
                ok = np.nonzero(at >= s.cbase[r])[0]
                sel = np.sort(rng.choice(ok, picks))
                if r == 0:
                    sel[-1] = len(at) - 1  # the pool's very last row
                keep = rng.random(picks) > 0.1
                s.idx[r, keep] = at[sel[keep]] - s.cbase[r]
                s.keys[r].append(deq[sel[keep]])
            s.b["idx"] = Buf.of(s.idx)
        s.keys = [np.concatenate(k) for k in s.keys]
        s.suh = np.sign(rng.standard_normal(H * HD)).astype(np.float16)
        for g in range(8):
            x = real_suh(f"layers.0.attn.wo_a.slice.{g}")
            if x is not None:
                s.suh[g * 4096:(g + 1) * 4096] = x
        s.b["suh"] = Buf.of(s.suh)
        s.b["cos"], s.b["sin"] = tables(s.pos, theta)
        s.theta = theta
        s.ref()

    def ref(s):
        """t_attn.py's attn_ref: the exact output and the bound on the fp32 / bf16-p arithmetic."""
        qs = val(s.q)
        s.exact, s.bound = np.zeros((N, H, HD)), np.zeros((N, H, HD))
        sink = s.sink.astype(np.float64)
        for r in range(N):
            K = s.keys[r]
            sc = qs[r] @ K.T * SCALE
            ds = SCALE * gamma(HD) * (np.abs(qs[r]) @ np.abs(K).T) + gamma(2) * np.abs(sc)
            m = np.maximum(sc.max(1), sink)
            p = np.exp(sc - m[:, None])
            l = p.sum(1) + np.exp(sink - m)
            s.exact[r] = (p @ K) / l[:, None]
            s.bound[r] = (2.0 ** -8 + 4 * ds.max(1)[:, None] + gamma(K.shape[0] + 8)) * ((p @ np.abs(K)) / l[:, None])

    def buf(s, name, order, heads):
        a = {"q": s.q[:, :heads], "pos": s.pos, "rbase": s.rbase, "cbase": s.cbase, "idx": getattr(s, "idx", None)}[name]
        return Buf.of(a[order])

    def run(s, k, rows, order=None, rot=False, heads=H, grid=None):
        """(out, xh) of a launch pair of `rows` rows (the prepared rows `order`)."""
        order = np.arange(rows) if order is None else np.asarray(order)
        b = dict(s.b)
        for n in ("q", "pos", "rbase", "cbase") + (("idx",) if s.picks else ()):
            b[n] = s.buf(n, order, heads)
        scratch, out, xh = Buf(SHAPE["attn_scratch"](rows, heads)), Buf(rows * heads * HD * 2), Buf(rows * heads * HD * 2)
        kw = dict(codes=b["comp"], scales=b["csc"], idx=b["idx"], cbase=b["cbase"]) if s.picks else {}
        kw |= dict(cos=b["cos"], sin=b["sin"], suh=b["suh"], xh=xh, flags=1) if rot else {}
        kw |= dict(q=b["q"], ring=b["wsrc"], pos=b["pos"], rbase=b["rbase"], sink=b["sink"], scores=scratch, out=out, rows=rows, heads=heads,
                   ring_size=s.ring_size, n_idx=s.picks, gh=8, scale=SCALE)
        k.run("attn_score", SHAPE["attn_score_grid"](rows, heads, s.picks), **kw)
        k.run("attn_value", SHAPE["attn_value_grid"](rows, heads), **kw)
        return out.np((rows, heads, HD), np.uint16), xh.np((heads // 8, rows, 8, HD), np.uint16) if rot else None


def real_suh(p):
    k = next((k for k in WEIGHTS.ix if k.startswith(p + "|") and k.endswith("|suh")), None) if WEIGHTS else None
    return k and WEIGHTS(k)


def attn_ok(d, got, rows):
    ok, m = grade(val(got), d.exact[:rows], d.bound[:rows], frac=1.0)
    return ok and m["nl2"] <= 4e-3, m


def t_attn(k, arch):
    for picks in (0, 512, 500, 40, 1):
        d = Attn(picks)
        tag = f"attn picks={picks}"
        full, xfull = d.run(k, N, rot=True)
        plain, _ = d.run(k, N)
        ok, m = attn_ok(d, plain, N)
        rec(f"{tag} rows={N} vs float64", ok, **m)
        # merge: the inverse RoPE and wo_a's rotation of the plain merge's row
        ex = val(plain)
        c, s = (rows_of(f, d.pos, d.theta)[:, None, :] for f in (np.cos, np.sin))
        ex[..., -64:] = R.rope_pairs(ex[..., -64:], c, s, True)
        ok, m = grade(val(full), ex, bound=np.abs(ex) * 0 + 2.0 ** -21 * np.abs(val(plain)).max(-1, keepdims=True))
        rec(f"{tag} inverse RoPE", ok and np.array_equal(full[..., :-64], plain[..., :-64]), **m)
        w, bd = rot_exact(val(full) * d.suh.reshape(H, HD))
        w, bd = (z.reshape(N, 8, 8, HD).transpose(1, 0, 2, 3) for z in (w, bd))
        ok, m = grade(xfull.view(np.float16).astype(np.float64), w, bd, u=ulp_f16, rnd=R.f16)
        rec(f"{tag} wo_a rotation", ok, **m)
        same = True
        for n in ROWS:
            o, x = d.run(k, n, rot=True)
            same &= np.array_equal(o, full[:n]) and np.array_equal(x, xfull[:, :n])
            # the same rows among others, in another order
            order = rng.permutation(N)[:n]
            o, x = d.run(k, n, order, rot=True)
            same &= np.array_equal(o, full[order]) and np.array_equal(x, xfull[:, order])
        rec(f"{tag} a row's bits at rows {ROWS} and in other launches", bool(same))
        if picks in (0, 512):
            rec(f"{tag} 20 repeats", all(np.array_equal(d.run(k, 4, rot=True)[1], xfull[:, :4]) for _ in range(20)))
            half, _ = d.run(k, 3, rot=True, heads=32)
            rec(f"{tag} heads=32 is the first half of 64", np.array_equal(half, full[:3, :32]))


BROKEN = {
    "oldest window key dropped": [("ok[u] = p >= back;", "ok[u] = p >= back && back != 127;")],
    "last pick block without values": [("if (b < blocks) {", "if (b < blocks - 1) {")],
    "pool row in 20 bits": [("(row[b] + cb) * 16 + (part & 1) * 8 + c8]", "((row[b] + cb) & 0xFFFFF) * 16 + (part & 1) * 8 + c8]")],
    "the other nibbles' scale": [("(row[b] + cb) * 32 + part * 8 + c8]", "(row[b] + cb) * 32 + (part ^ 2) * 8 + c8]")],
}


def t_attn_broken(k, arch):
    ds = Attn(0), Attn(512)
    for i, (what, edit) in enumerate(BROKEN.items()):
        d = ds[i > 0]
        C.build(f"broken{i}-", edit, (arch,))
        o, _ = d.run(C.Card(C.WORK / f"broken{i}-{arch}.cubin"), N)
        ok, m = attn_ok(d, o, N)
        rec(f"attn control must fail: {what}", not ok, **m)


# ---- norms ------------------------------------------------------------------------------------------------------------------------
BEFORE = [("float m = -0x1.fffffep+127f;", "float m = -1e30f;"), ("make_float2(-0x1.fffffep+127f, 0.f)", "make_float2(-1e30f, 0.f)"),
          ("if (__fsub_rn(sink, m) > 88.f) m = sink;", "")]


def t_attn_extreme(k, arch):
    """Finite inputs whose sums need the true maximum: every key and the sink below -1e30 , and a sink more than exp's range
    above every key . The kernel without the two fixes must fail both, and give the same bits on ordinary rows."""
    C.build("extreme-before-", BEFORE, (arch,))
    old = C.Card(C.WORK / f"extreme-before-{arch}.cubin")
    for what, pos, q0, sink, want in (("all scores near -3.6e30", 0, -2.0 ** 106, -2.0 ** 103, 1.0), ("sink 89 above every key", 127, 0.0, 89.0, 128 / (128 + np.exp(89.0))),
                                      ("sink 87.9 above every key", 127, 0.0, 87.9, 128 / (128 + np.exp(87.9))), ("sink 500 above every key", 127, 0.0, 500.0, 0.0)):
        d = Attn(0)
        q, ring = np.zeros((N, H, HD), np.float32), np.zeros((d.ring_size * d.streams, HD), np.float32)
        q[..., 0], ring[:, 0] = q0, 1
        d.q, d.pos = q.astype(ml_dtypes.bfloat16).view(np.uint16), np.full(N, pos)
        d.b["wsrc"], d.b["sink"] = Buf.of(ring.astype(ml_dtypes.bfloat16).view(np.uint16)), Buf.of(np.full(H, sink, np.float32))
        good = {}
        for n, kk in (("now", k), ("before", old)):
            o = val(d.run(kk, N)[0])
            good[n] = bool(np.isfinite(o).all() and (o[..., 1:] == 0).all() and np.all(np.abs(o[..., 0] - want) <= max(2.0 ** -7 * want, 1e-39)))
            print(f"       {what}, {n}: first value {o[0, 0, 0]:.4g}, exact {want:.4g}")
        rec(f"attn extreme: {what}", good["now"] and good["before"] == (what.startswith("sink 87") or what.startswith("sink 500")), **good)
    for picks in (0, 512, 40):
        d = Attn(picks)
        rec(f"attn picks={picks}: the same bits as before the fixes", np.array_equal(d.run(k, N)[0], d.run(old, N)[0]))


def norm_exact(x, w):
    return w * x / np.sqrt(np.mean(x * x, -1, keepdims=True) + EPS)


def f32(x):
    return np.asarray(x, np.float64).astype(np.float32).astype(np.float64)


def rope_f32(x, c, s):
    """rope_pair's own roundings: re = fma(e, c, -(o s)), im = fma(e, s, o c)."""
    o = x.copy()
    e, d = x[..., -64::2], x[..., -63::2]
    o[..., -64::2], o[..., -63::2] = R.bf16(f32(e * c - f32(d * s))), R.bf16(f32(e * s + f32(d * c)))
    return o


def wt(key, n, scale):
    v = real(key)
    return v if v is not None else rand((n,), scale)


def t_q_kv_norm(k, arch):
    C.build("noquant-", [("x[j] = __fmul_rn(e4m3_rt(fminf(fmaxf(__fdiv_rn(x[j], s), -448.0f), 448.0f)), s);", "x[j] = x[j];")], (arch,))
    noq = C.Card(C.WORK / f"noquant-{arch}.cubin")
    x, y = rand((N, 1280)), rand((N, 512), 3.0)
    y[1] = bits(val(y[1]) * 1e-7)
    y[2] = 0
    w, wk = wt("layers.2.attn.q_norm.weight", 1280, 0.3), wt("layers.2.attn.kv_norm.weight", 512, 0.4)
    su = [np.sign(rng.standard_normal(1280)).astype(np.float16) for _ in range(2)]
    for i, p in enumerate(("layers.2.attn.wq_b", "layers.2.attn.indexer.wq_b")):
        v = real_suh(p)
        su[i] = v if v is not None else su[i]
    pos = rng.integers(0, POOL, N)
    pos[0] = POOL - 1
    slots = rng.permutation(576)[:N]
    slots[3], slots[0] = -1, 575
    ring0 = rand((576, 512))
    cos, sin = tables(pos, 10000.0)
    wb, wkb, sb = Buf.of(w), Buf.of(wk), [Buf.of(v) for v in su]

    def run(kk, order, nrot=2):
        n = len(order)
        o, h0, h1, ko, ring = Buf(n * 2560), Buf(n * 2560), Buf(n * 2560), Buf(n * 1024), Buf.of(ring0)
        kk.run("q_kv_norm", SHAPE["q_kv_norm_grid"](n), x=Buf.of(x[order]), w=wb, out=o, s0=sb[0], h0=h0, s1=sb[1] if nrot == 2 else 0,
               h1=h1 if nrot == 2 else 0, y=Buf.of(y[order]), wk=wkb, cos=cos, sin=sin, pos=Buf.of(pos[order]), kout=ko, ring=ring,
               slots=Buf.of(slots[order]), xs=1280, rows=n, eps=EPS)
        return [o.np((n, 1280), np.uint16), h0.np((n, 1280), np.uint16), h1.np((n, 1280), np.uint16), ko.np((n, 512), np.uint16), ring.np((576, 512), np.uint16)]

    full = run(k, np.arange(N))
    ok, m = grade(val(full[0]), norm_exact(val(x), val(w)))
    rec("q_kv_norm q's norm vs float64", ok, **m)
    for i in range(2):
        ok, m = grade(full[1 + i].view(np.float16).astype(np.float64), *rot_exact(val(full[0]) * su[i]), u=ulp_f16, rnd=R.f16)
        rec(f"q_kv_norm rotation {i}", ok, **m)
    pre = val(run(noq, np.arange(N))[3])
    nz = np.arange(N) != 2
    n = R.bf16(norm_exact(val(y), val(wk)))
    e = n.copy()
    e[..., -64:] = R.rope_pairs(n[..., -64:], rows_of(np.cos, pos, 10000.0), rows_of(np.sin, pos, 10000.0))
    ok, m = grade(pre[nz], e[nz], max_ulp=2)
    rec("q_kv_norm window KV before FP8 vs float64", ok, **m)
    rec("q_kv_norm FP8 step exact", np.array_equal(full[3], bits(R.fp8_qd_blocks(pre, 32))), differ=int((full[3] != bits(R.fp8_qd_blocks(pre, 32))).sum()))
    want = ring0.copy()
    for r in range(N):
        if slots[r] >= 0:
            want[slots[r]] = full[3][r]
    rec("q_kv_norm ring bytes (only the rows named)", np.array_equal(full[4], want))
    same = True
    for c in ROWS:
        for order in (np.arange(c), rng.permutation(N)[:c]):
            g = run(k, order)
            same &= all(np.array_equal(g[i], full[i][order]) for i in range(4))
    rec(f"q_kv_norm a row's bits at rows {ROWS} and in other launches", bool(same))
    g = run(k, np.arange(4), 1)
    rec("q_kv_norm one rotation (no index layer)", all(np.array_equal(g[i], full[i][:4]) for i in (0, 1, 3)) and (g[2] == 0xFDFD).all())
    rec("q_kv_norm 20 repeats", all(all(np.array_equal(a, b) for a, b in zip(run(k, np.arange(N)), full)) for _ in range(20)))


# ---- the compressor's stores ----------------------------------------------------------------------------------------------------
def t_kv_store(k, arch):
    for name, d, ratio, theta in (("ratio 1", 512, 1, 160000.0), ("ratio 2", 512, 2, 160000.0), ("index key", 128, 1, 160000.0)):
        blk, e4 = (16, True) if d == 512 else (32, False)
        w = wt("layers.2.attn.compressor.norm.weight" if d == 512 else "layers.2.attn.indexer.k_norm.weight", d, 0.4)
        # rows of two streams: consecutive positions, each stream its raw ring (64 rows) and pool extent
        stream = np.arange(N) % 2
        base = np.array([0, POOL // 2])[stream]
        p = np.array([1001, POOL // ratio - 9 if ratio == 1 else POOL - 17])[stream] + np.arange(N) // 2
        if ratio == 2:
            gpos, rslot = p // 2 * 2, stream * 64 + p % 64
            gi = np.stack([stream * 64 + (p // 2 * 2) % 64, stream * 64 + (p // 2 * 2 + 1) % 64], 1)
            done = p % 2 == 1
            target = np.where(done, base // 2 + p // 2 - np.where(stream == 1, POOL // 2, 0) + 0, 0)
            target = np.where(stream == 1, POOL - 40 + np.arange(N), 5000 + np.arange(N))
            kv, gate = rng.standard_normal((2, N, d)).astype(np.float32) * np.float32(3)
            rk0, rs0 = rng.standard_normal((2, 128, d)).astype(np.float32) * np.float32(3)
            gate[5] *= 30  # one-sided softmaxes
        else:
            gpos, target = p, np.where(stream == 1, POOL - 1 - np.arange(N), 5000 + np.arange(N))
            kv = rand((N, d), 3.0)
            kv[4] = bits(val(kv[4]) * 1e-9)
            kv[7, :blk] = 0
        cos, sin = tables(gpos, theta)
        wb = Buf.of(w)
        codes, scales = Buf(POOL * (d // 2)), Buf(POOL * (d // blk))

        def run(order, kk=k, watch=True):
            n = len(order)
            lat = Buf(n * d * 2)
            kw, rk, rs = {}, None, None
            if ratio == 2:
                rk, rs = Buf.of(rk0), Buf.of(rs0)
                kw = dict(gate=Buf.of(gate[order]), raw_kv=rk, raw_score=rs, rslot=Buf.of(rslot[order]), gi=Buf.of(gi[order]))
            codes.fill(0xEE)
            scales.fill(0xEE)
            kk.run("kv_store", SHAPE["kv_store_grid"](n, d), kv=Buf.of(kv[order]), w=wb, lat=lat, cos=cos, sin=sin, gpos=Buf.of(gpos[order]), codes=codes,
                   scales=scales, target=Buf.of(target[order]), rows=n, d=d, flags=2 if ratio == 2 else 0, eps=EPS, **kw)
            c = np.stack([codes.np((d // 2,), np.uint8, int(t) * (d // 2)) for t in target[order]])
            s = np.stack([scales.np((d // blk,), np.uint8, int(t) * (d // blk)) for t in target[order]])
            return lat.np((n, d), np.uint16), c, s, rk and rk.np((128, d), np.float32), rs and rs.np((128, d), np.float32)

        lat, c, s, rk, rs = full = run(np.arange(N))
        # nothing else in the pool written: count the bytes that are not the fill
        for plane, b, w8 in (("codes", codes, d // 2), ("scales", scales, d // blk)):
            touched = np.nonzero((b.np((POOL, w8), np.uint8) != 0xEE).any(1))[0]
            rec(f"kv_store {name}: only the target rows of the {plane} written", np.array_equal(np.sort(target), touched), rows=len(touched))
        if ratio == 2:
            wk, ws = rk0.copy(), rs0.copy()
            wk[rslot], ws[rslot] = kv, gate
            rec(f"kv_store {name}: raw rings' bytes", np.array_equal(rk, wk) and np.array_equal(rs, ws))
            a, b = wk[gi].astype(np.float64), ws[gi].astype(np.float64)
            pr = np.exp(b - b.max(1, keepdims=True))
            pr /= pr.sum(1, keepdims=True)
            src_ex, src_bound = (a * pr).sum(1), gamma(16) * np.abs(a * pr).sum(1)
            # tf_ds_compress2_kernel (dsv41_torch.cu) on the gathered rows: the bytes the norm must start from
            comp = compress2(a.astype(np.float32), b.astype(np.float32), d)
            ok, m = grade(val(comp), src_ex, src_bound)
            rec(f"kv_store {name}: compress2 (dsv41_torch.cu) vs float64", ok, **m)
            x = val(comp)
        else:
            x = val(kv)
        ok, m = grade(val(lat), norm_exact(x, val(w)))
        rec(f"kv_store {name}: normed row vs float64", ok, **m)
        c64, s64 = rows_of(np.cos, gpos, theta), rows_of(np.sin, gpos, theta)
        roped = rope_f32(val(lat), c64, s64)
        ex = val(lat)
        ex[..., -64:] = R.rope_pairs(ex[..., -64:], c64, s64)
        rec(f"kv_store {name}: RoPE's roundings vs float64", bool((roped != R.bf16(ex)).mean() < 1e-2), not_nearest=float((roped != R.bf16(ex)).mean()))
        _, cw, sw = R.fp4_quant_rows(roped, blk, e4)
        rec(f"kv_store {name}: the pool's bytes", np.array_equal(c, R.fp4_pack(cw)) and np.array_equal(s, sw), codes=int((c != R.fp4_pack(cw)).sum()), scales=int((s != sw).sum()))
        same = True
        for n in ROWS:  # a window's rows come in position order: the first n, and one row alone with its group stored before
            g = run(np.arange(n))
            mask = np.ones(n, bool) if ratio == 1 else np.array([(gi[r] == rslot[:n, None]).any(0).sum() == (gi[r] == rslot[:, None]).any(0).sum() for r in range(n)])
            same &= all(np.array_equal(g[i][mask], full[i][:n][mask]) for i in range(3))
        rec(f"kv_store {name}: a row's bits at rows {ROWS}", bool(same))
        if ratio == 2:
            r = 3  # position p odd or even; its partner row's projections already in the ring, as an earlier round left them
            r = next(i for i in range(N) if p[i] % 2 == 1 and i >= 2)
            q = next(i for i in range(N) if stream[i] == stream[r] and p[i] == p[r] - 1)
            rk0, rs0 = rk0.copy(), rs0.copy()
            rk0[rslot[q]], rs0[rslot[q]] = kv[q], gate[q]
            g = run(np.array([r]))
            rec(f"kv_store {name}: a pair split over two rounds, the same bytes", all(np.array_equal(g[i][0], full[i][r]) for i in range(3)))
        first = run(np.arange(4))[:3]
        rec(f"kv_store {name}: 20 repeats of one launch", all(all(np.array_equal(a, b) for a, b in zip(run(np.arange(4))[:3], first)) for _ in range(20)))


KV_BROKEN = {  # the edit, and a check that has to fail
    "a code word never stored": ("if (tid < D / 8) reinterpret_cast", "if (tid < D / 8 && tid != 3) reinterpret_cast", "the pool's bytes"),
    "a scale stored a row too far as well": ("if (tid % BL == 0) scales[row * (D / (4 * BL)) + tid / BL] = (uint8_t)sb;",
                                             "if (tid % BL == 0) scales[row * (D / (4 * BL)) + tid / BL] = scales[(row < 10000 ? row + 20 : row) * (D / (4 * BL)) + tid / BL] = (uint8_t)sb;", "of the scales written"),
    "a NaN in a normed row": ("if (a.lat) gp<uint2>(a.lat)[(int64_t)r * (D / 4) + tid] = pack4_bf16(x);", "if (r == 2 && tid == 5) x[1] = __int_as_float(0x7fc00000);\n    if (a.lat) gp<uint2>(a.lat)[(int64_t)r * (D / 4) + tid] = pack4_bf16(x);", "normed row"),
}


def t_kv_store_broken(k, arch):
    global count
    for i, (what, (old, new, by)) in enumerate(KV_BROKEN.items()):
        C.build(f"kvbroken{i}-", [(old, new)], (arch,))
        n, c = len(fails), count
        t_kv_store(C.Card(C.WORK / f"kvbroken{i}-{arch}.cubin"), arch)
        seen, count = fails[n:], c
        del fails[n:]
        rec(f"kv_store control must fail: {what}", any(by in f for f in seen), failed=len(seen))


CHUNK, ROUND = 2048, 16  # model.chunk_rows, round.default_rows


def glue(pos, slot, base, end):
    """round.zig setGlue's ratio-2 rows: (target, gpos, rslot, gi), every row's own stream, extent [base, end)."""
    group, cb = pos // 2, base // 2
    scratch = end // 2 - 1 - cb
    gi = slot[:, None] * 64 + (group[:, None] * 2 + np.array([0, 1])) % 64
    return cb + np.where(pos % 2 == 1, group, scratch), group * 2, slot * 64 + pos % 64, gi


def t_launcher_targets(k, arch):
    """The launcher's own targets, where every even position writes its extent's last row, up to the last positions a stream
    can reach: the rows a stream can see are those of one position a launch, and no such position sees the last row."""
    C.build("ownpair-", [("if (rslot[i] == at) from = i;", "if (rslot[i] == at) from = r;")], (arch,))
    bad = C.Card(C.WORK / f"ownpair-{arch}.cubin")
    codes, scales = Buf(POOL * 256), Buf(POOL * 32)
    for what, counts, odd in (("one stream, even start", (16,), 0), ("one stream, odd start", (16,), 1), ("three streams", (5, 6, 5), 1), ("one stream, 3 rows", (3,), 1)):
        # extents end to end at the pool's end, each exactly full: no slack from the rounding to whole chunks
        ns, pos, slot, base, end = len(counts), [], [], [], []
        for i, n in enumerate(counts):
            b = POOL - CHUNK * (ns - i)
            tokens = CHUNK - ROUND - 2                       # prompt + max_new of the largest request of this extent
            assert (tokens + ROUND + 2 + CHUNK - 1) // CHUNK == 1
            last = tokens + ROUND - 1 - (0 if (n + odd) % 2 else 1)  # the furthest a round's drafts go past the last token
            pos += range(last - n + 1, last + 1)
            slot, base, end = slot + [i] * n, base + [b] * n, end + [b + CHUNK] * n
        pos, slot, base, end = (np.array(v) for v in (pos, slot, base, end))
        target, gpos, rslot, gi = glue(pos, slot, base, end)
        done, n = pos % 2 == 1, len(pos)
        seen = lambda r: (pos[r] + 1) // 2 - 1 + base[r] // 2  # the last pool row position pos[r] sees (vis2)
        rec(f"launcher targets, {what}: the extents' last rows are past every row seen", all(target[r] > seen(j) for r in np.nonzero(~done)[0] for j in range(n) if slot[j] == slot[r])
            and len(set(target[done])) == done.sum())
        kv, gate = rng.standard_normal((2, n, 512)).astype(np.float32) * np.float32(3)
        ik = rand((n, 128), 3.0)
        rk0, rs0 = rng.standard_normal((2, 64 * ns, 512)).astype(np.float32) * np.float32(3)
        low = (POOL - CHUNK * ns) // 2  # the first pool row of the extents; read back: all of them and 8 rows after
        for d in (512, 128):  # the compressed pool, then the index keys (their chain's inputs are ready rows)
            blk = 16 if d == 512 else 32
            w = Buf.of(rand((d,), 0.4))
            cos, sin = tables(gpos, 160000.0)

            def run(launches, kk=k):
                codes.fill(0xEE)
                scales.fill(0xEE)
                rk, rs = Buf.of(rk0), Buf.of(rs0)
                for o in launches:
                    kw = dict(kv=Buf.of(kv[o]), gate=Buf.of(gate[o]), raw_kv=rk, raw_score=rs, rslot=Buf.of(rslot[o]), gi=Buf.of(gi[o]), flags=2) if d == 512 else dict(kv=Buf.of(ik[o]))
                    kk.run("kv_store", SHAPE["kv_store_grid"](len(o), d), w=w, cos=cos, sin=sin, gpos=Buf.of(gpos[o]), codes=codes, scales=scales,
                           target=Buf.of(target[o]), rows=len(o), d=d, eps=EPS, **kw)
                    C.sync()
                c = np.concatenate([codes.np((POOL // 2 - low + 8, d // 2), np.uint8, low * (d // 2)), scales.np((POOL // 2 - low + 8, d // blk), np.uint8, low * (d // blk))], 1)
                return c

            one = run([np.array([r]) for r in range(n)])
            hide = np.zeros(len(one), bool)
            hide[target[~done] - low] = True
            written = np.zeros(len(one), bool)
            written[target[done] - low] = True
            ok = (one[written] != 0xEE).any(1).all() and (one[~written & ~hide] == 0xEE).all()
            alls = True
            for _ in range(20):
                alls &= np.array_equal(run([np.arange(n)])[~hide], one[~hide])
            split = np.array_equal(run([np.arange(n // 2), np.arange(n // 2, n)])[~hide], one[~hide])
            rec(f"launcher targets, {what}, d={d}: rows seen as with one position a launch, 20 times, and in two launches", bool(ok and alls and split), rows=int(done.sum()))
            if d == 512 and n == 16:
                rec(f"launcher targets, {what} control must fail: a partner of the same launch ignored", not np.array_equal(run([np.arange(n)], bad)[~hide], one[~hide]))
    # an extent without the spare rows (not one fillStart makes): the scratch row is a row that is seen
    t, *_ = glue(np.arange(4, 8), np.zeros(4, int), np.zeros(4, int), np.full(4, 8))
    rec("launcher targets, control: extent [0, 8) with positions 4 .. 7 has its scratch row seen", list(t) == [3, 2, 3, 3])


def t_ring_span(k, arch):
    """16 consecutive positions of one stream: q_kv_norm stores all their window rows, then the attention reads. Each row's
    output must be that of one position a round; 144 slots do, 128 must not and are refused by attn.h's check."""
    n, heads = 16, 64
    w, y = rand((512,), 0.4), rand((n, 512), 3.0)
    x, xw, suh, q, sink = rand((n, 1280)), rand((1280,), 0.3), np.ones(1280, np.float16), rand((n, heads, HD), 0.35), rng.standard_normal(heads).astype(np.float32)
    for last in (1000 * 144 + 5, POOL - 1):  # the slots wrap inside the launch, and the pool's end
        pos = np.arange(last - n + 1, last + 1)
        cos, sin = tables(pos, 10000.0)
        for size in (144, 143, 142, 128):
            ring0 = rand((size, HD))

            def rounds(launches):
                ring, outs = Buf.of(ring0), []
                for o in launches:
                    m = len(o)
                    pb, z, xb = Buf.of(pos[o]), Buf.of(np.zeros(m, np.int64)), Buf.of(x[o])
                    kw = dict(x=xb, w=Buf.of(xw), s0=Buf.of(suh), h0=Buf(m * 2560), y=Buf.of(y[o]), wk=Buf.of(w), cos=cos, sin=sin, pos=pb, ring=ring,
                              slots=Buf.of(pos[o] % size), xs=1280, rows=m, eps=EPS)
                    k.run("q_kv_norm", SHAPE["q_kv_norm_grid"](m), **kw)
                    out = Buf(m * heads * 1024)
                    kw2 = dict(q=Buf.of(q[o]), ring=ring, pos=pb, rbase=z, sink=Buf.of(sink), scores=Buf(SHAPE["attn_scratch"](m, heads)), out=out, rows=m, heads=heads,
                               ring_size=size, n_idx=0, gh=8, scale=SCALE)
                    for f, g in (("attn_score", SHAPE["attn_score_grid"](m, heads, 0)), ("attn_value", SHAPE["attn_value_grid"](m, heads))):
                        k.run(f, g, **kw2)
                    outs.append(out.np((m, heads, HD), np.uint16))
                return np.concatenate(outs)

            a = C.ARGS["attn"](rows=n, heads=heads, ring_size=size)
            allowed = SHAPE["attn_args_ok"](C.ct.byref(a), n)
            same = np.array_equal(rounds([np.arange(n)]), rounds([np.array([r]) for r in range(n)]))
            rec(f"ring of {size} slots, 16 positions of one stream to {last}: the launch is {'right' if same else 'wrong'}, the check {'allows' if allowed else 'refuses'} it",
                bool(same) == bool(allowed) == (size >= 143))
    ok = lambda **kw: SHAPE["attn_args_ok"](C.ct.byref(C.ARGS["attn"](**(dict(rows=1, heads=64, ring_size=144, n_idx=512) | kw))), 1)
    rec("attn_args_ok refuses heads 48, n_idx 513, ring 127, odd scratch", ok() and not (ok(heads=48) or ok(n_idx=513) or ok(ring_size=127) or ok(scores=8)))
    ok = lambda **kw: SHAPE["q_kv_norm_args_ok"](C.ct.byref(C.ARGS["q_kv_norm"](**(dict(rows=2, xs=1280, x=4096) | kw))))
    rec("q_kv_norm_args_ok refuses xs 1281, 1282, 1276 and x off 8 bytes, allows 1280 and 1284", ok() and ok(xs=1284) and not (ok(xs=1281) or ok(xs=1282) or ok(xs=1276) or ok(x=4098)))
    # a stride other than the row's length
    st = np.zeros((4, 1284), np.uint16)
    st[:, :1280] = x[:4]
    r = []
    for xb, xs in ((x[:4], 1280), (st, 1284)):
        out = Buf(4 * 2560)
        kw = dict(x=Buf.of(xb), w=Buf.of(xw), out=out, s0=Buf.of(suh), h0=Buf(4 * 2560), y=Buf.of(y[:4]), wk=Buf.of(w), cos=cos, sin=sin, pos=Buf.of(pos[:4]),
                  slots=Buf.of(np.full(4, -1, np.int64)), xs=xs, rows=4, eps=EPS)
        k.run("q_kv_norm", SHAPE["q_kv_norm_grid"](4), **kw)
        r.append(out.np((4, 1280), np.uint16))
    rec("q_kv_norm xs = 1284 gives the rows of xs = 1280", np.array_equal(*r))


def t_ring_groups(k, arch):
    """One stream's round cut into two groups: B's window rows stored before A's score, or between its score and its value. A's rows
    must be those of A alone while the round's span is at most ring_size - 127, and the check must say so when it is given that span."""
    heads, w, sink = 32, rand((512,), 0.4), rng.standard_normal(32).astype(np.float32)
    for n, size in ((16, 144), (17, 144), (18, 144), (16, 143), (16, 142)):
        a = (n + 1) // 2
        pos = np.arange(5000 * 144 + 3, 5000 * 144 + 3 + n)
        cos, sin = tables(pos, 10000.0)
        y, q, ring0 = rand((n, 512), 3.0), Buf.of(rand((a, heads, HD), 0.35)), rand((size, HD))
        xb, xw, suh = Buf.of(rand((n, 1280))), Buf.of(rand((1280,), 0.3)), Buf.of(np.ones(1280, np.float16))

        def run(at):
            ring, out = Buf.of(ring0), Buf(a * heads * 1024)

            def store(o):
                k.run("q_kv_norm", SHAPE["q_kv_norm_grid"](len(o)), x=xb, w=xw, s0=suh, h0=Buf(len(o) * 2560), y=Buf.of(y[o]), wk=Buf.of(w), cos=cos, sin=sin,
                      pos=Buf.of(pos[o]), ring=ring, slots=Buf.of(pos[o] % size), xs=1280, rows=len(o), eps=EPS)
                C.sync()
            kw = dict(q=q, ring=ring, pos=Buf.of(pos[:a]), rbase=Buf.of(np.zeros(a, np.int64)), sink=Buf.of(sink), scores=Buf(SHAPE["attn_scratch"](a, heads)), out=out,
                      rows=a, heads=heads, ring_size=size, n_idx=0, gh=8, scale=SCALE)
            store(np.arange(a))
            for step, g in (("attn_score", SHAPE["attn_score_grid"](a, heads, 0)), ("attn_value", SHAPE["attn_value_grid"](a, heads))):
                if step == at:
                    store(np.arange(a, n))
                k.run(step, g, **kw)
            return out.np((a, heads, HD), np.uint16)

        alone = run(None)
        same = [np.array_equal(run(at), alone) for at in ("attn_score", "attn_value")]
        ok = lambda span: bool(SHAPE["attn_args_ok"](C.ct.byref(C.ARGS["attn"](rows=a, heads=heads, ring_size=size)), span))
        rec(f"ring of {size}, a round of {n} positions in two groups: B's stores {'leave A alone' if all(same) else 'replace rows A reads'}, the check of the round's span "
            f"{'allows' if ok(n) else 'refuses'} it", len(set(same)) == 1 and same[0] == ok(n) == (n <= size - 127) and ok(a))
    # the rows alone, by round.zig setGlue's formulas: every round up to 16 rows at 300 places, every pair of a row and a later one
    bad = 0
    for first in range(300):
        p = np.arange(first, first + 16)
        t2, *_ = glue(p, np.zeros(16, int), np.zeros(16, int), np.full(16, 1024))
        for i in range(16):
            later = p[i + 1:]
            bad += int((later - 144 >= max(p[i] - 127, 0)).sum()) + int((t2[i + 1:] < (p[i] + 1) // 2).sum()) + int((later < p[i] + 1).sum())
    rec("arithmetic, no launch: no later row of a round of 16 stores to a ring, ratio 2 or ratio 1 row that an earlier one reads", bad == 0, wrong=bad)


_torch = None


def compress2(kv, sc, d):
    global _torch
    if _torch is None:
        _torch = C.Module(C.H.nvcc(C.REPO / "zig/kernels/cuda/dsv41_torch.cu", "dsv41_torch.cubin", C.H.SM))
    n = len(kv)
    out = Buf(n * d * 2)
    kb, sb = Buf.of(kv), Buf.of(sc)
    C.launch(_torch.fn("tf_ds_compress2_kernel"), ((n * d + 255) // 256, 1, 1), 256, [C.U(kb.p), C.U(sb.p), C.U(out.p), C.ct.c_int(n), C.ct.c_int(d)])
    return out.np((n, d), np.uint16)


def t_rope(k, arch):
    x = rand((N, 32, 128), 2.0)
    x[1, 3, 32:64] = 0
    x[2] = bits(val(x[2]) * 1e-12)
    pos = rng.integers(0, POOL, N)
    pos[0] = POOL - 1
    cos, sin = tables(pos, 160000.0)
    c, s = rows_of(np.cos, pos, 160000.0)[:, None, :], rows_of(np.sin, pos, 160000.0)[:, None, :]

    def qd(order):
        out = Buf(len(order) * 8192)
        k.run("rope_qd", SHAPE["rope_qd_grid"](len(order)), x=Buf.of(x[order]), out=out, cos=cos, sin=sin, pos=Buf.of(pos[order]), rows=len(order))
        return out.np((len(order), 32, 128), np.uint16)

    full = qd(np.arange(N))
    roped = rope_f32(val(x), c, s)
    ex = val(x)
    ex[..., -64:] = R.rope_pairs(ex[..., -64:], c, s)
    deq, _, _ = R.fp4_quant_rows(roped.reshape(-1, 128), 32, False)
    rec("rope_qd vs the reference's FP4 of the roped rows (exact)", np.array_equal(val(full).reshape(-1, 128), R.bf16(deq)),
        rope_not_nearest=float((roped != R.bf16(ex)).mean()))
    rec(f"rope_qd a row's bits at rows {ROWS}", all(np.array_equal(qd(o), full[o]) for n in ROWS for o in (np.arange(n), rng.permutation(N)[:n])))
    rec("rope_qd 20 repeats", all(np.array_equal(qd(np.arange(N)), full) for _ in range(20)))
    for h, hd, inv in ((64, 512, 0), (32, 512, 1), (1, 128, 0), (32, 128, 0)):
        x2 = rand((N, h, hd), 2.0)
        b = Buf.of(x2)
        k.run("rope_heads", SHAPE["rope_heads_grid"](N, h, 64), x=b, cos=cos, sin=sin, pos=Buf.of(pos), rows=N, h=h, hd=hd, rd=64, flags=inv)
        g, v = val(b.np((N, h, hd), np.uint16)), val(x2)
        e = v.copy()
        e[..., -64:] = R.rope_pairs(v[..., -64:], c, s, bool(inv))
        bd = np.zeros_like(v)
        bd[..., -64:] = np.repeat(np.sqrt((v[..., -64:].reshape(N, h, 32, 2) ** 2).sum(-1)), 2, -1) * 8 * 2.0 ** -24
        ok, m = grade(g, e, bd)
        rec(f"rope_heads h={h} hd={hd} inverse={inv} vs float64", ok and np.array_equal(g[..., :-64], v[..., :-64]), **m)


if __name__ == "__main__":
    a = sys.argv[1:]
    arch = int(a.pop(0)) if a and a[0].isdigit() else C.H.SM[-1]
    tests = {n: f for n, f in globals().items() if n.startswith("t_")}
    C.build(f"t{'-'.join(a)}-", None, (arch,))
    k = C.Card(C.WORK / f"t{'-'.join(a)}-{arch}.cubin")
    for n in a or tests:
        tests[n](k, arch)
    print(f"sm_{arch}: {count} checks, {len(fails)} failed {fails}")
    sys.exit(bool(fails))
