//! The card kernels' argument structs, launch sizes and limits, as zig/kernels/cuda/dsv41_card's C headers have them.
const std = @import("std");
const slab = @import("slab.zig");

pub const Dt = enum(i32) { f16 = 0, bf16 = 1, f32 = 2 };
pub const Grid = extern struct { x: u32, y: u32, z: u32, threads: u32 };

// ---- dense.h ----

pub const gmax = 8;
pub const pair_max = 9;
pub const pair_ctl = 66;
pub const dense_rows = 16;
pub const dense_block = 128;
/// A grid no launch accepts (launch.Config.validate and the driver), also after further adds.
pub const refused: i32 = -(1 << 30);

pub const GLayer = extern struct {
    xh: u64 = 0,
    T: u64 = 0,
    svh: u64 = 0,
    bias: u64 = 0,
    y: u64 = 0,
    Z: u64 = 0,
    counters: u64 = 0,
    ldx: i64 = 0,
    ldy: i64 = 0,
    stride_k: i64 = 0,
    stride_nb: i64 = 0,
    y_dtype: i32 = 0,
    K: i32 = 0,
    N: i32 = 0,
    SK: i32 = 0,
    first: i32 = 0,
    pad0: i32 = 0,
    rsuh: u64 = 0,
    rxh: u64 = 0,
    ldr: i64 = 0,
    roff: i32 = 0,
    pad1: i32 = 0,
    rcos: u64 = 0,
    rsin: u64 = 0,
    rpos: u64 = 0,
    rhd: i32 = 0,
    rrd: i32 = 0,

    pub fn ok(l: *const GLayer, m: i32) bool {
        if (m < 1 or m > dense_rows or l.K <= 0 or @rem(l.K, 16) != 0 or l.N <= 0 or @rem(l.N, 128) != 0) return false;
        if (l.SK < 1 or @rem(@divTrunc(l.K, 16), l.SK) != 0) return false;
        if (l.T % 16 != 0 or l.xh % 4 != 0 or l.svh % 8 != 0 or l.bias % 8 != 0 or l.y % wide(l.y_dtype) != 0) return false;
        if (m > 1 and (@rem(l.ldx, 2) != 0 or @rem(l.ldy, 4) != 0)) return false;
        if (l.SK > 1 and (l.Z == 0 or l.Z % 128 != 0 or l.counters == 0 or l.counters % 4 != 0)) return false;
        if (l.rcos != 0 and (l.rhd <= 0 or @rem(l.rhd, 4) != 0 or l.rrd <= 0 or @rem(l.rrd, 4) != 0 or l.rrd > l.rhd)) return false;
        if (l.rsuh != 0 and (l.rsuh % 8 != 0 or l.rxh % 8 != 0 or @rem(l.roff, 4) != 0 or (m > 1 and @rem(l.ldr, 4) != 0))) return false;
        return true;
    }
};

fn Group(comptime max: usize) type {
    return extern struct {
        l: [max]GLayer = @splat(.{}),
        n: i32 = 0,
        M: i32 = 0,
        discard: i32 = 0,
        pad0: i32 = 0,

        const Self = @This();

        /// tf_ds_card_glinear_add / _pair_add: appends a layer; the caller sets the folds on what it returns.
        pub fn add(a: *Self, grid: *i32, z: *u64, m: i32, w: Lin, xh: u64, ldx: i64, y: u64, ldy: i64, dt: Dt, counters: u64) *GLayer {
            a.M = m;
            a.discard = 1;
            if (a.n < 0 or a.n >= max) { // full: ok() refuses the launch
                a.n = max + 1;
                grid.* = refused;
                return &a.l[max - 1];
            }
            const l = &a.l[@intCast(a.n)];
            a.n += 1;
            l.xh = xh;
            l.T = w.T;
            l.svh = w.svh;
            l.y = y;
            l.counters = counters;
            l.ldx = ldx;
            l.ldy = ldy;
            l.y_dtype = @backingInt(dt);
            l.stride_k = 8 * 4 * @as(i64, w.K2);
            l.stride_nb = @as(i64, @divTrunc(w.K, 16)) * 8 * 4 * w.K2;
            l.K = w.K;
            l.N = w.N;
            l.SK = denseSk(w.K, w.N);
            l.first = grid.*;
            if (l.SK > 1) {
                l.Z = z.*;
                z.* += @as(u64, @intCast(denseZFloats(w.K, w.N, m))) * 4;
            }
            grid.* = if (grid.* >= 0 and l.ok(m)) grid.* + @divTrunc(w.N, 128) * l.SK else refused;
            return l;
        }
    };
}
pub const GArgs = Group(gmax);
pub const PairArgs = Group(pair_max);

/// An EXL3 linear on the card: K2 half bits a weight.
pub const Lin = struct { T: u64 = 0, suh: u64 = 0, svh: u64 = 0, K: i32 = 0, N: i32 = 0, K2: i32 = 0 };

pub const RLayer = extern struct { x: u64 = 0, suh: u64 = 0, xh: u64 = 0, ldx: i64 = 0, x_dtype: i32 = 0, K: i32 = 0, first: i32 = 0, pad0: i32 = 0 };
pub const RArgs = extern struct {
    l: [gmax]RLayer = @splat(.{}),
    n: i32 = 0,
    M: i32 = 0,

    /// tf_ds_card_rot_add; warps ends as `refused` when a layer is outside the limits.
    pub fn add(a: *RArgs, warps: *i32, m: i32, k: i32, x: u64, ldx: i64, dt: Dt, suh: u64, xh: u64) void {
        a.M = m;
        if (a.n < 0 or a.n >= gmax) {
            a.n = gmax + 1;
            warps.* = refused;
            return;
        }
        const l = &a.l[@intCast(a.n)];
        a.n += 1;
        l.* = .{ .x = x, .suh = suh, .xh = xh, .ldx = ldx, .x_dtype = @backingInt(dt), .K = k, .first = warps.* };
        const good = m >= 1 and m <= dense_rows and k > 0 and @rem(k, 128) == 0 and x % wide(l.x_dtype) == 0 and (m == 1 or @rem(ldx, 4) == 0) and suh % 8 == 0 and xh % 8 == 0;
        warps.* = if (warps.* >= 0 and good) warps.* + m * @divTrunc(k, 128) else refused;
    }
};

fn wide(dt: i32) u64 {
    return if (dt == @backingInt(Dt.f32)) 16 else 8;
}

pub fn denseSk(k: i32, n: i32) i32 {
    var sk: i32 = 1;
    const nb = @divTrunc(n, 128);
    const kt = @divTrunc(k, 16);
    while (sk < 16) {
        const s = 2 * sk;
        const steps = @divTrunc(kt, s);
        if (@rem(kt, s) != 0 or !((steps >= 16 and nb * s <= 2048) or (steps >= 8 and s <= 8 and nb * s <= 256))) break;
        sk = s;
    }
    return sk;
}

pub fn denseZFloats(k: i32, n: i32, m: i32) i64 {
    const sk = denseSk(k, n);
    return if (sk > 1) @as(i64, sk) * m * n else 0;
}

pub fn denseSmem(m: i32) u32 {
    return @intCast(m * 128 * 4);
}

pub fn glinearOk(a: *const GArgs) bool {
    if (a.n < 1 or a.n > gmax) return false;
    for (a.l[0..@intCast(a.n)]) |*l| if (!l.ok(a.M) or l.stride_k != a.l[0].stride_k) return false;
    return true;
}

pub fn pairOk(a: *const PairArgs) bool {
    if (a.n < 2 or a.n > pair_max) return false;
    const r = &a.l[@intCast(a.n - 1)];
    var cols: i32 = 0;
    for (a.l[0..@intCast(a.n)], 0..) |*w, i| {
        if (!w.ok(a.M) or w.stride_k != r.stride_k) return false;
        if (w == r) break;
        if (w.SK < 2 or w.rsuh == 0 or w.rxh != r.xh or (a.M > 1 and w.ldr != r.ldx)) return false;
        if (w.roff < 0 or @rem(w.roff, 128) != 0 or w.roff + w.N > r.K) return false;
        for (a.l[0..i]) |*o| if (w.roff < o.roff + o.N and o.roff < w.roff + w.N) return false;
        cols += w.N;
    }
    return cols == r.K and @rem(@divTrunc(r.K, r.SK), 128) == 0 and r.SK <= pair_ctl - 2;
}

// ---- mix_abi.h ----

pub const mix_block = 256;
pub const mix_rows = 16;
pub const hc_cnt_bytes = 128;

pub fn hcPartBytes(rows: usize) usize {
    return rows * 40 * 32 * 4;
}

pub const HcArgs = extern struct {
    x: u64 = 0,
    xo: u64 = 0,
    g: [4]u64 = @splat(0),
    post: u64 = 0,
    comb: u64 = 0,
    @"fn": u64 = 0,
    scale: u64 = 0,
    base: u64 = 0,
    pre_in: u64 = 0,
    pre_out: u64 = 0,
    nw: u64 = 0,
    out: u64 = 0,
    rot_s: [4]u64 = @splat(0),
    rot_o: [4]u64 = @splat(0),
    tap: u64 = 0,
    part: u64 = 0,
    cnt: u64 = 0,
    tap_ld: i64 = 0,
    eps: f32 = 0,
    hc_eps: f32 = 0,
    rows: i32 = 0,
    np: i32 = 0,
    iters: i32 = 0,
    pad0: i32 = 0,
};
pub const EmbedArgs = extern struct { emb: u64 = 0, ids: u64 = 0, h: u64 = 0, pre: u64 = 0, rows: i32 = 0, pad0: i32 = 0 };
pub const EngramArgs = extern struct { h: u64 = 0, kv: u64 = 0, qk: u64 = 0, out: u64 = 0, g: [4]u64 = @splat(0), post: u64 = 0, comb: u64 = 0, eps: f32 = 0, rows: i32 = 0, np: i32 = 0, pad0: i32 = 0 };

pub fn hcCoefGrid(rows: i32) u32 {
    return @intCast(@divTrunc(rows + 7, 8) * 40);
}
pub fn hcRowGrid(rows: i32) u32 {
    return @intCast(5 * rows);
}
pub fn hcSiteGrid(rows: i32) u32 {
    return hcCoefGrid(rows) + hcRowGrid(rows);
}

fn mixRowsOk(rows: i32) bool {
    return rows >= 1 and rows <= mix_rows;
}
fn mixNpOk(g: *const [4]u64, np: i32) bool {
    if (np < 0 or np > 4) return false;
    for (g[0..@intCast(np)]) |p| if (p == 0 or p % 16 != 0) return false;
    return true;
}
pub fn hcOk(a: *const HcArgs) bool {
    for (a.rot_s, a.rot_o) |s, o| if (s % 8 != 0 or o % 2 != 0) return false;
    return mixRowsOk(a.rows) and mixNpOk(&a.g, a.np) and a.@"fn" % 16 == 0 and (a.x | a.xo | a.nw | a.out | a.tap) % 8 == 0 and
        (a.post | a.comb | a.scale | a.base | a.pre_in | a.pre_out | a.part | a.cnt) % 4 == 0 and (a.tap == 0 or (a.tap_ld >= 5120 and @rem(a.tap_ld, 4) == 0));
}
pub fn embedOk(a: *const EmbedArgs) bool {
    return mixRowsOk(a.rows) and (a.emb | a.ids | a.h) % 8 == 0 and a.pre % 4 == 0;
}
pub fn engramOk(a: *const EngramArgs) bool {
    return mixRowsOk(a.rows) and mixNpOk(&a.g, a.np) and a.qk % 16 == 0 and (a.h | a.kv | a.out) % 8 == 0 and (a.post | a.comb) % 4 == 0;
}

// ---- attn.h ----

pub const AttnArgs = extern struct {
    q: u64 = 0,
    ring: u64 = 0,
    codes: u64 = 0,
    scales: u64 = 0,
    idx: u64 = 0,
    pos: u64 = 0,
    rbase: u64 = 0,
    cbase: u64 = 0,
    sink: u64 = 0,
    scores: u64 = 0,
    out: u64 = 0,
    cos: u64 = 0,
    sin: u64 = 0,
    suh: u64 = 0,
    xh: u64 = 0,
    rows: i32 = 0,
    heads: i32 = 0,
    ring_size: i32 = 0,
    n_idx: i32 = 0,
    gh: i32 = 0,
    flags: i32 = 0,
    scale: f32 = 0,
    pad0: i32 = 0,
};
pub const QKvNormArgs = extern struct {
    x: u64 = 0,
    w: u64 = 0,
    out: u64 = 0,
    s0: u64 = 0,
    h0: u64 = 0,
    s1: u64 = 0,
    h1: u64 = 0,
    y: u64 = 0,
    wk: u64 = 0,
    cos: u64 = 0,
    sin: u64 = 0,
    pos: u64 = 0,
    kout: u64 = 0,
    ring: u64 = 0,
    slots: u64 = 0,
    xs: i32 = 0,
    rows: i32 = 0,
    eps: f32 = 0,
    pad0: i32 = 0,
};
pub const KvStoreArgs = extern struct {
    kv: u64 = 0,
    gate: u64 = 0,
    raw_kv: u64 = 0,
    raw_score: u64 = 0,
    rslot: u64 = 0,
    gi: u64 = 0,
    w: u64 = 0,
    lat: u64 = 0,
    cos: u64 = 0,
    sin: u64 = 0,
    gpos: u64 = 0,
    codes: u64 = 0,
    scales: u64 = 0,
    target: u64 = 0,
    rows: i32 = 0,
    d: i32 = 0,
    flags: i32 = 0,
    eps: f32 = 0,
};
pub const RopeQdArgs = extern struct { x: u64 = 0, out: u64 = 0, cos: u64 = 0, sin: u64 = 0, pos: u64 = 0, rows: i32 = 0, pad0: i32 = 0 };
pub const RopeHeadsArgs = extern struct { x: u64 = 0, cos: u64 = 0, sin: u64 = 0, pos: u64 = 0, rows: i32 = 0, h: i32 = 0, hd: i32 = 0, rd: i32 = 0, flags: i32 = 0, pad0: i32 = 0 };

/// span: a stream's last position - its first + 1, the most of any stream, over all launches that may overlap.
pub fn attnOk(a: *const AttnArgs, span: i32) bool {
    if (a.rows <= 0 or a.heads <= 0 or @rem(a.heads, 32) != 0 or a.n_idx < 0 or a.n_idx > 512) return false;
    if (span <= 0 or a.ring_size < 128 or a.ring_size - 127 < span) return false;
    if ((a.q | a.ring | a.scores) % 16 != 0 or (a.pos | a.rbase | a.out) % 8 != 0 or a.sink % 4 != 0) return false;
    if (a.n_idx != 0 and (a.codes % 16 != 0 or (a.idx | a.cbase) % 8 != 0)) return false;
    return a.flags & 1 == 0 or (a.gh > 0 and @rem(a.heads, a.gh) == 0 and (a.cos | a.sin | a.suh | a.xh) % 8 == 0);
}
pub fn qKvNormOk(a: *const QKvNormArgs) bool {
    return a.rows > 0 and a.xs >= 1280 and @rem(a.xs, 4) == 0 and (a.s1 == 0 or a.h1 != 0) and
        (a.x | a.w | a.out | a.s0 | a.h0 | a.s1 | a.h1 | a.y | a.wk | a.cos | a.sin | a.pos | a.kout | a.ring | a.slots) % 8 == 0;
}
pub fn kvStoreOk(a: *const KvStoreArgs) bool {
    if (a.rows <= 0 or (a.d != 512 and a.d != 128) or a.codes % 4 != 0) return false;
    if ((a.w | a.lat | a.cos | a.sin | a.gpos | a.target) % 8 != 0) return false;
    if (a.flags & 2 == 0) return a.kv % 8 == 0;
    return a.gate != 0 and a.raw_kv != 0 and a.raw_score != 0 and (a.kv | a.gate | a.raw_kv | a.raw_score) % 16 == 0 and (a.rslot | a.gi) % 8 == 0;
}
pub fn ropeQdOk(a: *const RopeQdArgs) bool {
    return a.rows > 0 and (a.x | a.out | a.cos | a.sin | a.pos) % 8 == 0;
}
pub fn ropeHeadsOk(a: *const RopeHeadsArgs) bool {
    return a.rows > 0 and a.h > 0 and a.rd > 0 and @rem(a.rd, 8) == 0 and a.hd >= a.rd and @rem(a.hd, 8) == 0 and
        a.x % 16 == 0 and (a.cos | a.sin) % 4 == 0 and a.pos % 8 == 0;
}
pub fn attnScoreGrid(rows: i32, heads: i32, n_idx: i32) Grid {
    return .{ .x = @intCast(rows), .y = @intCast(@divTrunc(heads, 32)), .z = 4 + (@as(u32, @intCast(n_idx)) + 31) / 32, .threads = 256 };
}
pub fn attnValueGrid(rows: i32, heads: i32) Grid {
    return .{ .x = @intCast(rows), .y = @intCast(@divTrunc(heads, 16)), .z = 4, .threads = 256 };
}
pub fn attnScratch(rows: usize, heads: usize) usize {
    return rows * heads * 1440;
}
pub fn qKvNormGrid(rows: i32) Grid {
    return .{ .x = @intCast(rows), .y = 2, .z = 1, .threads = 320 };
}
pub fn kvStoreGrid(rows: i32, d: i32) Grid {
    return .{ .x = @intCast(rows), .y = 1, .z = 1, .threads = @intCast(@divTrunc(d, 4)) };
}
pub fn ropeQdGrid(rows: i32) Grid {
    return .{ .x = @intCast(rows), .y = 4, .z = 1, .threads = 256 };
}
pub fn ropeHeadsGrid(rows: i32, h: i32, rd: i32) Grid {
    return .{ .x = @intCast((@as(u64, @intCast(rows)) * @as(u64, @intCast(h)) * @as(u64, @intCast(rd)) / 8 + 255) / 256), .y = 1, .z = 1, .threads = 256 };
}

// ---- index_abi.h ----

pub const index_k = 512;
pub const index_pool = 2048;
pub const index_n_max = 2097152;

pub const IndexArgs = extern struct { q: u64 = 0, k: u64 = 0, ks: u64 = 0, w: u64 = 0, vis: u64 = 0, base: u64 = 0, out: u64 = 0, tmax: u64 = 0, bmax: u64 = 0, cblk: u64 = 0, err: u64 = 0, rows: i32 = 0, n: i32 = 0, rb: i32 = 0, pad0: i32 = 0 };
pub const IndexSelectArgs = extern struct { score: u64 = 0, tmax: u64 = 0, bmax: u64 = 0, vis: u64 = 0, cblk: u64 = 0, out: u64 = 0, pool: u64 = 0, rows: i32 = 0, n: i32 = 0, k: i32 = 0, pad0: i32 = 0 };

/// rb_max: 4 for index_score_t2, 0 for index_cand, which reads no rb.
pub fn indexOk(a: *const IndexArgs, rb_max: i32) bool {
    if (a.rows < 1 or a.n < 1 or a.n > index_n_max) return false;
    if (if (rb_max != 0) a.rb < 1 or a.rb > rb_max else a.cblk == 0) return false;
    return (a.q | a.out | a.tmax | a.bmax) % 16 == 0 and (a.k | a.vis | a.base) % 8 == 0 and (a.ks | a.cblk | a.err) % 4 == 0 and a.w % 2 == 0;
}
pub fn indexSelectOk(a: *const IndexSelectArgs) bool {
    return a.rows >= 1 and a.n >= 1 and a.n <= index_n_max and a.k == index_k and (a.score | a.tmax | a.bmax) % 16 == 0 and
        (a.vis | a.out) % 8 == 0 and (a.cblk | a.pool) % 4 == 0 and (a.pool == 0 or a.bmax != 0);
}

// ---- route.h ----

pub const route_rows = 16;
pub const gate_logits_block = 128;
pub const route_parts_block = 256;
pub const swiglu_block = 128;
pub const argmax_block = 256;
pub const topk_block = 1024;
pub const head_tile = 4096;
pub const head_want = 64;

pub const GateLogitsArgs = extern struct { x: u64 = 0, w: u64 = 0, lg: u64 = 0, xs: i64 = 0, rows: i32 = 0, pad0: i32 = 0 };
pub const RoutePartsArgs = extern struct { s: u64 = 0, bias: u64 = 0, pick: u64 = 0, wts: u64 = 0, scale: f32 = 0, shared_id: i32 = 0, ne: i32 = 0, topk: i32 = 0, slots: i32 = 0, kc: i32 = 0 };
pub const SwigluArgs = extern struct { g: u64 = 0, u: u64 = 0, suh: u64 = 0, h: u64 = 0, ld: i64 = 0, ldh: i64 = 0, rows: i32 = 0, width: i32 = 0, limit: f32 = 0, pad0: i32 = 0 };
pub const HeadArgmaxArgs = extern struct { logits: u64 = 0, out: u64 = 0, scratch: u64 = 0, ld: i64 = 0, n: i32 = 0, rows: i32 = 0 };
pub const HeadTopkArgs = extern struct { logits: u64 = 0, out: u64 = 0, scratch: u64 = 0, ld: i64 = 0, stride: i64 = 0, n: i32 = 0, rows: i32 = 0, want: i32 = 0, first: i32 = 0 };

pub fn gateLogitsOk(a: *const GateLogitsArgs) bool {
    return (a.x | a.w) % 16 == 0 and a.lg % 4 == 0 and a.xs >= 5120 and @rem(a.xs, 8) == 0 and a.rows >= 1;
}
pub fn routePartsOk(a: *const RoutePartsArgs) bool {
    return a.s % 16 == 0 and (a.bias | a.pick | a.wts) % 4 == 0 and a.ne >= 1 and a.ne <= 512 and
        a.topk >= 1 and a.topk <= a.ne and a.topk <= a.slots and a.slots <= 256 and a.kc >= 0;
}
pub fn swigluOk(a: *const SwigluArgs) bool {
    return (a.g | a.u) % 16 == 0 and (a.h | a.suh) % 8 == 0 and @rem(a.ld, 4) == 0 and @rem(a.ldh, 4) == 0 and
        a.ld >= a.width and a.ldh >= a.width and a.width >= 128 and @rem(a.width, 128) == 0 and a.rows >= 1;
}
pub fn swigluGrid(rows: i32, width: i32) u32 {
    return @intCast(@divTrunc(rows * @divTrunc(width, 128) + 3, 4));
}
pub fn swigluPlainGrid(rows: i32, width: i32) u32 {
    return @intCast(@divTrunc(@as(i64, rows) * width + 127, 128));
}
pub const HeadFiniteArgs = extern struct { logits: u64 = 0, out: u64 = 0, ld: i64 = 0, n: i32 = 0, rows: i32 = 0 };
pub const finite_block = 256;
pub fn headFiniteOk(a: *const HeadFiniteArgs) bool {
    return (a.logits | a.out) % 4 == 0 and a.n >= 1 and a.n <= 131072 and a.ld >= a.n and a.rows >= 1 and a.rows <= 16;
}

pub fn headArgmaxOk(a: *const HeadArgmaxArgs) bool {
    return (a.logits | a.out) % 4 == 0 and a.scratch % 8 == 0 and a.n >= 1 and a.ld >= a.n and a.rows >= 1;
}
pub fn headTopkOk(a: *const HeadTopkArgs) bool {
    return a.logits % 4 == 0 and (a.out | a.scratch) % 8 == 0 and @rem(a.stride, 8) == 0 and a.n >= 1 and a.n <= 131072 and
        a.ld >= a.n and a.rows >= 1 and a.want >= 1 and a.want <= head_want and a.stride >= 8 + 8 * @as(i64, a.want);
}
pub fn argmaxScratch(rows: usize) usize {
    return rows * 16;
}
pub fn topkScratch(rows: usize, n: usize) usize {
    return rows * (16 + (n + head_tile - 1) / head_tile * head_want * 8);
}
pub fn headTiles(n: i32) u32 {
    return @intCast(@divTrunc(n + head_tile - 1, head_tile));
}

// ---- link.h: the card's side of the slab ----

pub const link_block = 256;
/// The loop entry kernels' block (loop.h's TF_DS_CARD_LOOP_ENTRY_BLOCK): entry_mid and loop_cd
/// are __launch_bounds__(128) and their reductions are written for 128 threads.
pub const entry_block = 128;
pub const link_state_bytes = 64;
pub const spans_max = 58; // an image: 40 rings, 12 pass-1 rings, 3 x 2 raw stores
const publish_chunk = 131072;
const spans_chunk = 16384;
const wait_ns_max = 600_000_000_000;

pub const PollArgs = extern struct { slab: u64 = 0, state: u64 = 0, dst: u64 = 0, wait_ns: u64 = 0, src: u32 = 0, bytes: u32 = 0, flag: u32 = 0, epoch: u32 = 0, fault: u32 = 0, pad0: u32 = 0 };
pub const Part = extern struct { src: u64 = 0, dst: u32 = 0, bytes: u32 = 0 };
pub const PublishArgs = extern struct { slab: u64 = 0, state: u64 = 0, part: [3]Part = @splat(.{}), flag: u32 = 0, epoch: u32 = 0, group: u32 = 0, pad0: u32 = 0 };
pub const Span = extern struct { dst: u64 = 0, src: u64 = 0, bytes: u64 = 0 };
pub const SpansArgs = extern struct {
    n: u64 = 0,
    s: [spans_max]Span = @splat(.{}),

    /// One copy between the card and the staging memory, either way.
    pub fn put(a: *SpansArgs, to_card: bool, card: u64, staging: u64, bytes: u64) void {
        std.debug.assert(a.n < spans_max); // (a builder that emits more than spans_max is a bug, not a refusal)
        a.s[@intCast(a.n)] = .{ .dst = if (to_card) card else staging, .src = if (to_card) staging else card, .bytes = bytes };
        a.n += 1;
    }
};

/// Where a launch of the link's kernels finds the slab, the link state and the round.
pub const At = struct { slab: u64, state: u64, wait_ns: u64, epoch: u32, group: u32, start: u32, rows: u32 };

/// Whether the slab has a place for the group's rows at layer l; where not, a launch is all zero, which its ok refuses.
fn placed(a: At, l: usize, start: u32) bool {
    return a.group < slab.max_groups and l < slab.max_steps and a.rows >= 1 and a.rows <= slab.max_group_rows and start <= slab.max_rows - a.rows;
}

/// tf_ds_card_poll_sum: step's routed sum into dst, fp32 [rows, 5120].
pub fn pollSum(a: At, step: usize, dst: u64) PollArgs {
    if (!placed(a, step, 0)) return .{};
    return .{
        .slab = a.slab,
        .state = a.state,
        .dst = dst,
        .wait_ns = a.wait_ns,
        .src = @intCast(slab.sum_off + a.group * slab.part_step),
        .bytes = a.rows * slab.part_row,
        .flag = @intCast(slab.flagAt(.ret, a.group, step)),
        .epoch = a.epoch,
        .fault = @bitCast(slab.Fault{ .why = .timeout, .at = .ret, .group = @intCast(a.group), .step = @intCast(step) }),
    };
}
/// tf_ds_card_poll_engram: the group's rows of Engram layer j (layer l of the model) into dst, bf16 [rows, 6144].
pub fn pollEngram(a: At, l: usize, j: usize, dst: u64) PollArgs {
    if (j >= slab.engram_layers or !placed(a, l, a.start)) return .{};
    return .{
        .slab = a.slab,
        .state = a.state,
        .dst = dst,
        .wait_ns = a.wait_ns,
        .src = @intCast(slab.engram_off + j * slab.engram_step + a.start * slab.engram_row),
        .bytes = a.rows * slab.engram_row,
        .flag = @intCast(slab.flagAt(.engram, 0, j)),
        .epoch = a.epoch,
        .fault = @bitCast(slab.Fault{ .why = .timeout, .at = .engram, .group = @intCast(a.group), .step = @intCast(l) }),
    };
}
fn publish(a: At, f: slab.Flag, index: usize) PublishArgs {
    return .{ .slab = a.slab, .state = a.state, .flag = @intCast(slab.flagAt(f, a.group, index)), .epoch = a.epoch, .group = a.group };
}
/// tf_ds_card_publish_x: layer l's expert input and choice.
pub fn publishX(a: At, step: usize, x: u64, pick: u64, wts: u64) PublishArgs {
    if (!placed(a, step, 0)) return .{};
    var p = publish(a, .pub_x, step);
    const o = a.group * slab.x_step;
    p.part = .{
        .{ .src = x, .dst = @intCast(slab.x_off + o), .bytes = a.rows * slab.x_row },
        .{ .src = pick, .dst = @intCast(slab.pick_off + o), .bytes = a.rows * slab.pick_row },
        .{ .src = wts, .dst = @intCast(slab.wts_off + o), .bytes = a.rows * slab.pick_row },
    };
    return p;
}
/// tf_ds_card_publish_taps: bf16 [rows, 3, 5120].
pub fn publishTaps(a: At, taps: u64) PublishArgs {
    if (!placed(a, 0, a.start)) return .{};
    var p = publish(a, .taps, 0);
    p.part[0] = .{ .src = taps, .dst = @intCast(slab.taps_off + a.start * slab.taps_row), .bytes = a.rows * slab.taps_row };
    return p;
}
/// tf_ds_card_publish_head: the group's logits, tokens or candidates.
pub fn publishHead(a: At, head: slab.HeadOut, out: u64) PublishArgs {
    if (!placed(a, 0, a.start)) return .{};
    var p = publish(a, .head, 0);
    const off: usize, const row: u32 = switch (head) {
        .full => .{ slab.logits_off, slab.logits_row },
        .argmax => .{ slab.tok_off, 4 },
        .candidates => .{ slab.cand_off, slab.cand_stride },
    };
    p.part[0] = .{ .src = out, .dst = @intCast(off + a.start * row), .bytes = a.rows * row };
    return p;
}

pub fn publishGrid(a: *const PublishArgs) u32 {
    const m = @max(a.part[0].bytes, a.part[1].bytes, a.part[2].bytes);
    return if (m == 0) 1 else (m + publish_chunk - 1) / publish_chunk;
}
/// 0: nothing to copy, no launch.
pub fn spansGrid(a: *const SpansArgs) u32 {
    var g: u32 = 0;
    for (a.s[0..@intCast(a.n)]) |s| g += @intCast((s.bytes + spans_chunk - 1) / spans_chunk);
    return g;
}

fn flagOk(flag: u32) bool {
    return flag >= slab.flags_off and flag < slab.Flag.off(.engram) + slab.flag_group and flag % slab.flag_step == 0;
}
fn rangeOk(off: u32, bytes: u32) bool {
    return off >= slab.x_off and off <= slab.bytes and bytes <= slab.bytes - off;
}
pub fn pollOk(a: *const PollArgs) bool {
    return a.slab != 0 and a.slab % 4096 == 0 and a.state != 0 and a.state % 4 == 0 and a.dst != 0 and a.dst % 16 == 0 and a.src % 16 == 0 and
        a.bytes != 0 and a.bytes % 16 == 0 and rangeOk(a.src, a.bytes) and flagOk(a.flag) and a.fault & 255 == @backingInt(slab.Why.timeout) and
        a.wait_ns != 0 and a.wait_ns <= wait_ns_max;
}
pub fn publishOk(a: *const PublishArgs) bool {
    for (a.part, 0..) |p, i| {
        if (p.bytes == 0) continue;
        if (p.src == 0 or p.src % 4 != 0 or p.dst % 4 != 0 or p.bytes % 4 != 0 or !rangeOk(p.dst, p.bytes)) return false;
        for (a.part[0..i]) |o| if (o.bytes != 0 and p.dst < o.dst + o.bytes and o.dst < p.dst + p.bytes) return false;
    }
    return a.slab != 0 and a.slab % 4096 == 0 and a.state != 0 and a.state % 4 == 0 and a.part[0].bytes != 0 and a.group < slab.max_groups and flagOk(a.flag);
}
pub fn spansOk(a: *const SpansArgs) bool {
    if (a.n > spans_max) return false;
    for (a.s[0..@intCast(a.n)]) |s| if (s.bytes != 0 and (s.dst == 0 or s.src == 0 or (s.dst | s.src | s.bytes) % 4 != 0)) return false;
    return true;
}

/// tf_ds_card_spans_image: slot `slot`'s image in Model.snapCopy's order. rings and raws: slot 0's addresses.
/// pass_rings: the loop resident's pass-1 rings (none: the stock image), between the rings and the raws.
pub fn spansImage(slab_at: u64, buf: usize, to_card: bool, slot: usize, rings: *const [slab.layers]u64, pass_rings: []const u64, raws: *const [6]u64) SpansArgs {
    std.debug.assert(pass_rings.len <= slab.pass_layers);
    var a: SpansArgs = .{};
    var at = slab_at + slab.state_off + buf * slab.state_step;
    for (rings) |r| {
        a.put(to_card, r + slot * slab.ring_bytes, at, slab.ring_bytes);
        at += slab.ring_bytes;
    }
    for (pass_rings) |r| {
        a.put(to_card, r + slot * slab.ring_bytes, at, slab.ring_bytes);
        at += slab.ring_bytes;
    }
    for (raws) |r| {
        a.put(to_card, r + slot * slab.raw_bytes, at, slab.raw_bytes);
        at += slab.raw_bytes;
    }
    std.debug.assert(a.n == slab.layers + pass_rings.len + 6); // (40 rings, the pass-1 rings, 6 raw stores)
    return a;
}
/// tf_ds_card_spans_pool, by slab.poolSpans' list. planes: [pool layer][plane], row 0.
pub fn spansPool(slab_at: u64, buf: usize, to_card: bool, base: usize, from: usize, to: usize, planes: *const [4][4]u64) error{BadPiece}!SpansArgs {
    var list: [slab.pool_spans]slab.PoolSpan = undefined;
    _ = try slab.poolSpans(base, from, to, &list);
    var a: SpansArgs = .{};
    for (list) |p| a.put(to_card, planes[p.pool][p.plane] + p.first * slab.plane_row[p.plane], slab_at + slab.state_off + buf * slab.state_step + p.off, p.len);
    return a;
}

// ---- the R5-A loop-adapter kernels (loop.cu, loop.h): the entry transform, the projection
// LoRA deltas, the row-local reduction and LoopCD. The args mirror loop.h's structs field for
// field (the kernels take them by value); the ok checks see the arguments only.

pub const LoopLoraAArgs = extern struct {
    x: u64,
    a: u64,
    t: u64,
    ldx: u64,
    x_gstride: u64,
    a_gstride: u64,
    k: u32,
    c: u32,
    r: u32,
    g: u32,
    x_kind: u32,
    a_kind: u32,
    pad0: u32 = 0,
};

pub const LoopLoraBArgs = extern struct {
    t: u64,
    b: u64,
    out: u64,
    t_gstride: u64,
    b_gstride: u64,
    o_gstride: u64,
    ldo: u64,
    t_ld: u32,
    n: u32,
    r: u32,
    g: u32,
    out_kind: u32,
    b_kind: u32,
    pad0: u32 = 0,
    scale: f32,
};

pub const LoopEntryMidArgs = extern struct {
    anchor: u64,
    s: u64,
    a: u64,
    mid: u64,
    stat: u64,
    rs: u32,
    d: u32,
    pad0: u32 = 0,
};

pub const LoopEntryOutArgs = extern struct {
    anchor: u64,
    s: u64,
    stat: u64,
    mid: u64,
    b: u64,
    gs: u64,
    gm: u64,
    out: u64,
    r: u32,
    hc: u32,
    d: u32,
    pad0: u32 = 0,
};

pub const LoopCdArgs = extern struct {
    final: u64,
    ref: u64,
    out: u64,
    rs: u32,
    d: u32,
    pad0: u32 = 0,
    omega: f32,
};

pub const LoopReduceAddArgs = extern struct {
    base: u64,
    delta0: u64,
    delta1: u64,
    out: u64,
    count: u64,
};

pub const loop_max_d = 5120; // TF_DS_CARD_LOOP_MAX_D: the model's hidden width, the most an entry kernel takes

fn loopAddr(v: u64) bool {
    return v != 0 and v % 4 == 0;
}

pub fn loopLoraAOk(a: *const LoopLoraAArgs) bool {
    return loopAddr(a.x) and loopAddr(a.a) and loopAddr(a.t) and a.k > 0 and (a.c == 16 or a.c == 32) and
        a.r > 0 and a.g > 0 and a.g <= 65535 and a.x_kind <= 1 and a.a_kind <= 2;
}

pub fn loopLoraBOk(a: *const LoopLoraBArgs) bool {
    return loopAddr(a.t) and loopAddr(a.b) and loopAddr(a.out) and a.n > 0 and a.r > 0 and a.g > 0 and
        a.g <= 65535 and a.t_ld >= 16 and a.out_kind <= 2 and a.b_kind <= 1;
}

pub fn loopEntryMidOk(a: *const LoopEntryMidArgs) bool {
    return loopAddr(a.anchor) and loopAddr(a.s) and loopAddr(a.a) and loopAddr(a.mid) and loopAddr(a.stat) and
        a.rs > 0 and a.d > 0 and a.d <= loop_max_d;
}

pub fn loopEntryOutOk(a: *const LoopEntryOutArgs) bool {
    return loopAddr(a.anchor) and loopAddr(a.s) and loopAddr(a.stat) and loopAddr(a.mid) and loopAddr(a.b) and
        loopAddr(a.gs) and loopAddr(a.gm) and loopAddr(a.out) and a.r > 0 and a.hc > 0 and a.d > 0 and a.d <= loop_max_d and
        a.out != a.anchor and a.out != a.s;
}

pub fn loopCdOk(a: *const LoopCdArgs) bool {
    return loopAddr(a.final) and loopAddr(a.ref) and loopAddr(a.out) and a.rs > 0 and a.d > 0 and a.d <= loop_max_d and
        a.out != a.ref;
}

pub fn loopReduceAddOk(a: *const LoopReduceAddArgs) bool {
    return loopAddr(a.base) and loopAddr(a.delta0) and loopAddr(a.delta1) and loopAddr(a.out) and a.count > 0;
}

pub fn loopLoraAGrid(a: *const LoopLoraAArgs) struct { x: u32, y: u32, z: u32 } {
    return .{ .x = (a.r + 3) / 4, .y = a.g, .z = a.c / 2 };
}

pub fn loopLoraBGrid(a: *const LoopLoraBArgs) struct { x: u32, y: u32, z: u32 } {
    return .{ .x = (a.n + 255) / 256, .y = (a.r + 7) / 8, .z = a.g };
}

pub fn loopEntryOutGrid(a: *const LoopEntryOutArgs) struct { x: u32, y: u32, z: u32 } {
    return .{ .x = a.r * a.hc, .y = (a.d + 255) / 256, .z = 1 };
}

pub fn loopReduceAddGrid(a: *const LoopReduceAddArgs) u32 {
    const g = (a.count + 255) / 256;
    return @intCast(if (g > 65535) 65535 else g);
}
