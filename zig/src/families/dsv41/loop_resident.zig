//! R5-A resident device state: adapter slices, pass-1 SWA rings, loop-turn scratch, and arena layout.
const std = @import("std");
const gpu = @import("gpu");
const Config = @import("config.zig").Config;
const loop_adapter = @import("loop_adapter.zig");
const loop_ops = @import("loop_ops.zig");
const loop_lora = @import("loop_lora.zig");
const loop_reference = @import("loop_reference.zig");
const prompt = @import("prompt.zig");
const weights = @import("weights.zig");

pub const Dims = loop_adapter.Dims;
pub const Mode = loop_adapter.Mode;
pub const Round = loop_adapter.host.Round;
pub const HostAdapter = loop_adapter.HostAdapter;
pub const Slice = loop_adapter.Slice;
pub const Site = loop_adapter.Site;
pub const sites = loop_adapter.host.sites;
pub const Pair = loop_lora.Pair;
pub const Layer = loop_lora.Layer;
pub const Ctx = loop_lora.Ctx;

/// R5-A's trained core. LOOP_ZERO uses the same schedule without adapter weights.
pub const default_core = [2]u32{ 24, 36 };

pub fn dimsOf(c: *const Config) Dims {
    return .{
        .dim = c.hidden,
        .hc = c.hc,
        .heads = c.heads,
        .head_dim = c.head_dim,
        .q_rank = c.q_lora,
        .o_rank = c.o_lora,
        .o_groups = c.o_groups,
        .inter = c.expert_width,
        .experts = c.experts,
        .layers = c.layers,
        .lora_rank = 16,
        .entry_rank = 128,
        .lora_scale = 2.0,
    };
}

/// The core must start at an indexer source and leave every stateful source, the replay cut, Engram
pub fn validateCoreShape(c: *const Config, cr: [2]u32) !void {
    const cs = cr[0];
    const ce = cr[1];
    if (!(0 < cs and cs < ce and ce <= c.layers)) return error.LoopCoreShape;
    if (!c.index_sources.has(cs)) return error.LoopCoreShape;
    if (c.candidate_source >= cs) return error.LoopCoreShape;
    for (c.kv_sources.slice()) |x| if (x >= cs) return error.LoopCoreShape;
    if (c.layers / 2 >= cs) return error.LoopCoreShape;
    for (c.engram_layers.slice()) |x| if (x >= cs and x <= ce) return error.LoopCoreShape;
    for (c.dspark_taps.slice()) |x| if (x < ce) return error.LoopCoreShape;
}

const loop_plan = @import("loop_plan.zig");
pub const Entry = loop_plan.Entry;
pub const Plan = loop_plan.Plan;
const Carve = loop_plan.Carve;
const LayerAt = loop_plan.LayerAt;
const layerLayout = loop_plan.layerLayout;
const entryLayout = loop_plan.entryLayout;
const regionLayout = loop_plan.regionLayout;
const LayerAtBf16 = loop_plan.LayerAtBf16;
const layerLayoutBf16 = loop_plan.layerLayoutBf16;
pub const plan = loop_plan.plan;
pub const entry_tile_rows = loop_plan.entry_tile_rows;

pub const Shape = struct {
    rank: usize,
    world: usize,
    streams: usize,
    ring_bytes: usize,
    anchor_rows: usize,
    cd_omega: f32 = 0,
    fused: bool = true, // the fused BF16 LoRA (loop_lora.fusedFromEnv): bf16 A^T/B^T copies through hipBLAS
    decode_bf16: bool = false, // TF_DS_LORA_DECODE_BF16=1: opt-in bf16_t decode kernels (default fp32_t)
};

pub const Device = struct {
    d: *const gpu.Driver,
    stream: gpu.Stream,
    arena: *prompt.Arena,
    k: loop_ops.Kernels,
    layers: ?[]const weights.Layer = null,
};

pub const Loop = struct {
    mode: Mode,
    core: [2]u32,
    coda: [2]u32,
    scale: f32,
    digest: u64,
    cd_omega: f32 = 0,
    round: Round = .oracle,
    layers: [loop_adapter.host.max_layers]?Layer = @splat(null),
    entry: ?Entry = null,
    pass_rings: []u64 = &.{}, // [core_len], each streams * ring_bytes, zeroed at upload (gpa-owned)
    anchor_h: u64 = 0, // bf16 [anchor_rows, hc, D]
    anchor_pre: u64 = 0, // f32 [anchor_rows, hc]
    pending_gm: u64 = 0, // loop turn: fp32 [world, anchor_rows, D]
    pending_post: u64 = 0, // loop turn: fp32 [anchor_rows, hc]
    pending_comb: u64 = 0, // loop turn: fp32 [anchor_rows, hc, hc]
    t: u64 = 0,
    sh_g: u64 = 0,
    sh_u: u64 = 0,
    sh_hh: u64 = 0,
    sh_out: u64 = 0,
    e_mid: u64 = 0,
    e_stat: u64 = 0,
    sh_tmp_g: u64 = 0,
    sh_tmp_u: u64 = 0,
    sh_cnt_g: u64 = 0,
    sh_cnt_u: u64 = 0,
    sh_cnt_d: u64 = 0,
    e_x: u64 = 0,
    fused: bool = false,
    decode_bf16: bool = false,
    anchor_rows: usize = 0,
    plan: Plan = .{},
    k: loop_ops.Kernels,

    pub fn deinit(l: *Loop, gpa: std.mem.Allocator) void {
        gpa.free(l.pass_rings);
        l.* = undefined;
    }

    /// Pass-1 ring of core layer `li`; null outside the core.
    pub fn passRing(l: *const Loop, li: usize) ?u64 {
        if (li < l.core[0] or li >= l.core[1]) return null;
        return l.pass_rings[li - l.core[0]];
    }

    /// LoopCD-Hidden is a depth-2 coda input transform for the trained R5-A schedule.
    pub fn cdActive(l: *const Loop) bool {
        return l.mode == .r5a and l.cd_omega != 0;
    }

    /// The visit schedule for layers [li, end) (the core twice when it lies in the stretch).
    pub fn visits(l: *const Loop, li: usize, end: usize) VisitIter {
        return visitsOf(l.mode, l.core, &l.layers, li, end);
    }
};

fn put(d: *const gpu.Driver, dst: u64, bytes: []const u8) !void {
    try gpu.copyH2D(d, dst, bytes);
}

fn putF32(d: *const gpu.Driver, dst: u64, values: []const f32) !void {
    try put(d, dst, std.mem.sliceAsBytes(values));
}

/// [A1 | A2] [k, 2r] from two A [k, r] matrices, the packed lora_a layout of in_a and sh_a.
pub fn transposeF32(a: []const f32, k: usize, r: usize, out: []f32) void {
    for (0..k) |i| {
        for (0..r) |j| {
            out[j * k + i] = a[i * r + j];
        }
    }
}

/// A [k, r] f32 -> coalesced f32 A^T [r, k] uploaded to device.
fn putAF32T(d: *const gpu.Driver, dst: u64, a: []const f32, k: usize, r: usize, buf: []f32) !void {
    transposeF32(a, k, r, buf[0 .. r * k]);
    try putF32(d, dst, buf[0 .. r * k]);
}

/// A [k, r] f32 row-major -> the GEMM's bf16 w [r, k] (transposed: out[j * k + i] = bf16(a[i * r + j])).
fn transposeBf16(a: []const f32, k: usize, r: usize, out: []u16) void {
    for (0..k) |i| {
        for (0..r) |j| {
            out[j * k + i] = loop_reference.f32ToBf16(a[i * r + j]);
        }
    }
}

/// B [r, n] f32 -> the pre-scaled GEMM bf16 w [n, r]: out[j * r + i] = bf16(b[i * n + j] * scale).
fn transposeBf16Scaled(b: []const f32, r: usize, n: usize, scale: f32, out: []u16) void {
    for (0..r) |i| {
        for (0..n) |j| {
            out[j * r + i] = loop_reference.f32ToBf16(b[i * n + j] * scale);
        }
    }
}

/// a packed A [k, 2r] f32 (columns [a1 | a2]) -> the GEMM's bf16 w [2r, k] (transposed).
fn transposePackedBf16(pair: []const f32, k: usize, r: usize, out: []u16) void {
    for (0..k) |i| {
        for (0..2 * r) |j| {
            out[j * k + i] = loop_reference.f32ToBf16(pair[i * 2 * r + j]);
        }
    }
}

/// a single LoRA A [k, r] -> the GEMM's w [r, k] bf16 (transposed, unscaled).
fn putA(d: *const gpu.Driver, dst: u64, a: []const f32, k: usize, r: usize, buf: []u16) !void {
    transposeBf16(a, k, r, buf[0 .. r * k]);
    try put(d, dst, std.mem.sliceAsBytes(buf[0 .. r * k]));
}

/// a single LoRA B [r, n] -> the pre-scaled GEMM w [n, r] bf16 (transposed).
fn putB(d: *const gpu.Driver, dst: u64, b: []const f32, r: usize, n: usize, scale: f32, buf: []u16) !void {
    transposeBf16Scaled(b, r, n, scale, buf[0 .. n * r]);
    try put(d, dst, std.mem.sliceAsBytes(buf[0 .. n * r]));
}

pub fn packPair(a1: []const f32, a2: []const f32, out: []f32, k: usize, r: usize) void {
    for (0..k) |row| {
        @memcpy(out[row * 2 * r ..][0..r], a1[row * r ..][0..r]);
        @memcpy(out[row * 2 * r + r ..][0..r], a2[row * r ..][0..r]);
    }
}

fn sharedBytes(layers: []const weights.Layer, cr: [2]u32, coda: [2]u32) !usize {
    if (coda[1] > layers.len) return error.LoopNoLayer;
    var total: usize = 0;
    var li = cr[0];
    while (li < coda[1]) : (li += 1) {
        if (layers[li].shared != null) continue;
        const ex = &layers[li].experts;
        for ([3][2]u64{ ex.shared_gate, ex.shared_up, ex.shared_down }) |tr| {
            if (tr[0] == 0 or tr[1] == 0) return error.LoopSharedExpert;
            total += std.mem.alignForward(usize, @intCast(tr[1]), 256);
        }
    }
    return total;
}

/// weights.Experts' shared trellises are raw [K/16, N/16, w16] tile order; exl3_linear needs strips.
fn sharedViews(gpa: std.mem.Allocator, dev: Device, sc: *Carve, ex: *const weights.Experts, d: Dims, world: usize) ![3]weights.Linear {
    if (ex.count == 0 or ex.dims != d.dim or ex.width != d.inter / world or ex.down_k != d.inter / world or ex.down_n != d.dim) return error.LoopSharedExpert;
    const e: usize = ex.count - 1;
    const k2 = ex.shared_k2;
    for (k2) |v| if (v == 0) return error.LoopSharedExpert;
    var out = [3]weights.Linear{
        .{ .words = ex.shared_gate[0], .suh = ex.suh_g + e * ex.dims * 2, .svh = ex.svh_g + e * ex.width * 2, .k = ex.dims, .n = ex.width, .k2 = k2[0] },
        .{ .words = ex.shared_up[0], .suh = ex.suh_u + e * ex.dims * 2, .svh = ex.svh_u + e * ex.width * 2, .k = ex.dims, .n = ex.width, .k2 = k2[1] },
        .{ .words = ex.shared_down[0], .suh = ex.suh_d + e * ex.down_k * 2, .svh = ex.svh_d + e * ex.down_n * 2, .k = ex.down_k, .n = ex.down_n, .k2 = k2[2] },
    };
    for (&out, [3][2]u64{ ex.shared_gate, ex.shared_up, ex.shared_down }, 0..) |*lin, tr, j| {
        const len: usize = @intCast(tr[1]);
        if (tr[0] == 0 or lin.k % 16 != 0 or lin.n % 128 != 0 or @as(u64, lin.k) * lin.n * k2[j] / 16 != len) return error.LoopSharedExpert;
        const raw = try gpa.alloc(u8, len);
        defer gpa.free(raw);
        const striped = try gpa.alloc(u8, len);
        defer gpa.free(striped);
        try gpu.copyD2H(dev.d, raw, tr[0]);
        weights.strips(raw, striped, @as(usize, lin.k) / 16, @as(usize, lin.n) / 16, @as(usize, k2[j]) * 16);
        const dst = sc.take(len);
        try gpu.copyH2D(dev.d, dst, striped);
        lin.words = dst;
    }
    return out;
}

fn uploadLayer(gpa: std.mem.Allocator, dev: Device, h: *const HostAdapter, at: ?LayerAt, fat: ?LayerAtBf16, sc: *Carve, li: usize, sh: Shape, lay: ?*const weights.Layer, d: Dims) !Layer {
    var s: [sites.len]Slice = undefined;
    var n: usize = 0;
    defer for (s[0..n]) |*x| x.free(gpa);
    for (sites, 0..) |site, i| {
        s[i] = try h.slice(gpa, li, site, sh.rank, sh.world);
        n += 1;
    }
    const S = struct {
        fn of(all: *const [sites.len]Slice, site: Site) *const Slice {
            return &all[@backingInt(site)];
        }
    };
    const r = d.lora_rank;
    const packed_a = try gpa.alloc(f32, d.dim * 2 * r);
    defer gpa.free(packed_a);
    if (at) |a| {
        // the fp32 operands (decode and LORA_FP32=1): A stored transposed as [C
        const tbuf = try gpa.alloc(f32, @max(2 * r * d.dim, r * @max(d.groupIn(), d.inter / sh.world)));
        defer gpa.free(tbuf);
        packPair(S.of(&s, .wq_a).a, S.of(&s, .wkv).a, packed_a, d.dim, r);
        transposeF32(packed_a, d.dim, 2 * r, tbuf[0 .. 2 * r * d.dim]);
        try putF32(dev.d, a.in_a, tbuf[0 .. 2 * r * d.dim]);
        packPair(S.of(&s, .w1).a, S.of(&s, .w3).a, packed_a, d.dim, r);
        transposeF32(packed_a, d.dim, 2 * r, tbuf[0 .. 2 * r * d.dim]);
        try putF32(dev.d, a.sh_a, tbuf[0 .. 2 * r * d.dim]);
        try putF32(dev.d, a.wq_a_b, S.of(&s, .wq_a).b);
        try putF32(dev.d, a.wkv_b, S.of(&s, .wkv).b);
        const wqb = S.of(&s, .wq_b);
        try putAF32T(dev.d, a.wq_b_a, wqb.a, wqb.k, r, tbuf);
        try putF32(dev.d, a.wq_b_b, wqb.b);
        const wo = S.of(&s, .wo_a);
        for (0..wo.groups) |g| {
            try putAF32T(dev.d, a.wo_a_a + g * r * wo.k * 4, wo.a[g * wo.k * r ..][0 .. wo.k * r], wo.k, r, tbuf);
        }
        try putF32(dev.d, a.wo_a_b, wo.b);
        const wob = S.of(&s, .wo_b);
        try putAF32T(dev.d, a.wo_b_a, wob.a, wob.k, r, tbuf);
        try putF32(dev.d, a.wo_b_b, wob.b);
        try putF32(dev.d, a.w1_b, S.of(&s, .w1).b);
        try putF32(dev.d, a.w3_b, S.of(&s, .w3).b);
        const w2 = S.of(&s, .w2);
        try putAF32T(dev.d, a.w2_a, w2.a, w2.k, r, tbuf);
        try putF32(dev.d, a.w2_b, w2.b);
    }
    var fused: loop_lora.Fused = .{};
    if (fat) |fb| {
        // the fused BF16 operands (prompt GEMMs, decode bf16_t loop kernels): the GEMM's w is the transposed operand.
        const buf = try gpa.alloc(u16, @max(2 * r * d.dim, r * (d.heads / sh.world) * d.head_dim));
        defer gpa.free(buf);
        const scale = d.lora_scale;
        packPair(S.of(&s, .wq_a).a, S.of(&s, .wkv).a, packed_a, d.dim, r);
        transposePackedBf16(packed_a, d.dim, r, buf);
        try put(dev.d, fb.in_a, std.mem.sliceAsBytes(buf[0 .. 2 * r * d.dim]));
        packPair(S.of(&s, .w1).a, S.of(&s, .w3).a, packed_a, d.dim, r);
        transposePackedBf16(packed_a, d.dim, r, buf);
        try put(dev.d, fb.sh_a, std.mem.sliceAsBytes(buf[0 .. 2 * r * d.dim]));
        const wqa = S.of(&s, .wq_a);
        try putB(dev.d, fb.wq_a_b, wqa.b, r, wqa.n, scale, buf);
        const wkv = S.of(&s, .wkv);
        try putB(dev.d, fb.wkv_b, wkv.b, r, wkv.n, scale, buf);
        const wqb = S.of(&s, .wq_b);
        try putA(dev.d, fb.wq_b_a, wqb.a, wqb.k, r, buf);
        try putB(dev.d, fb.wq_b_b, wqb.b, r, wqb.n, scale, buf);
        const wob = S.of(&s, .wo_b);
        try putA(dev.d, fb.wo_b_a, wob.a, wob.k, r, buf);
        try putB(dev.d, fb.wo_b_b, wob.b, r, wob.n, scale, buf);
        const w1 = S.of(&s, .w1);
        try putB(dev.d, fb.w1_b, w1.b, r, w1.n, scale, buf);
        const w3 = S.of(&s, .w3);
        try putB(dev.d, fb.w3_b, w3.b, r, w3.n, scale, buf);
        const w2 = S.of(&s, .w2);
        try putA(dev.d, fb.w2_a, w2.a, w2.k, r, buf);
        try putB(dev.d, fb.w2_b, w2.b, r, w2.n, scale, buf);
        const wo = S.of(&s, .wo_a);
        for (0..wo.groups) |g| {
            try putA(dev.d, fb.wo_a_a + g * r * wo.k * 2, wo.a[g * wo.k * r ..][0 .. wo.k * r], wo.k, r, buf);
            try putB(dev.d, fb.wo_a_b + g * wo.n * r * 2, wo.b[g * r * wo.n ..][0 .. r * wo.n], r, wo.n, scale, buf);
        }
        fused = .{
            .in_a = fb.in_a,
            .wq_a_b = fb.wq_a_b,
            .wkv_b = fb.wkv_b,
            .wq_b = .{ .a = fb.wq_b_a, .b = fb.wq_b_b, .k = @intCast(wqb.k), .n = @intCast(wqb.n) },
            .wo_a_a = fb.wo_a_a,
            .wo_a_b = fb.wo_a_b,
            .wo_b = .{ .a = fb.wo_b_a, .b = fb.wo_b_b, .k = @intCast(wob.k), .n = @intCast(wob.n) },
            .sh_a = fb.sh_a,
            .w1_b = fb.w1_b,
            .w3_b = fb.w3_b,
            .w2 = .{ .a = fb.w2_a, .b = fb.w2_b, .k = @intCast(w2.k), .n = @intCast(w2.n) },
        };
    }
    const views: ?[3]weights.Linear = if (lay) |l| (if (l.shared) |shared| [3]weights.Linear{ shared.w1, shared.w3, shared.w2 } else try sharedViews(gpa, dev, sc, &l.experts, d, sh.world)) else null;
    const wq_b = S.of(&s, .wq_b);
    const wo_b = S.of(&s, .wo_b);
    const w2 = S.of(&s, .w2);
    return .{
        .in_a = if (at) |a| a.in_a else 0,
        .wq_a_b = if (at) |a| a.wq_a_b else 0,
        .wkv_b = if (at) |a| a.wkv_b else 0,
        .wq_b = .{ .a = if (at) |a| a.wq_b_a else 0, .b = if (at) |a| a.wq_b_b else 0, .k = @intCast(wq_b.k), .n = @intCast(wq_b.n) },
        .wo_a_a = if (at) |a| a.wo_a_a else 0,
        .wo_a_b = if (at) |a| a.wo_a_b else 0,
        .wo_b = .{ .a = if (at) |a| a.wo_b_a else 0, .b = if (at) |a| a.wo_b_b else 0, .k = @intCast(wo_b.k), .n = @intCast(wo_b.n) },
        .sh_a = if (at) |a| a.sh_a else 0,
        .w1_b = if (at) |a| a.w1_b else 0,
        .w3_b = if (at) |a| a.w3_b else 0,
        .w2 = .{ .a = if (at) |a| a.w2_a else 0, .b = if (at) |a| a.w2_b else 0, .k = @intCast(w2.k), .n = @intCast(w2.n) },
        .sh_gate = if (views) |v| v[0] else undefined,
        .sh_up = if (views) |v| v[1] else undefined,
        .sh_down = if (views) |v| v[2] else undefined,
        .fused = fused,
    };
}

/// Load this rank's adapter slices, zero the pass rings, and carve the loop-turn workspace.
pub fn upload(gpa: std.mem.Allocator, mode: Mode, host: ?*const HostAdapter, d: Dims, dev: Device, sh: Shape) !Loop {
    if (mode == .stock) return error.LoopStock;
    if (mode == .r5a and host == null) return error.LoopNeedsAdapter;
    if (sh.world != 2 or sh.rank >= sh.world) return error.LoopNeedsTp2;
    const cr: [2]u32 = if (host) |h| h.meta.core else default_core;
    const coda: [2]u32 = if (host) |h| h.meta.codaRange() else .{ default_core[1], @intCast(d.layers) };
    if (!(cr[0] < cr[1] and cr[1] <= d.layers and coda[0] == cr[1] and coda[1] <= d.layers)) return error.LoopCoreShape;
    const core_len: usize = cr[1] - cr[0];
    const sh_bytes = if (mode == .r5a) (if (dev.layers) |layers| try sharedBytes(layers, cr, coda) else 0) else 0;
    const router_layers: usize = if (mode == .r5a and dev.layers != null) (if (host) |h| h.routerLayerCount() else 0) else 0;
    const p = loop_plan.planWithRouter(mode, d, sh.world, cr, coda, sh.streams, sh.ring_bytes, sh.anchor_rows, sh_bytes, sh.fused, router_layers);
    var l: Loop = .{
        .mode = mode,
        .core = cr,
        .coda = coda,
        .scale = if (host) |h| h.meta.scale else 0,
        .digest = if (host) |h| h.digest else 0,
        .cd_omega = sh.cd_omega,
        .round = if (host) |h| h.meta.round else .oracle,
        .fused = sh.fused,
        .decode_bf16 = sh.decode_bf16,
        .anchor_rows = sh.anchor_rows,
        .plan = p,
        .k = dev.k,
    };
    const wbase: u64 = if (p.weights > 0) try dev.arena.take(p.weights) else 0;
    const rbase = try dev.arena.take(p.region);
    const sh_base = if (p.shared > 0) try dev.arena.take(p.shared) else 0;
    var sc: Carve = .{ .base = sh_base };
    var rc: Carve = .{ .base = rbase };
    const at = regionLayout(&rc, mode, d, sh.world, core_len, sh.streams, sh.ring_bytes, sh.anchor_rows);
    std.debug.assert(rc.at == p.region);
    l.pass_rings = try gpa.alloc(u64, core_len);
    errdefer gpa.free(l.pass_rings);
    const ring = std.mem.alignForward(usize, sh.streams * sh.ring_bytes, 256);
    for (l.pass_rings, 0..) |*r, j| r.* = at.rings + j * ring;
    try gpu.fill8Async(dev.d, dev.stream.handle, at.rings, 0, p.rings);
    l.anchor_h = at.anchor_h;
    l.anchor_pre = at.anchor_pre;
    l.pending_gm = at.pending_gm;
    l.pending_post = at.pending_post;
    l.pending_comb = at.pending_comb;
    l.t = at.t;
    l.sh_g = at.sh_g;
    l.sh_u = at.sh_u;
    l.sh_hh = at.sh_hh;
    l.sh_out = at.sh_out;
    l.e_mid = at.e_mid;
    l.e_stat = at.e_stat;
    l.sh_tmp_g = at.sh_tmp_g;
    l.sh_tmp_u = at.sh_tmp_u;
    l.sh_cnt_g = at.sh_cnt_g;
    l.sh_cnt_u = at.sh_cnt_u;
    l.sh_cnt_d = at.sh_cnt_d;
    l.e_x = at.entry_x;
    if (mode == .r5a) {
        const il = d.inter / sh.world;
        if (at.sh_cnt_g != 0) {
            try gpu.fill8Async(dev.d, dev.stream.handle, at.sh_cnt_g, 0, 2 * 8 * (il / 128) * 4);
            try gpu.fill8Async(dev.d, dev.stream.handle, at.sh_cnt_u, 0, 2 * 8 * (il / 128) * 4);
            try gpu.fill8Async(dev.d, dev.stream.handle, at.sh_cnt_d, 0, 2 * 8 * (d.dim / 128) * 4);
        }
        const h = host.?;
        var wc: Carve = .{ .base = wbase };
        const fused_bytes = if (sh.fused) (coda[1] - cr[0]) * p.bf16 else 0;
        var fc: Carve = .{ .base = wbase + p.weights - fused_bytes };
        var li = cr[0];
        while (li < coda[1]) : (li += 1) {
            const lay = if (dev.layers) |layers| &layers[li] else null;
            const fat: ?LayerAtBf16 = if (sh.fused) layerLayoutBf16(&fc, d, sh.world) else null;
            l.layers[li] = try uploadLayer(gpa, dev, h, layerLayout(&wc, d, sh.world), fat, &sc, li, sh, lay, d);
        }
        std.debug.assert(sc.at == p.shared);
        const e = entryLayout(&wc, d);
        if (router_layers > 0) {
            const lay_slice = dev.layers.?;
            const w_bytes = d.experts * d.dim * 2;
            const b_bytes = d.experts * 4;
            const base_w = try gpa.alloc(u8, w_bytes);
            defer gpa.free(base_w);
            const base_b = try gpa.alloc(u8, b_bytes);
            defer gpa.free(base_b);
            const out_w = try gpa.alloc(u8, w_bytes);
            defer gpa.free(out_w);
            const out_b = try gpa.alloc(u8, b_bytes);
            defer gpa.free(out_b);
            var ri = cr[0];
            while (ri < coda[1]) : (ri += 1) {
                const hr = h.routers[ri] orelse continue;
                const gw_dst = wc.take(w_bytes);
                const gb_dst = wc.take(b_bytes);
                try gpu.copyD2H(dev.d, base_w, lay_slice[ri].gate_w);
                try gpu.copyD2H(dev.d, base_b, lay_slice[ri].gate_b);
                loop_adapter.host.foldRouter(base_w, base_b, hr, out_w, out_b);
                try put(dev.d, gw_dst, out_w);
                try put(dev.d, gb_dst, out_b);
                if (l.layers[ri]) |*ll| {
                    ll.gate_w = gw_dst;
                    ll.gate_b = gb_dst;
                }
            }
            std.log.info("dsv41: loop pass-1 router pre-folded {d} layer(s) ({d} MiB)", .{ router_layers, (router_layers * p.router_layer) / (1 << 20) });
        }
        std.debug.assert(wc.at == p.weights - fused_bytes);
        if (sh.fused) std.debug.assert(fc.at == fused_bytes);
        for ([4]u64{ e.gs, e.gm, e.a, e.b }, h.entry) |dst, src| try put(dev.d, dst, src);
        l.entry = e;
    }
    try dev.stream.synchronize();
    return l;
}

/// The kernels and scratch of this resident loop, borrowed by prompt's LoRA helpers for one visit.
pub fn CtxOf(l: *const Loop) Ctx {
    return .{
        .k = l.k,
        .scale = l.scale,
        .t = l.t,
        .sh_g = l.sh_g,
        .sh_u = l.sh_u,
        .sh_hh = l.sh_hh,
        .sh_out = l.sh_out,
        .e_mid = l.e_mid,
        .e_stat = l.e_stat,
        .sh_tmp_g = l.sh_tmp_g,
        .sh_tmp_u = l.sh_tmp_u,
        .sh_cnt_g = l.sh_cnt_g,
        .sh_cnt_u = l.sh_cnt_u,
        .sh_cnt_d = l.sh_cnt_d,
        .fused = l.fused,
        .decode_bf16 = l.decode_bf16,
    };
}

pub const Visit = struct {
    layer: u32,
    pass: u1,
    lora: ?*const Layer,
    /// The loop turn happens before this visit: the core's first layer, either pass (pass 0 stashes, pass 1 enters).
    turn: bool,
};

/// The reference schedule: prelude, core pass 0, core pass 1 (own window rings and r5a LoRA), then coda.
pub const VisitIter = struct {
    mode: Mode,
    core: [2]u32,
    layers: *const [loop_adapter.host.max_layers]?Layer,
    cur: u32,
    end: u32,
    pass: u1 = 0,
    armed: bool,

    pub fn next(it: *VisitIter) ?Visit {
        if (it.pass == 0 and it.cur >= it.end) return null;
        const layer = it.cur;
        const pass = it.pass;
        const cs = it.core[0];
        const ce = it.core[1];
        const in_core = layer >= cs and layer < ce;
        const lora_here = it.mode == .r5a and ((pass == 1 and in_core) or (pass == 0 and layer >= ce));
        const v: Visit = .{
            .layer = layer,
            .pass = pass,
            .lora = if (lora_here) (if (it.layers[layer]) |*x| x else null) else null,
            .turn = it.mode != .stock and layer == cs,
        };
        if (pass == 0 and layer + 1 == ce and it.armed) {
            it.armed = false;
            it.pass = 1;
            it.cur = cs;
        } else if (pass == 1 and layer + 1 == ce) {
            it.pass = 0;
            it.cur = ce;
        } else it.cur += 1;
        return v;
    }
};

pub fn visitsOf(mode: Mode, cr: [2]u32, layers: *const [loop_adapter.host.max_layers]?Layer, li: usize, end: usize) VisitIter {
    std.debug.assert(!(li > cr[0] and li < cr[1]));
    return .{
        .mode = mode,
        .core = cr,
        .layers = layers,
        .cur = @intCast(li),
        .end = @intCast(end),
        .armed = mode != .stock and li <= cr[0] and end >= cr[1],
    };
}

/// A kept state's identity: base model, adapter content, depth, TP rank and world. Depth 1's adapter is zero.
pub const StateKey = struct {
    base: u64,
    adapter: u64,
    depth: u8,
    rank: u32,
    world: u32,

    pub fn matches(expected: StateKey, saved: StateKey) bool {
        return std.meta.eql(expected, saved);
    }
};

pub fn stateKey(base: u64, l: *const Loop, rank: u32, world: u32) !StateKey {
    if (world != 2 or rank >= world) return error.LoopNeedsTp2;
    return .{
        .base = base,
        .adapter = if (l.mode == .r5a) l.digest else 0,
        .depth = switch (l.mode) {
            .stock => 1,
            .zero, .r5a => 2,
        },
        .rank = rank,
        .world = world,
    };
}
