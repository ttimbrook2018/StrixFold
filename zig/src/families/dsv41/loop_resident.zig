//! R5-A resident device state (PR 4): this rank's adapter slices, the core's pass-1 SWA rings, the loop-turn
//! workspace, and the admission arithmetic that places them in the model's arena. Depth-2 execution is PR 5/6;
//! Model.open admits the state and depth-1 remains byte-identical.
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
/// Row-streams per tile of the hipBLAS entry path's normalized/delta scratch (a multiple of hc = 4).
pub const entry_tile_rows = 2048;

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
        .layers = c.layers,
        .lora_rank = 16,
        .entry_rank = 128,
        .lora_scale = 2.0,
    };
}

/// The core must start at an indexer source and leave every stateful source, the replay cut, Engram, and all DSpark
/// taps outside the recurrent half. Otherwise pass 1 could not reproduce the stock schedule's state.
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

pub const Entry = loop_ops.EntryW;

/// The two arena regions' layout (bytes; every piece 256-aligned). `region` is the pass rings, loop-turn anchor, and
/// (r5a) scratch. `slot_rings` is one stream's share of the pass rings, for snapshot accounting.
pub const Plan = struct {
    layer: usize = 0,
    entry: usize = 0,
    bf16: usize = 0, // a layer's fused BF16 operands (Plan.weights includes lora_layers * bf16 when fused)
    weights: usize = 0,
    shared: usize = 0,
    rings: usize = 0,
    slot_rings: usize = 0,
    anchor_h: usize = 0,
    anchor_pre: usize = 0,
    pending: usize = 0,
    scratch: usize = 0,
    region: usize = 0,

    pub fn total(p: Plan) usize {
        return p.weights + p.shared + p.region;
    }

    pub fn required(p: Plan, base_and_workspace: usize, slots: usize) !usize {
        if (slots == 0) return error.BadLoopSlots;
        const persistent = try std.math.add(usize, base_and_workspace, p.weights);
        const resident = try std.math.add(usize, persistent, p.shared);
        return std.math.add(usize, resident, p.region);
    }
};

const Carve = struct {
    base: u64 = 0,
    at: usize = 0,

    fn take(c: *Carve, bytes: usize) u64 {
        const p = c.base + c.at;
        c.at = std.mem.alignForward(usize, c.at + bytes, 256);
        return p;
    }
};

const LayerAt = struct {
    in_a: u64,
    wq_a_b: u64,
    wkv_b: u64,
    wq_b_a: u64,
    wq_b_b: u64,
    wo_a_a: u64,
    wo_a_b: u64,
    wo_b_a: u64,
    wo_b_b: u64,
    sh_a: u64,
    w1_b: u64,
    w3_b: u64,
    w2_a: u64,
    w2_b: u64,
};

fn layerLayout(c: *Carve, d: Dims, world: usize) LayerAt {
    const r = d.lora_rank;
    const gl = d.o_groups / world;
    const il = d.inter / world;
    return .{
        .in_a = c.take(d.dim * 2 * r * 4),
        .wq_a_b = c.take(r * d.q_rank * 4),
        .wkv_b = c.take(r * d.head_dim * 4),
        .wq_b_a = c.take(d.q_rank * r * 4),
        .wq_b_b = c.take(r * d.heads / world * d.head_dim * 4),
        .wo_a_a = c.take(gl * d.groupIn() * r * 4),
        .wo_a_b = c.take(gl * r * d.o_rank * 4),
        .wo_b_a = c.take(gl * d.o_rank * r * 4),
        .wo_b_b = c.take(r * d.dim * 4),
        .sh_a = c.take(d.dim * 2 * r * 4),
        .w1_b = c.take(r * il * 4),
        .w3_b = c.take(r * il * 4),
        .w2_a = c.take(il * r * 4),
        .w2_b = c.take(r * d.dim * 4),
    };
}

fn entryLayout(c: *Carve, d: Dims) Entry {
    return .{
        .gs = c.take(d.hc * d.dim * 4),
        .gm = c.take(d.hc * d.dim * 4),
        .a = c.take(2 * d.dim * d.entry_rank * 4),
        .b = c.take(d.entry_rank * d.dim * 4),
    };
}

const RegionAt = struct {
    rings: u64,
    anchor_h: u64,
    anchor_pre: u64,
    pending_gm: u64 = 0,
    pending_post: u64 = 0,
    pending_comb: u64 = 0,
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
    entry_x: u64 = 0,
    scratch_from: usize = 0,
};

fn regionLayout(c: *Carve, mode: Mode, d: Dims, world: usize, core_len: usize, streams: usize, ring_bytes: usize, rows_: usize) RegionAt {
    const ring = std.mem.alignForward(usize, streams * ring_bytes, 256);
    var out: RegionAt = .{
        .rings = c.take(core_len * ring),
        .anchor_h = c.take(rows_ * d.hc * d.dim * 2),
        .anchor_pre = c.take(rows_ * d.hc * 4),
    };
    if (mode == .zero) {
        out.pending_gm = c.take(rows_ * world * d.dim * 4);
        out.pending_post = c.take(rows_ * d.hc * 4);
        out.pending_comb = c.take(rows_ * d.hc * d.hc * 4);
    }
    out.scratch_from = c.at;
    if (mode != .r5a) return out;
    const il = d.inter / world;
    out.t = c.take(@max(d.o_groups / world, 2) * rows_ * d.lora_rank * 4);
    out.sh_g = c.take(rows_ * il * 2);
    out.sh_u = c.take(rows_ * il * 2);
    out.sh_hh = c.take(rows_ * il * 2);
    out.sh_out = c.take(rows_ * d.dim * 4);
    out.e_mid = c.take(rows_ * d.hc * d.entry_rank * 4);
    out.e_stat = c.take(rows_ * d.hc * 4 * 4);
    out.sh_tmp_g = c.take(rows_ * il * 4);
    out.sh_tmp_u = c.take(rows_ * il * 4);
    // the shared expert's split-K counters: two grouped slots (as prompt.Chunk.init's counter table), int32 [8 N/128]
    out.sh_cnt_g = c.take(2 * 8 * (il / 128) * 4);
    out.sh_cnt_u = c.take(2 * 8 * (il / 128) * 4);
    out.sh_cnt_d = c.take(2 * 8 * (d.dim / 128) * 4);
    // the hipBLAS entry path's tile scratch [entry_tile_rows, 2D] fp32 (reused for the delta [tile, D])
    out.entry_x = c.take(entry_tile_rows * 2 * d.dim * 4);
    return out;
}

pub fn plan(mode: Mode, d: Dims, world: usize, core: [2]u32, coda: [2]u32, streams: usize, ring_bytes: usize, anchor_rows: usize, shared_bytes: usize, fused: bool) Plan {
    var p: Plan = .{};
    if (mode == .stock) return p;
    var lc: Carve = .{};
    _ = layerLayout(&lc, d, world);
    p.layer = lc.at;
    var ec: Carve = .{};
    _ = entryLayout(&ec, d);
    p.entry = ec.at;
    var bc: Carve = .{};
    _ = layerLayoutBf16(&bc, d, world);
    p.bf16 = bc.at;
    const core_len = core[1] - core[0];
    const lora_layers = core_len + (coda[1] - coda[0]);
    if (mode == .r5a) {
        // fused: both operand sets are uploaded. Prompt chunks use the transposed bf16 hipBLAS GEMMs; decode keeps
        // the fp32 operands/kernels because the adapter files are F32 (bf16-rounded decode lost Agentic19 quality).
        p.weights = lora_layers * p.layer + p.entry + (if (fused) lora_layers * p.bf16 else 0);
        p.shared = shared_bytes;
    }
    var rc: Carve = .{};
    const at = regionLayout(&rc, mode, d, world, core_len, streams, ring_bytes, anchor_rows);
    p.rings = @intCast(at.anchor_h - at.rings);
    p.slot_rings = core_len * ring_bytes;
    p.anchor_h = @intCast(at.anchor_pre - at.anchor_h);
    const pending_from = if (mode == .zero) @as(usize, @intCast(at.pending_gm)) else at.scratch_from;
    p.anchor_pre = pending_from - @as(usize, @intCast(at.anchor_pre));
    if (mode == .zero) {
        p.pending = @as(usize, @intCast(at.pending_post)) - @as(usize, @intCast(at.pending_gm));
        p.pending += @as(usize, @intCast(at.pending_comb)) - @as(usize, @intCast(at.pending_post));
        p.pending += at.scratch_from - @as(usize, @intCast(at.pending_comb));
    }
    p.region = rc.at;
    p.scratch = rc.at - at.scratch_from;
    return p;
}

pub const Shape = struct {
    rank: usize,
    world: usize,
    streams: usize,
    ring_bytes: usize,
    anchor_rows: usize,
    cd_omega: f32 = 0,
    cd_ref: loop_adapter.CdRef = .prev,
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
    cd_ref: loop_adapter.CdRef = .prev,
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

    /// LoopCD-Hidden is a depth-2 coda input transform for the trained R5-A schedule. `first` and `prev`
    /// coincide at depth 2. The `.zero` schedule is the stock-identity gate: its pass-0 and pass-1 SWA state
    /// need not match at a replay cut, so applying LoopCD there would not be an identity.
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
/// A [k, r] f32 row-major -> coalesced f32 A^T [r, k] (out[j * k + i] = a[i * r + j], loop.lora_a a_kind = f32_t).
fn transposeF32(a: []const f32, k: usize, r: usize, out: []f32) void {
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

fn packPair(a1: []const f32, a2: []const f32, out: []f32, k: usize, r: usize) void {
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

/// weights.Experts' shared trellises are raw [K/16, N/16, w16] tile order; exl3_linear needs strips. Repack each into
/// the loop's dedicated shared block (the reference's sharedViews).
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

const LayerAtBf16 = struct {
    in_a: u64,
    wq_a_b: u64,
    wkv_b: u64,
    wq_b_a: u64,
    wq_b_b: u64,
    wo_a_a: u64,
    wo_a_b: u64,
    wo_b_a: u64,
    wo_b_b: u64,
    sh_a: u64,
    w1_b: u64,
    w3_b: u64,
    w2_a: u64,
    w2_b: u64,
};

/// One layer's fused BF16 operands: transposed A^T (n x k) and pre-scaled B^T (n x r) bf16 (2 bytes an element).
fn layerLayoutBf16(c: *Carve, d: Dims, world: usize) LayerAtBf16 {
    const r = d.lora_rank;
    const gl = d.o_groups / world;
    const il = d.inter / world;
    return .{
        .in_a = c.take(d.dim * 2 * r * 2),
        .wq_a_b = c.take(d.q_rank * r * 2),
        .wkv_b = c.take(d.head_dim * r * 2),
        .wq_b_a = c.take(r * d.q_rank * 2),
        .wq_b_b = c.take(d.heads / world * d.head_dim * r * 2),
        .wo_a_a = c.take(gl * r * d.groupIn() * 2),
        .wo_a_b = c.take(gl * d.o_rank * r * 2),
        .wo_b_a = c.take(r * gl * d.o_rank * 2),
        .wo_b_b = c.take(d.dim * r * 2),
        .sh_a = c.take(d.dim * 2 * r * 2),
        .w1_b = c.take(il * r * 2),
        .w3_b = c.take(il * r * 2),
        .w2_a = c.take(r * il * 2),
        .w2_b = c.take(d.dim * r * 2),
    };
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
        // the fp32 operands (decode and LORA_FP32=1): A stored transposed as [C, K] (f32_t) for coalesced 256-thread
        // loads in loop.lora_a with exact bit-for-bit fp32 arithmetic; B stays [R, N] (coalesced across N).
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
        // the fused BF16 operands (prompt hipBLAS GEMMs and decode's bf16_t loop kernels): the GEMM's w is the
        // transposed operand -- A^T [n_cols, k] bf16 (unscaled) and the pre-scaled B^T [n, rank] bf16 (scale folded
        // in fp32 before RNE; 2.0 is exact).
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

/// Load this rank's adapter slices, zero the pass rings, and carve the loop-turn workspace. `host` is required for
/// `.r5a` and ignored for `.zero`. The caller owns `dev.arena`; `pass_rings` is gpa-owned.
pub fn upload(gpa: std.mem.Allocator, mode: Mode, host: ?*const HostAdapter, d: Dims, dev: Device, sh: Shape) !Loop {
    if (mode == .stock) return error.LoopStock;
    if (mode == .r5a and host == null) return error.LoopNeedsAdapter;
    if (sh.world != 2 or sh.rank >= sh.world) return error.LoopNeedsTp2;
    const cr: [2]u32 = if (host) |h| h.meta.core else default_core;
    const coda: [2]u32 = if (host) |h| h.meta.codaRange() else .{ default_core[1], @intCast(d.layers) };
    if (!(cr[0] < cr[1] and cr[1] <= d.layers and coda[0] == cr[1] and coda[1] <= d.layers)) return error.LoopCoreShape;
    const core_len: usize = cr[1] - cr[0];
    const sh_bytes = if (mode == .r5a) (if (dev.layers) |layers| try sharedBytes(layers, cr, coda) else 0) else 0;
    const p = plan(mode, d, sh.world, cr, coda, sh.streams, sh.ring_bytes, sh.anchor_rows, sh_bytes, sh.fused);
    var l: Loop = .{
        .mode = mode,
        .core = cr,
        .coda = coda,
        .scale = if (host) |h| h.meta.scale else 0,
        .digest = if (host) |h| h.digest else 0,
        .cd_omega = sh.cd_omega,
        .cd_ref = sh.cd_ref,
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

/// The reference schedule: the prelude, the core on pass 0, the core on pass 1 (its own window rings and, for r5a,
/// its LoRA), then the coda (r5a's coda LoRA). A stretch must not start strictly inside the core.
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

test "dims come from the served config and the R5-A core is the one the cache layout supports" {
    const config = @import("config.zig");
    var why: config.Why = .{};
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const c = try config.parse(arena.allocator(), config.test_config, &why);
    const d = dimsOf(&c);
    try std.testing.expectEqual(@as(usize, 5120), d.dim);
    try std.testing.expectEqual(@as(usize, 8), d.o_groups);
    try std.testing.expectEqual(@as(usize, 2304), d.inter);
    try validateCoreShape(&c, default_core);
    try std.testing.expectError(error.LoopCoreShape, validateCoreShape(&c, .{ 20, 36 }));
    try std.testing.expectError(error.LoopCoreShape, validateCoreShape(&c, .{ 25, 36 }));
    try std.testing.expectError(error.LoopCoreShape, validateCoreShape(&c, .{ 24, 38 }));
}

test "memory arithmetic matches the reference layout" {
    const d: Dims = .{};
    const ring: usize = (128 + 16) * 512 * 2;
    try std.testing.expectEqual(@as(usize, 147456), ring);
    const p4 = plan(.r5a, d, 2, default_core, .{ 36, 40 }, 4, ring, 2048, 0, false);
    try std.testing.expectEqual(@as(usize, 1_251_328 * 4), p4.layer);
    try std.testing.expectEqual(@as(usize, 8_028_160), p4.entry);
    try std.testing.expectEqual(@as(usize, 88_113_152), p4.weights);
    try std.testing.expectEqual(@as(usize, 7_077_888), p4.rings);
    try std.testing.expectEqual(@as(usize, 12 * ring), p4.slot_rings);
    try std.testing.expectEqual(@as(usize, 83_886_080), p4.anchor_h);
    try std.testing.expectEqual(@as(usize, 32_768), p4.anchor_pre);
    try std.testing.expectEqual(@as(usize, 524_288 + 14_155_776 + 41_943_040 + 4_325_376 + 18_874_368 + 4_096 + 83_886_080), p4.scratch);
    try std.testing.expectEqual(@as(usize, 0), p4.pending);
    try std.testing.expectEqual(@as(usize, 342_822_912), p4.total());
    const p1 = plan(.r5a, d, 2, default_core, .{ 36, 40 }, 1, ring, 2048, 0, false);
    try std.testing.expectEqual(@as(usize, 1_769_472), p1.rings);
    try std.testing.expectEqual(@as(usize, 337_514_496), p1.total());
    const z = plan(.zero, d, 2, default_core, .{ 36, 40 }, 4, ring, 2048, 0, false);
    try std.testing.expectEqual(@as(usize, 0), z.weights);
    try std.testing.expectEqual(@as(usize, 84_049_920), z.pending);
    try std.testing.expectEqual(@as(usize, 175_046_656), z.total());
    try std.testing.expectEqual(@as(usize, 0), plan(.stock, d, 2, default_core, .{ 36, 40 }, 4, ring, 2048, 0, false).total());
    // fused: fp32 layer operands + entry + 16 layers of transposed bf16 operands (decode keeps fp32 for quality)
    const pf = plan(.r5a, d, 2, default_core, .{ 36, 40 }, 4, ring, 2048, 0, true);
    try std.testing.expectEqual(@as(usize, 2_502_656), pf.bf16);
    try std.testing.expectEqual(@as(usize, 88_113_152 + 16 * 2_502_656), pf.weights);
    try std.testing.expectEqual(@as(usize, 382_865_408), pf.total());
}

test "admission adds weights and the whole region once, and rejects zero slots" {
    const d: Dims = .{};
    const p = plan(.r5a, d, 2, default_core, .{ 36, 40 }, 4, (128 + 16) * 512 * 2, 2048, 0, false);
    try std.testing.expectEqual(p.total() + 1000, try p.required(1000, 4));
    try std.testing.expectError(error.BadLoopSlots, p.required(1000, 0));
}

test "state keys bind base, adapter, depth, rank and world" {
    const d: Dims = .{};
    const p = plan(.zero, d, 2, default_core, .{ 36, 40 }, 1, 147456, 2048, 0, false);
    var l: Loop = .{ .mode = .zero, .core = default_core, .coda = .{ 36, 40 }, .scale = 0, .digest = 0, .plan = p, .k = undefined };
    const k0 = try stateKey(0x1234, &l, 0, 2);
    try std.testing.expect(StateKey.matches(k0, try stateKey(0x1234, &l, 0, 2)));
    try std.testing.expect(!StateKey.matches(k0, try stateKey(0x1235, &l, 0, 2)));
    try std.testing.expect(!StateKey.matches(k0, try stateKey(0x1234, &l, 1, 2)));
    l.mode = .r5a;
    l.digest = 0x800350a07d95a7b1;
    const k1 = try stateKey(0x1234, &l, 0, 2);
    try std.testing.expectEqual(@as(u8, 2), k1.depth);
    try std.testing.expectEqual(@as(u64, 0x800350a07d95a7b1), k1.adapter);
    try std.testing.expectError(error.LoopNeedsTp2, stateKey(0x1234, &l, 2, 2));
}

test "the loop visit schedule: prelude, core pass 0, core pass 1, coda" {
    var ls: [loop_adapter.host.max_layers]?Layer = @splat(null);
    for (24..40) |i| ls[i] = std.mem.zeroes(Layer);
    var it = visitsOf(.r5a, .{ 24, 36 }, &ls, 0, 40);
    var n: usize = 0;
    var lora: usize = 0;
    var turns: usize = 0;
    while (it.next()) |v| : (n += 1) {
        const want_layer: usize = if (n < 36) n else if (n < 48) n - 36 + 24 else n - 48 + 36;
        try std.testing.expectEqual(want_layer, @as(usize, v.layer));
        try std.testing.expectEqual(@as(u1, if (n >= 36 and n < 48) 1 else 0), v.pass);
        const want_lora = (v.pass == 1 and v.layer >= 24 and v.layer < 36) or (v.pass == 0 and v.layer >= 36);
        try std.testing.expectEqual(want_lora, v.lora != null);
        if (v.lora != null) lora += 1;
        if (v.turn) turns += 1;
    }
    try std.testing.expectEqual(@as(usize, 52), n);
    try std.testing.expectEqual(@as(usize, 16), lora);
    try std.testing.expectEqual(@as(usize, 2), turns);
    it = visitsOf(.zero, .{ 24, 36 }, &ls, 0, 40);
    n = 0;
    while (it.next()) |v| : (n += 1) try std.testing.expect(v.lora == null);
    try std.testing.expectEqual(@as(usize, 52), n);
}
