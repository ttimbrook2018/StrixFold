//! R5-A arena layout: layer, entry, fused BF16 and region byte plans.
const std = @import("std");
const loop_adapter = @import("loop_adapter.zig");
const loop_ops = @import("loop_ops.zig");

const Dims = loop_adapter.Dims;
const Mode = loop_adapter.Mode;

/// Row-streams per tile of the hipBLAS entry path's normalized/delta scratch (a multiple of hc = 4).
pub const entry_tile_rows = 2048;

pub const Entry = loop_ops.EntryW;

/// The two arena regions' layout (bytes; every piece 256-aligned).
pub const Plan = struct {
    layer: usize = 0,
    entry: usize = 0,
    bf16: usize = 0, // a layer's fused BF16 operands (Plan.weights includes lora_layers * bf16 when fused)
    router_layer: usize = 0, // one layer's pre-folded pass-1 router (f16 weight + f32 bias, 256-aligned)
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

pub const Carve = struct {
    base: u64 = 0,
    at: usize = 0,

    pub fn take(c: *Carve, bytes: usize) u64 {
        const p = c.base + c.at;
        c.at = std.mem.alignForward(usize, c.at + bytes, 256);
        return p;
    }
};

pub const LayerAt = struct {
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

pub fn layerLayout(c: *Carve, d: Dims, world: usize) LayerAt {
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

pub fn entryLayout(c: *Carve, d: Dims) Entry {
    return .{
        .gs = c.take(d.hc * d.dim * 4),
        .gm = c.take(d.hc * d.dim * 4),
        .a = c.take(2 * d.dim * d.entry_rank * 4),
        .b = c.take(d.entry_rank * d.dim * 4),
    };
}

pub const RegionAt = struct {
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

pub fn regionLayout(c: *Carve, mode: Mode, d: Dims, world: usize, core_len: usize, streams: usize, ring_bytes: usize, rows_: usize) RegionAt {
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
    return planWithRouter(mode, d, world, core, coda, streams, ring_bytes, anchor_rows, shared_bytes, fused, 0);
}

pub fn planWithRouter(mode: Mode, d: Dims, world: usize, core: [2]u32, coda: [2]u32, streams: usize, ring_bytes: usize, anchor_rows: usize, shared_bytes: usize, fused: bool, router_layers: usize) Plan {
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
    p.router_layer = std.mem.alignForward(usize, d.experts * d.dim * 2, 256) + std.mem.alignForward(usize, d.experts * 4, 256);
    const core_len = core[1] - core[0];
    const lora_layers = core_len + (coda[1] - coda[0]);
    if (mode == .r5a) {
        // fused uploads both fp32 decode operands and transposed bf16 prompt GEMM operands.
        p.weights = lora_layers * p.layer + p.entry + router_layers * p.router_layer + (if (fused) lora_layers * p.bf16 else 0);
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

pub const LayerAtBf16 = struct {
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
pub fn layerLayoutBf16(c: *Carve, d: Dims, world: usize) LayerAtBf16 {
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
