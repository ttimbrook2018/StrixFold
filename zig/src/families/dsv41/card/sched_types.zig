//! What a card round's launches work on: the weights' and the state's addresses, a group's buffers and its glue values.
const std = @import("std");
const cuda = @import("cuda");
const slab = @import("slab.zig");
const glue = @import("glue.zig");
const Lin = glue.Lin;
const Desc = slab.Desc;

pub const layers = slab.layers;
pub const rows_max = slab.max_group_rows;
const D = slab.hidden;
const heads = 64;
const vocab = slab.vocab;
/// The layers with Engram's rows (config engram_layer_ids), in the slab's order.
pub const engram_at = slab.engram_at;
/// Bytes of a group's dense scratch Z, its counters and its glue.
pub const z_bytes = 16 << 20;
pub const cn_bytes = 65536;

pub const Layer = struct {
    wqa: Lin = .{},
    wkv: Lin = .{},
    cwkv: Lin = .{},
    cgate: Lin = .{},
    wqb: Lin = .{},
    iwqb: Lin = .{},
    iwk: Lin = .{},
    woa: [8]Lin = @splat(.{}),
    wob: Lin = .{},
    w1: Lin = .{},
    w3: Lin = .{},
    w2: Lin = .{},
    eng: Lin = .{},
    an: u64 = 0,
    fn_a: u64 = 0,
    sc_a: u64 = 0,
    ba_a: u64 = 0,
    fnw: u64 = 0,
    fn_f: u64 = 0,
    sc_f: u64 = 0,
    ba_f: u64 = 0,
    qn: u64 = 0,
    kvn: u64 = 0,
    cn: u64 = 0,
    ikn: u64 = 0,
    sink: u64 = 0,
    woa_suh: u64 = 0,
    gate: u64 = 0,
    bias: u64 = 0,
    wproj: u64 = 0,
    qk: u64 = 0,
};
pub const Weights = struct { layers: [layers]Layer = @splat(.{}), head: Lin = .{}, norm: u64 = 0 };

/// The pool layer (index into slab.pool_layers) whose rows layer l attends to; null: the window alone.
pub fn poolOf(l: usize) ?usize {
    var p: ?usize = null;
    for (slab.pool_layers, 0..) |s, i| if (l >= s) {
        p = i;
    };
    return p;
}

/// The streams' state on the card: slot 0's and position 0's addresses, and the RoPE tables (plain, compressed).
pub const State = struct {
    ring: [layers]u64,
    /// The loop schedule's pass-1 rings (core layers 24..35), per slot.
    pass_ring: [slab.pass_layers]u64 = @splat(0),
    /// The loop turn's anchor: the group's residual and pre-mix snapshot at the core's entry, per group.
    anchor: [slab.max_groups]u64 = @splat(0),
    anchor_pre: [slab.max_groups]u64 = @splat(0),
    /// [pool layer][codes, scales, index keys, index scales]
    planes: [4][4]u64,
    /// raw kv, raw score of layers 2, 8, 14
    raws: [6]u64,
    cos: [2]u64,
    sin: [2]u64,
};

/// Every kernel of a round, with the module that has it (the tag names are the symbols without tf_ds_card_).
pub const Kernel = enum {
    hc_site,
    hc_row,
    hc_coef,
    hc_post,
    engram_gate,
    embed_init,
    glinear_k8,
    glinear_k10,
    glinear_k12,
    glinear_k16,
    glinear_pair_k8,
    glinear_pair_k10,
    glinear_pair_k12,
    rot_many,
    q_kv_norm,
    kv_store,
    attn_score,
    attn_value,
    rope_qd,
    rope_heads,
    index_score_t2,
    index_cand,
    index_select,
    index_wts,
    iota_vis,
    gate_logits,
    route_parts,
    swiglu_rot,
    swiglu,
    head_argmax,
    head_topk,
    head_finite,
    poll,
    publish,
    spans,
    loop_lora_a,
    loop_lora_b,
    loop_entry_mid,
    loop_entry_out,
    loop_cd,
    loop_reduce_add,

    pub const Mod = enum { mix, dense, attn, index, route, link, loop };

    pub fn module(k: Kernel) Mod {
        return switch (k) {
            .hc_site, .hc_row, .hc_coef, .hc_post, .engram_gate, .embed_init => .mix,
            .glinear_k8, .glinear_k10, .glinear_k12, .glinear_k16, .glinear_pair_k8, .glinear_pair_k10, .glinear_pair_k12, .rot_many => .dense,
            .q_kv_norm, .kv_store, .attn_score, .attn_value, .rope_qd, .rope_heads => .attn,
            .index_score_t2, .index_cand, .index_select, .index_wts, .iota_vis => .index,
            .gate_logits, .route_parts, .swiglu_rot, .swiglu, .head_argmax, .head_topk, .head_finite => .route,
            .poll, .publish, .spans => .link,
            .loop_lora_a, .loop_lora_b, .loop_entry_mid, .loop_entry_out, .loop_cd, .loop_reduce_add => .loop,
        };
    }

    /// Its shared memory depends on the rows (dense.h).
    pub fn dynamicShared(k: Kernel) bool {
        return switch (k) {
            .glinear_k8, .glinear_k10, .glinear_k12, .glinear_k16, .glinear_pair_k8, .glinear_pair_k10, .glinear_pair_k12 => true,
            else => false,
        };
    }
};
pub const Kernels = std.EnumArray(Kernel, cuda.Function);

/// The R5-A adapter's device tensors (the entry and the per-layer LoRA, the fp32 decode path)
/// and the loop scratch: the entry's out [rows_max, D] bf16, mid [rows_max*4, 128] fp32,
/// stat [rows_max*4, 4] fp32, and the LoRA's t [rows_max, 32] fp32.
pub const Adapt = struct {
    entry: struct { gs: u64, gm: u64, a: u64, b: u64 },
    layers: [slab.layers]?Lora = @splat(null),
    out: [slab.max_groups]u64,
    mid: [slab.max_groups]u64,
    stat: [slab.max_groups]u64,
    t: [slab.max_groups]u64,
};

/// One core/coda layer's LoRA device tensors (the fp32 decode path; the fused bf16 path is M5+).
pub const Lora = struct {
    in_a: u64,   // the packed [wq_a.A | wkv.A] transposed: [2*rank, dim] f32
    sh_a: u64,   // the packed [w1.A | w3.A] transposed: [2*rank, dim] f32
    wq_a_b: u64, // [rank, q_lora] f32
    wkv_b: u64,  // [rank, head_dim] f32
    wq_b_a: u64, // [rank, wq_b.k] f32 (transposed)
    wq_b_b: u64, // [rank, wq_b.n] f32
    wo_a_a: u64, // [groups*rank, group_in] f32
    wo_a_b: u64, // [groups*rank, o_rank] f32
    wo_b_a: u64, // [rank, wo_b.k] f32 (transposed)
    wo_b_b: u64, // [rank, D] f32
    w1_b: u64,   // [rank, inter] f32
    w3_b: u64,   // [rank, inter] f32
    w2_a: u64,   // [rank, inter/world] f32 (transposed)
    w2_b: u64,   // [rank, D] f32
    gate: u64 = 0, // optional pre-folded pass-1 router weight: f16 [experts, D]
    bias: u64 = 0, // optional pre-folded pass-1 router bias: f32 [experts]
};

/// A group's per-round values, int64 [rows_max] each, filled by the host (round.zig setGlue's formulas).
pub const Glue = extern struct {
    pos: [rows_max]i64,
    wslot: [rows_max]i64, // the row's place in the rings
    rbase: [rows_max]i64, // its slot's first ring row
    cbase: [2][rows_max]i64, // its extent's first pool row, of ratio 1 and 2
    vis: [2][rows_max]i64,
    gpos2: [rows_max]i64,
    target: [2][rows_max]i64,
    rslot: [rows_max]i64,
    gi: [2 * rows_max]i64,
    row: [rows_max]i64, // the row in the round

    pub fn fill(o: *Glue, d: *const Desc, g: usize) void {
        const r = d.group(g);
        for (0..r.n) |i| {
            const j = r.start + i;
            const p = d.pos[j];
            const slot = d.slot[j];
            const groups = @divFloor(p, 2);
            const cb2 = @divFloor(d.base[j], 2);
            o.pos[i] = p;
            o.rbase[i] = slot * slab.ring_rows;
            o.wslot[i] = slot * slab.ring_rows + @mod(p, slab.ring_rows);
            o.cbase[0][i] = d.base[j];
            o.cbase[1][i] = cb2;
            o.vis[0][i] = p + 1;
            o.vis[1][i] = @divFloor(p + 1, 2);
            o.gpos2[i] = groups * 2;
            o.target[0][i] = d.base[j] + p;
            // a pair still open goes to the extent's last row, which nothing reads
            o.target[1][i] = if (@mod(p, 2) == 1) cb2 + groups else @divFloor(d.end[j], 2) - 1;
            o.rslot[i] = slot * slab.raw_rows + @mod(p, slab.raw_rows);
            o.gi[2 * i] = slot * slab.raw_rows + @mod(groups * 2, slab.raw_rows);
            o.gi[2 * i + 1] = slot * slab.raw_rows + @mod(groups * 2 + 1, slab.raw_rows);
            o.row[i] = @intCast(j);
        }
    }
};

/// A group's buffers on the card, all for rows_max rows.
pub const Group = struct {
    h: [2]u64, // the streams, in turn
    pre: [2]u64,
    post: u64,
    comb: u64,
    part: u64,
    cnt: u64,
    G: u64, // the routed sum, then the shared expert's output
    xA: u64,
    xa: u64,
    xs: u64,
    qa: u64,
    ykv: u64,
    ckv: u64,
    cgate: u64,
    qr: u64,
    xq: u64,
    xiq: u64,
    q: u64,
    iq: u64,
    iq4: u64,
    iw: u64,
    lat: u64,
    xik: u64,
    ikp: u64,
    ik: u64,
    score: u64,
    tmax: u64,
    bmax: u64,
    top: u64,
    cblk: u64,
    o: u64,
    sc: u64,
    xo: u64,
    u: u64,
    xb: u64,
    at: u64,
    xF: u64,
    lg: u64,
    pick: u64,
    wts: u64,
    g: u64,
    uu: u64,
    xd: u64,
    Z: u64,
    cn: u64,
    ctl: u64,
    xN: u64,
    xh: u64,
    logits: u64,
    tok: u64,
    cand: u64,
    amax: u64, // the head kernels' scratch, each its own: zero at rest
    topk: u64,
    eg: u64,
    xeg: u64,
    yeg: u64,
    taps: u64,
    glue: u64,

    /// Bytes of each buffer, for keys = the most positions an index layer scores.
    pub fn sizes(keys: usize, engram: bool) std.enums.EnumFieldStruct(std.meta.FieldEnum(Group), usize, null) {
        const r = rows_max;
        const nt = (keys + 63) / 64;
        const e: usize = @intFromBool(engram);
        return .{
            .h = r * 4 * D * 2,
            .pre = r * 16,
            .post = r * 16,
            .comb = r * 64,
            .part = glue.hcPartBytes(r),
            .cnt = glue.hc_cnt_bytes,
            .G = 2 * r * D * 4,
            .xA = r * D * 2,
            .xa = 4 * r * D * 2,
            .xs = 2 * r * D * 2,
            .qa = r * 2560,
            .ykv = r * 1024,
            .ckv = r * 2048,
            .cgate = r * 2048,
            .qr = r * 2560,
            .xq = r * 2560,
            .xiq = r * 2560,
            .q = r * 65536,
            .iq = r * 8192,
            .iq4 = r * 8192,
            .iw = r * 64,
            .lat = r * 1024,
            .xik = r * 1024,
            .ikp = r * 256,
            .ik = r * 256,
            .score = r * @max(nt * 64, glue.index_pool * 8) * 4,
            .tmax = r * (nt + 3) * 4,
            .bmax = r * nt * 8 * 4,
            .top = r * glue.index_k * 8,
            .cblk = r * glue.index_pool * 4,
            .o = r * 65536,
            .sc = glue.attnScratch(r, heads),
            .xo = r * 65536,
            .u = r * 16384,
            .xb = r * 16384,
            .at = r * D * 4,
            .xF = r * D * 2,
            .lg = r * 1536,
            .pick = r * slab.pick_row,
            .wts = r * slab.pick_row,
            .g = r * 9216,
            .uu = r * 9216,
            .xd = r * 4608,
            .Z = z_bytes,
            .cn = cn_bytes,
            .ctl = 4 * glue.pair_ctl,
            .xN = r * D * 2,
            .xh = r * D * 2,
            .logits = r * slab.logits_row,
            .tok = r * 4,
            .cand = r * slab.cand_stride,
            .amax = glue.argmaxScratch(r),
            .topk = glue.topkScratch(r, vocab),
            .eg = e * r * slab.engram_row,
            .xeg = e * r * slab.engram_row,
            .yeg = e * r * 5 * D * 2,
            .taps = r * slab.taps_row,
            .glue = @sizeOf(Glue),
        };
    }

    pub fn gl(a: *const Group, comptime field: []const u8) u64 {
        return a.glue + @offsetOf(Glue, field);
    }
    pub fn gl2(a: *const Group, comptime field: []const u8, ratio: usize) u64 {
        return a.glue + @offsetOf(Glue, field) + (ratio - 1) * rows_max * 8;
    }
    pub fn other(a: *const Group, h: u64) u64 {
        return if (h == a.h[0]) a.h[1] else a.h[0];
    }
};

/// What a group's kernels leave for the host: the index's err word, head_finite's.
pub const Own = extern struct { err: u32, odd: u32, pad: [2]u32 };
/// The words on the card: the link state, which both streams write, then each group's own.
pub const Status = extern struct { link: [glue.link_state_bytes / 4]u32, own: [slab.max_groups]Own };
