//! glue.zig against the kernels' C headers: the compiler's struct layouts, and every limit on random arguments.
const std = @import("std");
const dsv41 = @import("dsv41");
const slab = dsv41.card.slab;
const cardz = dsv41.card_cuda;
const glue = cardz.glue;
const sched = cardz.sched;
const fg = dsv41.card_fill_cuda.fg;
const C = @import("glue_h");
const t = std.testing;

test {
    _ = @import("fill_card_test.zig");
}

const structs = .{
    .{ fg.MixArgs, "tf_ds_card_fill_mix_args" },              .{ fg.FinishArgs, "tf_ds_card_fill_finish_args" },
    .{ fg.EngramRotArgs, "tf_ds_card_fill_engram_rot_args" }, .{ fg.CompressArgs, "tf_ds_card_fill_compress_args" },
    .{ fg.AttnArgs, "tf_ds_card_fill_attn_args" },            .{ fg.RingArgs, "tf_ds_card_fill_ring_args" },
    .{ fg.WaitArgs, "tf_ds_card_fill_wait_args" },            .{ fg.State, "tf_ds_card_fill_state" },
    .{ glue.GLayer, "tf_ds_exl3_glayer" },                    .{ glue.GArgs, "tf_ds_exl3_gargs" },
    .{ glue.PairArgs, "tf_ds_card_pair_args" },               .{ glue.RLayer, "tf_ds_exl3_rlayer" },
    .{ glue.RArgs, "tf_ds_exl3_rargs" },                      .{ glue.HcArgs, "tf_ds_card_hc_args" },
    .{ glue.EmbedArgs, "tf_ds_card_embed_args" },             .{ glue.EngramArgs, "tf_ds_card_engram_args" },
    .{ glue.AttnArgs, "tf_ds_card_attn_args" },               .{ glue.QKvNormArgs, "tf_ds_card_q_kv_norm_args" },
    .{ glue.KvStoreArgs, "tf_ds_card_kv_store_args" },        .{ glue.RopeQdArgs, "tf_ds_card_rope_qd_args" },
    .{ glue.RopeHeadsArgs, "tf_ds_card_rope_heads_args" },
    .{ glue.IndexArgs, "tf_ds_card_index_args" },             .{ glue.IndexSelectArgs, "tf_ds_card_index_select_args" },
    .{ glue.GateLogitsArgs, "tf_ds_card_gate_logits_args" },  .{ glue.RoutePartsArgs, "tf_ds_card_route_parts_args" },
    .{ glue.HeadFiniteArgs, "tf_ds_card_head_finite_args" },  .{ glue.SwigluArgs, "tf_ds_card_swiglu_args" },
    .{ glue.HeadArgmaxArgs, "tf_ds_card_head_argmax_args" },  .{ glue.HeadTopkArgs, "tf_ds_card_head_topk_args" },
    .{ glue.PollArgs, "tf_ds_card_poll_args" },               .{ glue.Part, "tf_ds_card_part" },
    .{ glue.PublishArgs, "tf_ds_card_publish_args" },         .{ glue.Span, "tf_ds_card_span" },
    .{ glue.SpansArgs, "tf_ds_card_spans_args" },             .{ glue.Grid, "tf_ds_card_grid" },
    .{ glue.LoopLoraAArgs, "tf_ds_card_loop_lora_a_args" },    .{ glue.LoopLoraBArgs, "tf_ds_card_loop_lora_b_args" },
    .{ glue.LoopEntryMidArgs, "tf_ds_card_loop_entry_mid_args" }, .{ glue.LoopEntryOutArgs, "tf_ds_card_loop_entry_out_args" },
    .{ glue.LoopCdArgs, "tf_ds_card_loop_cd_args" },          .{ glue.LoopReduceAddArgs, "tf_ds_card_loop_reduce_add_args" },
};

test "every struct has the C compiler's size, fields and offsets" {
    @setEvalBranchQuota(100_000);
    var count: c_ulong = 0;
    const rows = C.tf_ds_card_layout(&count)[0..count];
    var seen: usize = 0;
    inline for (structs) |p| {
        const names = @typeInfo(p[0]).@"struct".field_names;
        // the C struct has no field the Zig one lacks
        try t.expectEqual(@typeInfo(@field(C, p[1])).@"struct".field_names.len, names.len);
        for (rows) |r| {
            if (!std.mem.eql(u8, std.mem.span(r.type), p[1])) continue;
            seen += 1;
            const field = std.mem.span(r.field);
            if (field.len == 0) {
                try t.expectEqual(r.size, @sizeOf(p[0]));
                continue;
            }
            var found = false;
            inline for (names) |n| if (std.mem.eql(u8, n, field)) {
                found = true;
                errdefer std.debug.print("{s}.{s}\n", .{ p[1], n });
                try t.expectEqual(r.offset, @offsetOf(p[0], n));
                try t.expectEqual(r.size, @sizeOf(@FieldType(p[0], n)));
            };
            try t.expect(found);
        }
        const n_rows = blk: {
            var n: usize = 0;
            for (rows) |r| n += @intFromBool(std.mem.eql(u8, std.mem.span(r.type), p[1]));
            break :blk n;
        };
        try t.expectEqual(names.len + 1, n_rows);
    }
    try t.expectEqual(rows.len, seen);
}

test "the constants are the headers'" {
    inline for (.{
        .{ C.TF_DS_CARD_DENSE_ROWS, glue.dense_rows },               .{ C.TF_DS_CARD_PAIR_CTL, glue.pair_ctl },
        .{ C.TF_DS_CARD_PAIR_MAX, glue.pair_max },                   .{ C.TF_DS_EXL3_GMAX, glue.gmax },
        .{ C.TF_DS_CARD_DENSE_BLOCK, glue.dense_block },             .{ C.TF_DS_CARD_REFUSED, glue.refused },
        .{ C.TF_DS_CARD_F16, @backingInt(glue.Dt.f16) },             .{ C.TF_DS_CARD_BF16, @backingInt(glue.Dt.bf16) },
        .{ C.TF_DS_CARD_F32, @backingInt(glue.Dt.f32) },             .{ C.TF_DS_CARD_MIX_BLOCK, glue.mix_block },
        .{ C.TF_DS_CARD_MIX_ROWS, glue.mix_rows },                   .{ C.TF_DS_CARD_HC_CNT_BYTES, glue.hc_cnt_bytes },
        .{ C.TF_DS_CARD_INDEX_K, glue.index_k },                     .{ C.TF_DS_CARD_INDEX_POOL, glue.index_pool },
        .{ C.TF_DS_CARD_INDEX_N_MAX, glue.index_n_max },             .{ C.TF_DS_CARD_ROUTE_ROWS, glue.route_rows },
        .{ C.TF_DS_CARD_GATE_LOGITS_BLOCK, glue.gate_logits_block }, .{ C.TF_DS_CARD_ROUTE_PARTS_BLOCK, glue.route_parts_block },
        .{ C.TF_DS_CARD_SWIGLU_BLOCK, glue.swiglu_block },           .{ C.TF_DS_CARD_HEAD_ARGMAX_BLOCK, glue.argmax_block },
        .{ C.TF_DS_CARD_HEAD_TOPK_BLOCK, glue.topk_block },          .{ C.TF_DS_CARD_HEAD_TILE, glue.head_tile },
        .{ C.TF_DS_CARD_HEAD_WANT, glue.head_want },                 .{ C.TF_DS_CARD_LINK_BLOCK, glue.link_block },
        .{ C.TF_DS_CARD_LINK_STATE_BYTES, glue.link_state_bytes },   .{ C.TF_DS_CARD_SPANS_MAX, glue.spans_max },
        .{ C.TF_DS_CARD_LOOP_BLOCK, glue.link_block },               .{ C.TF_DS_CARD_LOOP_ENTRY_BLOCK, glue.entry_block },
        .{ C.TF_DS_CARD_LOOP_MAX_D, glue.loop_max_d },               .{ C.TF_DS_CARD_LOOP_LORA_RANK, 16 },
        .{ C.TF_DS_CARD_LOOP_ENTRY_RANK, 128 },                      .{ C.TF_DS_CARD_LOOP_LORA_A_COLS, 2 },
        .{ C.TF_DS_CARD_LOOP_LORA_B_ROWS, 8 },                       .{ C.TF_DS_CARD_LOOP_WAVES, 8 },
        .{ C.TF_DS_CARD_POLL_GRID, 1 },
    }) |p| try t.expectEqual(@as(i64, p[0]), @as(i64, p[1]));
    for (1..17) |r| {
        try t.expectEqual(@as(u64, C.TF_DS_CARD_HC_PART_BYTES(r)), glue.hcPartBytes(r));
        try t.expectEqual(@as(u64, C.TF_DS_CARD_ARGMAX_SCRATCH(r)), glue.argmaxScratch(r));
        for ([_]usize{ 1, 4096, 4097, slab.vocab }) |n| try t.expectEqual(@as(u64, C.TF_DS_CARD_TOPK_SCRATCH(r, n)), glue.topkScratch(r, n));
    }
}

pub const Rand = struct {
    r: std.Random,

    /// An address or length: mostly aligned to 16, sometimes off by a little, sometimes 0.
    pub fn wide(x: Rand) u64 {
        const v = x.r.int(u36) & ~@as(u64, 4095);
        return switch (x.r.uintLessThan(u8, 24)) {
            0 => 0,
            1 => v + 8,
            2 => v + 4,
            3 => v + 2,
            4 => v + 1,
            else => v + 16 * @as(u64, x.r.uintLessThan(u8, 4)),
        };
    }

    fn small(x: Rand) i32 {
        const good = [_]i32{ 1, 1, 2, 4, 6, 8, 16, 16, 17, 64, 128, 144, 256, 384, 512, 513, 1280, 2304, 5120, 129280, 131073, 2097152, 0, -1, 3 };
        return good[x.r.uintLessThan(usize, good.len)];
    }

    /// Fills every field of an args struct so that the C twin gets the same bytes.
    pub fn fill(x: Rand, p: anytype) void {
        const S = @typeInfo(@TypeOf(p)).pointer.child;
        inline for (@typeInfo(S).@"struct".field_names) |n| {
            const f = &@field(p, n);
            switch (@TypeOf(f.*)) {
                u64 => f.* = x.wide(),
                i64 => f.* = if (x.r.boolean()) x.small() else @intCast(x.wide() & 0xffff),
                i32 => f.* = x.small(),
                u32 => f.* = if (x.r.uintLessThan(u8, 8) == 0) x.r.int(u32) else x.r.uintLessThan(u32, slab.bytes / 16 + 64) * 16,
                f32 => f.* = x.r.float(f32),
                [2]u64, [4]u64 => for (f) |*v| {
                    v.* = x.wide();
                },
                [3]glue.Part => for (f) |*v| x.fill(v),
                else => @compileError(@typeName(@TypeOf(f.*))),
            }
        }
    }
};

pub fn twin(comptime T: type, p: anytype) *const T {
    return @ptrCast(@alignCast(p));
}

test "each limit answers as the header's does, both ways" {
    var prng: std.Random.DefaultPrng = .init(7);
    const x: Rand = .{ .r = prng.random() };
    inline for (.{
        .{ glue.HcArgs, C.tf_ds_card_hc_args, glue.hcOk, C.tf_ds_card_hc_ok },
        .{ glue.EmbedArgs, C.tf_ds_card_embed_args, glue.embedOk, C.tf_ds_card_embed_ok },
        .{ glue.EngramArgs, C.tf_ds_card_engram_args, glue.engramOk, C.tf_ds_card_engram_ok },
        .{ glue.QKvNormArgs, C.tf_ds_card_q_kv_norm_args, glue.qKvNormOk, C.tf_ds_card_q_kv_norm_args_ok },
        .{ glue.KvStoreArgs, C.tf_ds_card_kv_store_args, glue.kvStoreOk, C.tf_ds_card_kv_store_args_ok },
        .{ glue.RopeQdArgs, C.tf_ds_card_rope_qd_args, glue.ropeQdOk, C.tf_ds_card_rope_qd_args_ok },
        .{ glue.RopeHeadsArgs, C.tf_ds_card_rope_heads_args, glue.ropeHeadsOk, C.tf_ds_card_rope_heads_args_ok },
        .{ glue.IndexSelectArgs, C.tf_ds_card_index_select_args, glue.indexSelectOk, C.tf_ds_card_index_select_ok },
        .{ glue.GateLogitsArgs, C.tf_ds_card_gate_logits_args, glue.gateLogitsOk, C.tf_ds_card_gate_logits_ok },
        .{ glue.RoutePartsArgs, C.tf_ds_card_route_parts_args, glue.routePartsOk, C.tf_ds_card_route_parts_ok },
        .{ glue.SwigluArgs, C.tf_ds_card_swiglu_args, glue.swigluOk, C.tf_ds_card_swiglu_rot_ok },
        .{ glue.HeadFiniteArgs, C.tf_ds_card_head_finite_args, glue.headFiniteOk, C.tf_ds_card_head_finite_ok },
        .{ glue.HeadArgmaxArgs, C.tf_ds_card_head_argmax_args, glue.headArgmaxOk, C.tf_ds_card_head_argmax_ok },
        .{ glue.HeadTopkArgs, C.tf_ds_card_head_topk_args, glue.headTopkOk, C.tf_ds_card_head_topk_ok },
        .{ glue.PollArgs, C.tf_ds_card_poll_args, glue.pollOk, C.tf_ds_card_poll_ok },
        .{ glue.PublishArgs, C.tf_ds_card_publish_args, glue.publishOk, C.tf_ds_card_publish_ok },
    }) |k| {
        var yes: usize = 0;
        for (0..200_000) |i| {
            var a: k[0] = .{};
            x.fill(&a);
            // half of them with small counts put right, so that both answers come up
            if (i % 2 == 0) inline for (.{ "rows", "np", "topk", "slots", "ne", "kc", "want", "stride", "n", "width", "ld", "ldh", "xs", "bytes", "group", "flag", "fault", "wait_ns", "src", "d", "k" }) |n| if (@hasField(k[0], n)) {
                const good: ?i64 = comptime if (@FieldType(k[0], n) == u64 and n.len == 1) null else if (n[0] == 'l' or n[0] == 't' and n[1] == 'a') 5120 else if (n[0] == 'd' or n[0] == 'k' and n.len == 1) 512 else if (std.mem.eql(u8, n, "np")) 2 else if (std.mem.eql(u8, n, "ne")) 384 else if (std.mem.eql(u8, n, "stride")) 528 else if (std.mem.eql(u8, n, "want")) 24 else if (std.mem.eql(u8, n, "width")) 2304 else if (std.mem.eql(u8, n, "group") or std.mem.eql(u8, n, "kc")) 1 else if (std.mem.eql(u8, n, "flag")) slab.flagAt(.head, 1, 0) else if (std.mem.eql(u8, n, "fault")) 0x0201 else if (std.mem.eql(u8, n, "bytes")) 4096 else if (std.mem.eql(u8, n, "wait_ns")) 1_000_000_000 else if (std.mem.eql(u8, n, "src")) slab.sum_off else if (std.mem.eql(u8, n, "xs")) 5120 else 8;
                if (good) |v| @field(a, n) = @intCast(v);
            };
            if (k[0] == glue.PublishArgs and i % 4 == 0) for (&a.part, 1..) |*p, j| { // (places apart from one another)
                p.dst = @intCast(slab.x_off + j * slab.x_step);
                p.bytes = 4096;
            };
            const want = k[3](twin(k[1], &a)) != 0;
            yes += @intFromBool(want);
            t.expectEqual(want, k[2](&a)) catch |e| {
                std.debug.print("{s}: {any}\n", .{ @typeName(k[0]), a });
                return e;
            };
        }
        errdefer std.debug.print("{s}: {d} of 200000 accepted\n", .{ @typeName(k[0]), yes });
        try t.expect(yes > 200 and yes < 199_800);
    }
    for (0..200_000) |_| {
        var a: glue.AttnArgs = .{};
        x.fill(&a);
        if (x.r.boolean()) a.ring_size = 144;
        const span = x.r.intRangeAtMost(i32, -1, 20);
        try t.expectEqual(C.tf_ds_card_attn_args_ok(twin(C.tf_ds_card_attn_args, &a), span) != 0, glue.attnOk(&a, span));
    }
    for (0..200_000) |i| {
        var a: glue.IndexArgs = .{};
        x.fill(&a);
        if (i % 2 == 0) a.n = 4096;
        for ([_]i32{ 0, 4 }) |rb| try t.expectEqual(C.tf_ds_card_index_ok(twin(C.tf_ds_card_index_args, &a), rb) != 0, glue.indexOk(&a, rb));
    }
    for (0..20_000) |_| {
        var a: glue.SpansArgs = .{ .n = x.r.uintLessThan(u64, 48) };
        for (&a.s) |*s| s.* = .{ .dst = 16 + (x.wide() & ~@as(u64, 15)), .src = 32, .bytes = x.r.uintLessThan(u64, 1 << 17) * 4 };
        if (x.r.boolean()) a.s[x.r.uintLessThan(usize, glue.spans_max)].src = x.wide();
        try t.expectEqual(C.tf_ds_card_spans_ok(twin(C.tf_ds_card_spans_args, &a)) != 0, glue.spansOk(&a));
        if (a.n <= glue.spans_max) try t.expectEqual(C.tf_ds_card_spans_grid(twin(C.tf_ds_card_spans_args, &a)), glue.spansGrid(&a));
    }
}

test "grids and scratch sizes" {
    for (1..17) |i| {
        const r: i32 = @intCast(i);
        try t.expectEqual(@as(u32, @intCast(C.tf_ds_card_hc_site_grid(r))), glue.hcSiteGrid(r));
        try t.expectEqual(@as(u32, @intCast(C.tf_ds_card_hc_row_grid(r))), glue.hcRowGrid(r));
        try t.expectEqual(@as(u32, @intCast(C.tf_ds_card_hc_coef_grid(r))), glue.hcCoefGrid(r));
        try t.expectEqual(@as(u32, @intCast(C.tf_ds_card_swiglu_rot_grid(r, 2304))), glue.swigluGrid(r, 2304));
        try t.expectEqual(@as(u32, @intCast(C.tf_ds_card_swiglu_grid(r, 2304))), glue.swigluPlainGrid(r, 2304));
        try t.expectEqual(@as(u32, @intCast(C.tf_ds_card_dense_smem(r))), glue.denseSmem(r));
        try t.expectEqual(C.tf_ds_card_attn_scratch(r, 64), glue.attnScratch(i, 64));
        for ([_]i32{ 0, 1, 31, 32, 33, 512 }) |n| try sameGrid(C.tf_ds_card_attn_score_grid(r, 64, n), glue.attnScoreGrid(r, 64, n));
        try sameGrid(C.tf_ds_card_attn_value_grid(r, 64), glue.attnValueGrid(r, 64));
        try sameGrid(C.tf_ds_card_q_kv_norm_grid(r), glue.qKvNormGrid(r));
        for ([_]i32{ 128, 512 }) |d| try sameGrid(C.tf_ds_card_kv_store_grid(r, d), glue.kvStoreGrid(r, d));
        try sameGrid(C.tf_ds_card_rope_qd_grid(r), glue.ropeQdGrid(r));
        try sameGrid(C.tf_ds_card_rope_heads_grid(r, 64, 64), glue.ropeHeadsGrid(r, 64, 64));
    }
    for ([_]i32{ 1, 4096, 4097, slab.vocab }) |n| try t.expectEqual(@as(u32, @intCast(C.tf_ds_card_head_tiles(n))), glue.headTiles(n));
}

pub fn sameGrid(c: C.tf_ds_card_grid, z: glue.Grid) !void {
    try t.expectEqualSlices(u8, std.mem.asBytes(&c), std.mem.asBytes(&z));
}

test "the dense builders make the header's bytes" {
    var prng: std.Random.DefaultPrng = .init(11);
    const x: Rand = .{ .r = prng.random() };
    const Ks = [_]i32{ 512, 1280, 2304, 4096, 5120, 6144, 8192, 5000 };
    const Ns = [_]i32{ 128, 512, 1024, 1280, 2304, 4096, 5120, 25600, 32768, 129280, 100 };
    for (Ks) |k| for (Ns) |n| for ([_]i32{ 1, 5, 8, 16 }) |m| {
        try t.expectEqual(@as(i64, C.tf_ds_card_dense_sk(k, n)), glue.denseSk(k, n));
        try t.expectEqual(C.tf_ds_card_dense_z_floats(k, n, m), glue.denseZFloats(k, n, m));
    };
    var accepted: usize = 0;
    for (0..20_000) |_| {
        const m = x.r.intRangeAtMost(i32, 1, 17);
        var a: glue.GArgs = .{};
        var b: C.tf_ds_exl3_gargs = std.mem.zeroes(C.tf_ds_exl3_gargs);
        var ga: i32 = 0;
        var gb: c_int = 0;
        var za: u64 = 1 << 40;
        var zb: u64 = 1 << 40;
        const k2: i32 = ([_]i32{ 10, 12, 16 })[x.r.uintLessThan(usize, 3)];
        for (0..x.r.intRangeAtMost(usize, 1, 9)) |_| {
            const w: glue.Lin = .{ .T = x.wide(), .suh = x.wide(), .svh = x.wide(), .K = Ks[x.r.uintLessThan(usize, Ks.len)], .N = Ns[x.r.uintLessThan(usize, Ns.len)], .K2 = k2 };
            const xh = x.wide();
            const y = x.wide();
            const dt: glue.Dt = @fromBackingInt(@intCast(x.r.uintLessThan(u8, 3)));
            _ = a.add(&ga, &za, m, w, xh, w.K, y, w.N, dt, 4096);
            _ = C.tf_ds_card_glinear_add(&b, &gb, &zb, m, w.K, w.N, k2, w.T, w.svh, xh, w.K, y, w.N, @backingInt(dt), 4096);
        }
        try t.expectEqual(gb, ga);
        try t.expectEqual(zb, za);
        try t.expectEqualSlices(u8, std.mem.asBytes(&b), std.mem.asBytes(&a));
        try t.expectEqual(C.tf_ds_card_glinear_ok(&b) != 0, glue.glinearOk(&a));
        accepted += @intFromBool(ga > 0);
        var ra: glue.RArgs = .{};
        var rb: C.tf_ds_exl3_rargs = std.mem.zeroes(C.tf_ds_exl3_rargs);
        ga = 0;
        gb = 0;
        for (0..2) |_| {
            const v = [_]u64{ x.wide(), x.wide(), x.wide() };
            ra.add(&ga, m, 1280, v[0], 1280, .bf16, v[1], v[2]);
            C.tf_ds_card_rot_add(&rb, &gb, m, 1280, v[0], 1280, @backingInt(glue.Dt.bf16), v[1], v[2]);
        }
        try t.expectEqual(gb, ga);
        try t.expectEqualSlices(u8, std.mem.asBytes(&rb), std.mem.asBytes(&ra));
    }
    try t.expect(accepted > 1000 and accepted < 19_000);
}

test "the pair of a layer's output projection, sound and spoilt" {
    for ([_]i32{ 10, 12 }) |k2| for (1..9) |rows| for (0..6) |spoil| {
        const m: i32 = @intCast(rows);
        var a: glue.PairArgs = .{};
        var b: C.tf_ds_card_pair_args = std.mem.zeroes(C.tf_ds_card_pair_args);
        var ga: i32 = 0;
        var gb: c_int = 0;
        var za: u64 = 1 << 30;
        var zb: u64 = 1 << 30;
        for (0..9) |i| {
            const last = i == 8;
            const w: glue.Lin = .{ .T = 0x1000, .suh = 0x2000, .svh = 0x3000, .K = if (last) 8192 else 4096, .N = if (last) 5120 else 1024, .K2 = k2 };
            const la = a.add(&ga, &za, m, w, 0x9000, w.K, 0x10000, 8192, .f32, 0x7000);
            const lb = C.tf_ds_card_pair_add(&b, &gb, &zb, m, w.K, w.N, k2, w.T, w.svh, 0x9000, w.K, 0x10000, 8192, 2, 0x7000);
            if (!last) {
                inline for (.{ la, lb }) |l| {
                    l.*.rsuh = 0x2000;
                    l.*.rxh = if (spoil == 1 and i == 3) 0x9100 else 0x9000;
                    l.*.ldr = if (spoil == 2 and i == 3) 4096 else 8192;
                    l.*.roff = @intCast(if (spoil == 3 and i == 3) 0 else if (spoil == 4 and i == 3) 3 * 1024 + 64 else i * 1024);
                }
            }
        }
        if (spoil == 5) {
            a.n = 8;
            b.n = 8;
        }
        try t.expectEqual(gb, ga);
        try t.expectEqualSlices(u8, std.mem.asBytes(&b), std.mem.asBytes(&a));
        const want = C.tf_ds_card_pair_ok(&b) != 0;
        try t.expectEqual(want, glue.pairOk(&a));
        if (spoil == 0) try t.expect(want);
        if (spoil == 3 or spoil == 4) try t.expect(!want);
    };
}

test "the link's launches are link.h's" {
    const base = 0x7f00_0000_0000;
    const st = 0x5000_0000;
    for ([_]u32{ 1, 5, 8 }) |rows| for (0..2) |g| for ([_]usize{ 0, 17, 39 }) |l| {
        const a: glue.At = .{ .slab = base, .state = st, .wait_ns = 5_000_000_000, .epoch = 77, .group = @intCast(g), .start = @intCast(g * 8), .rows = rows };
        const gi: u32 = @intCast(g);
        const li: u32 = @intCast(l);
        try same(C.tf_ds_card_poll_sum(base, st, a.wait_ns, 77, gi, li, rows, 0x4000), glue.pollSum(a, l, 0x4000));
        for (0..2) |j| try same(C.tf_ds_card_poll_engram(base, st, a.wait_ns, 77, gi, li, @intCast(j), a.start, rows, 0x4000), glue.pollEngram(a, l, j, 0x4000));
        const x = glue.publishX(a, l, 0x100, 0x200, 0x300);
        try same(C.tf_ds_card_publish_x(base, st, 77, gi, li, rows, 0x100, 0x200, 0x300), x);
        try t.expect(glue.publishOk(&x) and glue.pollOk(&glue.pollSum(a, l, 0x4000)));
        try same(C.tf_ds_card_publish_taps(base, st, 77, gi, a.start, rows, 0x100), glue.publishTaps(a, 0x100));
        for ([_]slab.HeadOut{ .full, .argmax, .candidates }) |h| {
            const p = glue.publishHead(a, h, 0x100);
            const q = C.tf_ds_card_publish_head(base, st, 77, gi, a.start, rows, @backingInt(h), 0x100);
            try same(q, p);
            try t.expectEqual(C.tf_ds_card_publish_grid(&q), glue.publishGrid(&p));
        }
    };
    // no place in the slab: all zero, and refused
    for ([_][4]u32{ .{ 0, 0, 0, 9 }, .{ 0, 0, 0, 0 }, .{ 2, 0, 0, 1 }, .{ 1, 52, 0, 1 }, .{ 1, 0, 9, 8 } }) |v| {
        const a: glue.At = .{ .slab = base, .state = st, .wait_ns = 5_000_000_000, .epoch = 77, .group = v[0], .start = v[2], .rows = v[3] };
        try same(C.tf_ds_card_poll_sum(base, st, a.wait_ns, 77, v[0], v[1], v[3], 0x4000), glue.pollSum(a, v[1], 0x4000));
        try same(C.tf_ds_card_poll_engram(base, st, a.wait_ns, 77, v[0], v[1], 0, v[2], v[3], 0x4000), glue.pollEngram(a, v[1], 0, 0x4000));
        const x = glue.publishX(a, v[1], 0x100, 0x200, 0x300);
        try same(C.tf_ds_card_publish_x(base, st, 77, v[0], v[1], v[3], 0x100, 0x200, 0x300), x);
        try same(C.tf_ds_card_publish_taps(base, st, 77, v[0], v[2], v[3], 0x100), glue.publishTaps(a, 0x100));
        try same(C.tf_ds_card_publish_head(base, st, 77, v[0], v[2], v[3], 0, 0x100), glue.publishHead(a, .full, 0x100));
        if (v[2] == 0) try t.expect(!glue.publishOk(&x) and !glue.pollOk(&glue.pollSum(a, v[1], 0x4000)));
    }
    var rings: [slab.layers]u64 = undefined;
    var pass: [slab.pass_layers]u64 = undefined;
    var raws: [6]u64 = undefined;
    var planes: [4][4]u64 = undefined;
    for (&rings, 0..) |*r, i| r.* = 0x1000_0000 + i * 0x100_0000;
    for (&pass, 0..) |*r, i| r.* = 0x5000_0000 + i * 0x100_0000;
    for (&raws, 0..) |*r, i| r.* = 0x9000_0000 + i * 0x100_0000;
    for (&planes, 0..) |*p, i| for (p, 0..) |*q, j| {
        q.* = 0x1_0000_0000 + (i * 4 + j) * 0x1000_0000;
    };
    for (0..2) |buf| for ([_]bool{ false, true }) |to_card| {
        try same(C.tf_ds_card_spans_image(base, @intCast(buf), @intFromBool(to_card), 5, &rings, &pass, slab.pass_layers, &raws), glue.spansImage(base, buf, to_card, 5, &rings, &pass, &raws));
        try same(C.tf_ds_card_spans_image(base, @intCast(buf), @intFromBool(to_card), 5, &rings, &pass, 0, &raws), glue.spansImage(base, buf, to_card, 5, &rings, &[_]u64{}, &raws));
        for ([_][3]usize{ .{ 0, 0, 8192 }, .{ 65536, 100, 131 }, .{ 2, 4, 4 }, .{ 1024, 0, 1 } }) |p|
            try same(C.tf_ds_card_spans_pool(base, @intCast(buf), @intFromBool(to_card), p[0], p[1], p[2], &planes[0]), try glue.spansPool(base, buf, to_card, p[0], p[1], p[2], &planes));
    };
}

fn same(c: anytype, z: anytype) !void {
    try t.expectEqualSlices(u8, std.mem.asBytes(&c), std.mem.asBytes(&z));
}

test "the scheduler and the card compile" {
    std.testing.refAllDecls(sched.Sched);
    std.testing.refAllDecls(cardz);
    std.testing.refAllDecls(cardz.Impl);
    std.testing.refAllDecls(@import("round_main.zig"));
    _ = @import("sched_test.zig");
    _ = @import("watch_test.zig");
}
