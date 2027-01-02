//! Every launch sched.zig makes for a round, against the kernels' own guards (their C headers); no card, no driver.
const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41");
const slab = dsv41.card.slab;
const glue = dsv41.card_cuda.glue;
const sched = dsv41.card_cuda.sched;
const C = @import("glue_h");
const abi = cuda.abi;
const t = std.testing;

const Fake = struct {
    var seen: std.EnumArray(sched.Kernel, usize) = .initFill(0);
    var refused: ?sched.Kernel = null;
    var span: i32 = 0; // of the round

    fn copyIn(_: abi.DevicePtr, _: ?*const anyopaque, _: usize, _: abi.Stream) callconv(.c) abi.Result {
        return 0;
    }
    fn copyOut(_: ?*anyopaque, _: abi.DevicePtr, _: usize, _: abi.Stream) callconv(.c) abi.Result {
        return 0;
    }
    fn copyDtoD(_: abi.DevicePtr, _: abi.DevicePtr, _: usize, _: abi.Stream) callconv(.c) abi.Result {
        return 0;
    }
    fn wait(_: abi.Stream, _: abi.Event, _: c_uint) callconv(.c) abi.Result {
        return 0;
    }
    fn record(_: abi.Event, _: abi.Stream) callconv(.c) abi.Result {
        return 0;
    }
    fn launch(f: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        const k: sched.Kernel = @fromBackingInt(@intCast(@intFromPtr(f) / 16 - 1));
        seen.getPtr(k).* += 1;
        if (!allowed(k, params.?[0].?)) refused = refused orelse k;
        return 0;
    }
};

fn arg(comptime T: type, p: *anyopaque) *const T {
    return @ptrCast(@alignCast(p));
}

/// The header's answer to a launch's first argument.
fn allowed(k: sched.Kernel, p: *anyopaque) bool {
    return switch (k) {
        .hc_site, .hc_row, .hc_coef, .hc_post => C.tf_ds_card_hc_ok(arg(C.tf_ds_card_hc_args, p)) != 0,
        .engram_gate => C.tf_ds_card_engram_ok(arg(C.tf_ds_card_engram_args, p)) != 0,
        .embed_init => C.tf_ds_card_embed_ok(arg(C.tf_ds_card_embed_args, p)) != 0,
        .glinear_k8, .glinear_k10, .glinear_k12, .glinear_k16 => C.tf_ds_card_glinear_ok(arg(C.tf_ds_exl3_gargs, p)) != 0,
        .glinear_pair_k8, .glinear_pair_k10, .glinear_pair_k12 => C.tf_ds_card_pair_ok(arg(C.tf_ds_card_pair_args, p)) != 0,
        .rot_many => ok: {
            const a = arg(C.tf_ds_exl3_rargs, p);
            if (a.n < 1 or a.n > C.TF_DS_EXL3_GMAX) break :ok false;
            for (a.l[0..@intCast(a.n)]) |l| if (C.tf_ds_card_rot_layer_ok(a.M, l.K, l.x, l.ldx, l.x_dtype, l.suh, l.xh) == 0) break :ok false;
            break :ok true;
        },
        .q_kv_norm => C.tf_ds_card_q_kv_norm_args_ok(arg(C.tf_ds_card_q_kv_norm_args, p)) != 0,
        .kv_store => C.tf_ds_card_kv_store_args_ok(arg(C.tf_ds_card_kv_store_args, p)) != 0,
        .attn_score, .attn_value => C.tf_ds_card_attn_args_ok(arg(C.tf_ds_card_attn_args, p), Fake.span) != 0,
        .rope_qd => C.tf_ds_card_rope_qd_args_ok(arg(C.tf_ds_card_rope_qd_args, p)) != 0,
        .rope_heads => C.tf_ds_card_rope_heads_args_ok(arg(C.tf_ds_card_rope_heads_args, p)) != 0,
        .index_score_t2 => C.tf_ds_card_index_ok(arg(C.tf_ds_card_index_args, p), 4) != 0,
        .index_cand => C.tf_ds_card_index_ok(arg(C.tf_ds_card_index_args, p), 0) != 0,
        .index_select => C.tf_ds_card_index_select_ok(arg(C.tf_ds_card_index_select_args, p)) != 0,
        .index_wts, .iota_vis => true, // no guard in the headers
        .gate_logits => C.tf_ds_card_gate_logits_ok(arg(C.tf_ds_card_gate_logits_args, p)) != 0,
        .route_parts => C.tf_ds_card_route_parts_ok(arg(C.tf_ds_card_route_parts_args, p)) != 0,
        .swiglu_rot, .swiglu => C.tf_ds_card_swiglu_rot_ok(arg(C.tf_ds_card_swiglu_args, p)) != 0,
        .head_argmax => C.tf_ds_card_head_argmax_ok(arg(C.tf_ds_card_head_argmax_args, p)) != 0,
        .head_topk => C.tf_ds_card_head_topk_ok(arg(C.tf_ds_card_head_topk_args, p)) != 0,
        .head_finite => C.tf_ds_card_head_finite_ok(arg(C.tf_ds_card_head_finite_args, p)) != 0,
        .poll => C.tf_ds_card_poll_ok(arg(C.tf_ds_card_poll_args, p)) != 0,
        .publish => C.tf_ds_card_publish_ok(arg(C.tf_ds_card_publish_args, p)) != 0,
        .spans => C.tf_ds_card_spans_ok(arg(C.tf_ds_card_spans_args, p)) != 0,
        .loop_lora_a => C.tf_ds_card_loop_lora_a_ok(arg(C.tf_ds_card_loop_lora_a_args, p)) != 0,
        .loop_lora_b => C.tf_ds_card_loop_lora_b_ok(arg(C.tf_ds_card_loop_lora_b_args, p)) != 0,
        .loop_entry_mid => C.tf_ds_card_loop_entry_mid_ok(arg(C.tf_ds_card_loop_entry_mid_args, p)) != 0,
        .loop_entry_out => C.tf_ds_card_loop_entry_out_ok(arg(C.tf_ds_card_loop_entry_out_args, p)) != 0,
        .loop_cd => C.tf_ds_card_loop_cd_ok(arg(C.tf_ds_card_loop_cd_args, p)) != 0,
        .loop_reduce_add => C.tf_ds_card_loop_reduce_add_ok(arg(C.tf_ds_card_loop_reduce_add_args, p)) != 0,
    };
}

/// Addresses as the card gives them out: each buffer at a multiple of 256.
const Places = struct {
    at: u64 = 1 << 32,

    fn take(p: *Places, bytes: usize) u64 {
        defer p.at += std.mem.alignForward(u64, @max(bytes, 1), 256);
        return p.at;
    }
    fn lin(p: *Places, k: i32, n: i32, k2: i32) glue.Lin {
        return .{ .T = p.take(4096), .suh = p.take(4096), .svh = p.take(4096), .K = k, .N = n, .K2 = k2 };
    }
};

const keys = 1 << 20;

/// The weights' shapes, every linear of k2 half bits (the output's pair has no 16).
fn weights(p: *Places, k2: i32) sched.Weights {
    var w: sched.Weights = .{ .head = p.lin(5120, slab.vocab, k2), .norm = p.take(4096) };
    for (&w.layers, 0..) |*y, l| {
        inline for (.{ "an", "fn_a", "sc_a", "ba_a", "fnw", "fn_f", "sc_f", "ba_f", "qn", "kvn", "sink", "gate", "bias", "woa_suh" }) |n| @field(y, n) = p.take(4096);
        y.wqa = p.lin(5120, 1280, k2);
        y.wkv = p.lin(5120, 512, k2);
        y.wqb = p.lin(1280, 32768, k2);
        for (&y.woa) |*v| v.* = p.lin(4096, 1024, @min(k2, 12));
        y.wob = p.lin(8192, 5120, @min(k2, 12));
        y.w1 = p.lin(5120, 2304, k2);
        y.w3 = p.lin(5120, 2304, k2);
        y.w2 = p.lin(2304, 5120, k2);
        if (std.mem.indexOfScalar(u8, &slab.pool_layers, @intCast(l))) |i| {
            y.cwkv = p.lin(5120, 512, k2);
            if (slab.pool_ratio[i] == 2) y.cgate = p.lin(5120, 512, k2);
            y.iwk = p.lin(512, 128, k2);
            y.cn = p.take(4096);
            y.ikn = p.take(4096);
        }
        if (sched.poolOf(l) != null) {
            y.iwqb = p.lin(1280, 4096, k2);
            y.wproj = p.take(4096);
        }
        if (l == sched.engram_at[0] or l == sched.engram_at[1]) {
            y.eng = p.lin(slab.engram_k, 5 * 5120, k2);
            y.qk = p.take(4096);
        }
    }
    return w;
}

const Rig = struct {
    d: cuda.Driver = undefined,
    out: [slab.max_groups]sched.Glue = undefined,
    back: [slab.max_groups]sched.Own = undefined,
    s: sched.Sched = undefined,

    fn init(r: *Rig, k2: i32) void {
        r.d.api.cuMemcpyHtoDAsync_v2 = Fake.copyIn;
        r.d.api.cuMemcpyDtoHAsync_v2 = Fake.copyOut;
        r.d.api.cuMemcpyDtoDAsync_v2 = Fake.copyDtoD;
        r.d.api.cuStreamWaitEvent = Fake.wait;
        r.d.api.cuEventRecord = Fake.record;
        r.d.api.cuLaunchKernel = Fake.launch;
        var p: Places = .{};
        const s = &r.s;
        s.* = .{ .k = undefined, .w = weights(&p, k2), .st = undefined, .grp = undefined, .streams = @splat(.{ .d = &r.d, .handle = null }), .stored = @splat(.{ .d = &r.d, .handle = null }), .slab_at = 1 << 40, .wait_ns = 1_000_000_000, .status = p.take(@sizeOf(sched.Status)), .out = &r.out, .back = &r.back, .sms = 68, .keys = keys, .engram = true };
        for (std.enums.values(sched.Kernel)) |k| s.k.set(k, .{ .d = &r.d, .handle = @ptrFromInt((@as(usize, @backingInt(k)) + 1) * 16) });
        const sizes = sched.Group.sizes(keys, true);
        for (&s.grp) |*g| inline for (@typeInfo(sched.Group).@"struct".field_names) |n| {
            const to = &@field(g, n);
            if (@TypeOf(to.*) == u64) to.* = p.take(@field(sizes, n)) else for (to) |*x| {
                x.* = p.take(@field(sizes, n));
            }
        };
        inline for (.{ &s.st.ring, &s.st.pass_ring, &s.st.anchor, &s.st.anchor_pre, &s.st.raws, &s.st.cos, &s.st.sin }) |a| for (a) |*x| {
            x.* = p.take(1 << 24);
        };
        for (&s.st.planes) |*a| for (a) |*x| {
            x.* = p.take(1 << 28);
        };
        var adapt: sched.Adapt = .{
            .entry = .{ .gs = p.take(4096), .gm = p.take(4096), .a = p.take(4096), .b = p.take(4096) },
            .out = @splat(p.take(1 << 20)),
            .mid = @splat(p.take(1 << 20)),
            .stat = @splat(p.take(1 << 20)),
            .t = @splat(p.take(1 << 20)),
        };
        for ([_]usize{ slab.pass_core0, slab.pass_core0 + slab.pass_layers }) |l| {
            var lo: sched.Lora = undefined;
            inline for (@typeInfo(sched.Lora).@"struct".field_names) |n| @field(lo, n) = p.take(4096);
            adapt.layers[l] = lo;
        }
        s.adapt = adapt;
    }

    fn round(r: *Rig, d: *const slab.Desc) !void {
        try t.expect(r.s.accepts(d, keys, 1 << 21, 4));
        Fake.refused = null;
        try r.s.queue(d);
        errdefer std.debug.print("{d} rows, {d} in the first group, bucket {d}: the {t} launch\n", .{ d.rows, d.count[0], d.bucket, Fake.refused.? });
        try t.expectEqual(null, Fake.refused);
    }
};

/// rows of `streams` streams, `first` of them in group A.
fn desc(rows: u32, first: u32, streams: u32, head: slab.HeadOut, bucket: u32, from: i64, extras: bool) slab.Desc {
    var d: slab.Desc = .{ .rows = rows, .groups = if (first == rows) 1 else 2, .start = .{ 0, first }, .count = .{ first, rows - first }, .head = @backingInt(head), .want = 24, .taps = @intFromBool(extras), .engram = if (extras) slab.engram_layers else 0, .streams = streams, .bucket = bucket };
    if (d.groups == 1) d.start[1] = 0;
    for (0..rows) |i| {
        const stream = i * streams / rows;
        const begin = std.math.divCeil(usize, stream * rows, streams) catch unreachable;
        d.slot[i] = @intCast(stream);
        d.pos[i] = from + @as(i64, @intCast(i - begin));
        d.base[i] = @intCast(stream * (1 << 19));
        d.end[i] = d.base[i] + (1 << 19);
    }
    return d;
}

test "the kernels' guards take every launch of every round shape" {
    var r: Rig = .{};
    Fake.seen = .initFill(0);
    for ([_]i32{ 10, 12, 16 }) |k2| {
        r.init(k2);
        for (1..slab.max_rows + 1) |n| for (1..slab.max_group_rows + 1) |a| {
            if (a > n or n - a > slab.max_group_rows) continue;
            for ([_]u32{ 1, 4 }) |streams| for ([_]slab.HeadOut{ .full, .argmax, .candidates }, 0..) |head, i| {
                if (streams > n) continue;
                Fake.span = @intCast(std.math.divCeil(usize, n, streams) catch unreachable);
                const buckets = [_]u32{ 1024, 16384, 65536, 1 << 18, keys };
                const bucket = buckets[(n + a + i) % buckets.len];
                try r.round(&desc(@intCast(n), @intCast(a), streams, head, bucket, @intCast(bucket / 2 - 40 + n % 2), i != 1));
            };
        };
    }
    {
        var d = desc(4, 2, 1, .argmax, 1024, 100, true);
        d.loop = 1;
        d.steps = slab.max_steps;
        r.init(8);
        r.s.cd_omega = 0.3;
        try r.round(&d);
    }
    for (std.enums.values(sched.Kernel)) |k| {
        errdefer std.debug.print("{t} never launched\n", .{k});
        // (spans and loop_reduce_add: a state's copies and TP2 delta add, no part of a round)
        try t.expect(Fake.seen.get(k) > 0 or k == .spans or k == .loop_reduce_add);
    }
}

test "rows of one slot apart, or not in order, are no round" {
    var r: Rig = .{};
    r.init(12);
    var d = desc(3, 2, 2, .argmax, 1024, 0, false);
    const at = struct {
        fn f(to: *slab.Desc, slots: [3]i64, pos: [3]i64) void {
            for (0..3) |i| {
                to.slot[i] = slots[i];
                to.pos[i] = pos[i];
                to.base[i] = slots[i] * (1 << 19);
                to.end[i] = to.base[i] + (1 << 19);
            }
        }
    }.f;
    at(&d, .{ 0, 0, 1 }, .{ 0, 144, 0 });
    try t.expect(r.s.accepts(&d, keys, 1 << 21, 4)); // (the span is attention's to refuse)
    for ([_][2][3]i64{ .{ .{ 0, 1, 0 }, .{ 0, 0, 144 } }, .{ .{ 0, 1, 0 }, .{ 0, 0, 1 } }, .{ .{ 0, 0, 1 }, .{ 5, 5, 0 } }, .{ .{ 1, 0, 0 }, .{ 0, 9, 8 } } }) |x| {
        at(&d, x[0], x[1]);
        try t.expect(!r.s.accepts(&d, keys, 1 << 21, 4));
    }
}

/// An open card over the fake driver, as far as queueRound and the end's freeing go.
const Half = struct {
    var freed: usize = 0;
    fn free(_: ?*anyopaque) callconv(.c) abi.Result {
        freed += 1;
        return 0;
    }
    fn drop(_: *anyopaque) callconv(.c) abi.Result {
        freed += 1;
        return 0;
    }
};

test "after anybody's fault no round is queued; host memory a lost stream may write is not given back" {
    var r: Rig = .{};
    r.init(12);
    r.d.api.cuMemFreeHost = Half.free;
    var mem = try slab.Slab.map();
    defer mem.unmap();
    var c: dsv41.card_cuda.Impl = undefined;
    c.mem = mem;
    c.s = r.s;
    c.watch = .{};
    c.busy = .init(0);
    c.turn = .init(0);
    c.context = keys;
    c.pool = 1 << 21;
    c.streams = 4;
    const d = desc(4, 2, 1, .argmax, 1024, 100, true);
    for (std.enums.values(slab.By)) |by| {
        mem.init(0, 1000);
        c.broken = false;
        c.ran = false;
        mem.fail(by, .{ .why = .timeout });
        try t.expectError(error.CollectiveFailed, c.card().queueRound(&d));
        try t.expect(!c.ran and c.turn.load(.monotonic) == 0 and c.busy.load(.monotonic) == 0);
    }
    mem.init(0, 1000);
    c.broken = false;
    try c.card().queueRound(&d);
    try t.expectEqual(1, c.turn.load(.monotonic));
    c.reg = .{ .bytes = mem.mem, .ptr = 0, .drop = Half.drop };
    c.pinned = .{ .d = &r.d, .bytes = mem.mem[0..64] };
    Half.freed = 0;
    c.stray = true;
    c.dropHost();
    try t.expectEqual(0, Half.freed);
    c.stray = false;
    c.dropHost();
    try t.expectEqual(2, Half.freed);
}

test "a wrong address stops the round before its launch" {
    var r: Rig = .{};
    inline for (.{ .{ "kvn", sched.Kernel.q_kv_norm }, .{ "cn", sched.Kernel.kv_store }, .{ "sink", sched.Kernel.attn_score }, .{ "gate", sched.Kernel.gate_logits } }) |v| {
        r.init(12);
        @field(r.s.w.layers[slab.pool_layers[0]], v[0]) += 2;
        Fake.span = 4;
        try t.expectError(error.CardRefused, r.s.queue(&desc(8, 4, 2, .argmax, 1024, 100, true)));
        try t.expectEqual(v[1], r.s.where.kernel);
        try t.expectEqual(@as(usize, slab.pool_layers[0]), r.s.where.layer);
    }
    r.init(12);
    r.s.st.cos[1] += 4;
    try t.expectError(error.CardRefused, r.s.queue(&desc(1, 1, 1, .argmax, 4096, 100, true)));
}

test "attention's span is the whole round's, over the groups' boundary" {
    var r: Rig = .{};
    r.init(12);
    var d = desc(16, 8, 1, .argmax, 1024, 100, false);
    for (8..16) |i| d.pos[i] += 2; // 18 positions, 8 in each group: one more than the rings hold beside a window
    try t.expectError(error.CardRefused, r.s.queue(&d));
    try t.expectEqual(sched.Kernel.attn_score, r.s.where.kernel);
}
