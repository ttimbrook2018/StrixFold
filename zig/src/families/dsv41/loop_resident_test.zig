//! Host tests for loop_resident: layout arithmetic, admission, state keys and visit schedule.
const std = @import("std");
const loop_adapter = @import("loop_adapter.zig");
const resident = @import("loop_resident.zig");

const Dims = resident.Dims;
const Layer = resident.Layer;
const Loop = resident.Loop;
const StateKey = resident.StateKey;
const default_core = resident.default_core;
const dimsOf = resident.dimsOf;
const plan = resident.plan;
const stateKey = resident.stateKey;
const validateCoreShape = resident.validateCoreShape;
const visitsOf = resident.visitsOf;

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

test "planWithRouter adds aligned pass-1 router bytes only when router_layers > 0" {
    const lp = @import("loop_plan.zig");
    const d: Dims = .{};
    const ring = (128 + 16) * 512 * 2;
    const p0 = lp.plan(.r5a, d, 2, default_core, .{ 36, 40 }, 4, ring, 2048, 0, true);
    const pr = lp.planWithRouter(.r5a, d, 2, default_core, .{ 36, 40 }, 4, ring, 2048, 0, true, 12);
    try std.testing.expectEqual(@as(usize, 3932160 + 1536), pr.router_layer);
    try std.testing.expectEqual(p0.weights + 12 * pr.router_layer, pr.weights);
    try std.testing.expectEqual(p0.region, pr.region);
}
