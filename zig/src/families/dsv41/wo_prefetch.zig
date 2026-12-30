const std = @import("std");
const weights = @import("weights.zig");

fn linearBytes(l: weights.Linear) [2]u64 {
    if (l.dense != 0) return .{ l.dense, @as(u64, l.k) * l.n * 2 };
    return .{ l.words, @as(u64, l.k) * l.n * l.k2 / 16 };
}

fn hcFnBytes(c: anytype) u64 {
    return 24 * @as(u64, c.hc) * c.hidden * 4;
}

/// wo_b prefetch ranges: ffn mix, router, and shared expert (Layer.shared w1/w3/w2 when present, else grouped).
pub fn ranges(lay: weights.Layer, c: anytype, gate: ?[2]u64, up: ?[2]u64, down: ?[2]u64) [5][2]u64 {
    const shared_gate = if (lay.shared) |sf| linearBytes(sf.w1) else lay.experts.shared_gate;
    const shared_up = if (lay.shared) |sf| linearBytes(sf.w3) else lay.experts.shared_up;
    const shared_down = if (lay.shared) |sf| linearBytes(sf.w2) else lay.experts.shared_down;
    return .{
        .{ lay.hc_ffn[0], hcFnBytes(c) },
        .{ lay.gate_w, @as(u64, c.experts) * c.hidden * 2 },
        gate orelse shared_gate,
        up orelse shared_up,
        down orelse shared_down,
    };
}

test "the wo_b prefetch reads a shared-alone layer's own w1/w3/w2, and the grouped experts' shared trellises otherwise" {
    const c = .{ .hc = 4, .hidden = 128, .experts = 8 };
    const exl3_w1 = weights.Linear{ .words = 0x4100, .suh = 0, .svh = 0, .k = 128, .n = 64, .k2 = 6 };
    const exl3_w3 = weights.Linear{ .words = 0x4200, .suh = 0, .svh = 0, .k = 128, .n = 64, .k2 = 4 };
    const dense_w2 = weights.Linear{ .words = 0, .suh = 0, .svh = 0, .k = 64, .n = 128, .k2 = 0, .dense = 0x4300 };
    // grouped-expert layer: no Layer.shared
    var lay = std.mem.zeroes(weights.Layer);
    lay.hc_ffn = .{ 0x1000, 0, 0 };
    lay.gate_w = 0x2000;
    lay.experts.shared_gate = .{ 0x3000, 0x100 };
    lay.experts.shared_up = .{ 0x3100, 0x100 };
    lay.experts.shared_down = .{ 0x3200, 0x100 };
    const r = ranges(lay, c, null, null, null);
    try std.testing.expectEqualSlices(u64, &r[0], &.{ 0x1000, 24 * 4 * 128 * 4 });
    try std.testing.expectEqualSlices(u64, &r[1], &.{ 0x2000, 8 * 128 * 2 });
    try std.testing.expectEqualSlices(u64, &r[2], &.{ 0x3000, 0x100 });
    try std.testing.expectEqualSlices(u64, &r[3], &.{ 0x3100, 0x100 });
    try std.testing.expectEqualSlices(u64, &r[4], &.{ 0x3200, 0x100 });
    // shared-alone layer: Layer.shared set (grouped trellises zeroed as in weights.zig)
    lay.experts.shared_gate = .{ 0, 0 };
    lay.experts.shared_up = .{ 0, 0 };
    lay.experts.shared_down = .{ 0, 0 };
    lay.shared = .{ .w1 = exl3_w1, .w3 = exl3_w3, .w2 = dense_w2 };
    const r2 = ranges(lay, c, null, null, null);
    try std.testing.expectEqualSlices(u64, &r2[2], &.{ 0x4100, 128 * 64 * 6 / 16 });
    try std.testing.expectEqualSlices(u64, &r2[3], &.{ 0x4200, 128 * 64 * 4 / 16 });
    try std.testing.expectEqualSlices(u64, &r2[4], &.{ 0x4300, 64 * 128 * 2 });
    const r3 = ranges(lay, c, .{ 0x5000, 0x100 }, .{ 0x5100, 0x100 }, .{ 0x5200, 0x100 });
    try std.testing.expectEqualSlices(u64, &r3[2], &.{ 0x5000, 0x100 });
    try std.testing.expectEqualSlices(u64, &r3[3], &.{ 0x5100, 0x100 });
    try std.testing.expectEqualSlices(u64, &r3[4], &.{ 0x5200, 0x100 });
}
