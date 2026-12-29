const std = @import("std");
const loop_resident = @import("loop_resident.zig");

/// Graph key mode byte for stretch `[li, end)`: prelude stretches share stock graphs; core and coda stretches split.
pub fn loopGraphMode(loop: ?*const loop_resident.Loop, end: usize) u8 {
    return if (loop) |lp| (if (end > lp.core[0]) @as(u8, 0x80) else 0) else 0;
}

test "loopGraphMode separates both core and coda-only stretches from stock graphs" {
    const lp: loop_resident.Loop = .{ .mode = .r5a, .core = .{ 24, 36 }, .coda = .{ 36, 40 }, .scale = 2.0, .digest = 0, .k = undefined };
    // Prelude stretch [0, 14) shares stock graph key
    try std.testing.expectEqual(@as(u8, 0), loopGraphMode(&lp, 14));
    try std.testing.expectEqual(@as(u8, 0), loopGraphMode(&lp, 24));
    // Core-containing stretch [14, 40) and coda-only stretch [36, 40) both get distinct loop graph key 0x80
    try std.testing.expectEqual(@as(u8, 0x80), loopGraphMode(&lp, 36));
    try std.testing.expectEqual(@as(u8, 0x80), loopGraphMode(&lp, 40));
    try std.testing.expectEqual(@as(u8, 0), loopGraphMode(null, 40));
}

test {
    std.testing.refAllDecls(@This());
}
