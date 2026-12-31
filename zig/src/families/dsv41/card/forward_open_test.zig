//! What a start with the card reads, refuses and says to the other rank.
const std = @import("std");
const gpu = @import("gpu");
const api = @import("api.zig");
const fill = @import("fill_api.zig");
const forward = @import("forward.zig");
const prompt = @import("../prompt.zig");
const model = @import("../model.zig");
const link = @import("../link.zig");
const Model = model.Model;
const t = std.testing;

test "while the ranks open, a rank whose peer ends hears it at once; a frame of another length is refused" {
    var sv: [2]std.c.fd_t = undefined;
    try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &sv));
    const a: link.Link = .{ .fd = sv[0] };
    const b: link.Link = .{ .fd = sv[1] };
    var out: [9]u8 = undefined;
    try a.send("card open");
    try forward.peerFrame(b, &out, "a test", 1);
    try t.expectEqualStrings("card open", &out);
    try a.send("card");
    try t.expectError(error.Mismatch, forward.peerFrame(b, &out, "a test", 1));
    try t.expectEqual(4, std.c.recv(b.fd, &out, out.len, 0)); // (its bytes)
    // a length, or a length and some bytes, and then nothing
    for ([_][]const u8{ &.{ 9, 0 }, &.{ 9, 0, 0, 0, 'c', 'a' } }) |part| {
        try t.expectEqual(@as(isize, @intCast(part.len)), std.c.send(a.fd, part.ptr, part.len, 0));
        const t0 = std.Io.Timestamp.now(t.io, .awake);
        try t.expectError(error.Timeout, forward.peerFrame(b, &out, "a test", 1));
        try t.expect(@divTrunc(t0.durationTo(std.Io.Timestamp.now(t.io, .awake)).nanoseconds, std.time.ns_per_ms) < 5000);
    }
    _ = std.c.close(sv[0]);
    try t.expectError(error.PeerDown, forward.peerFrame(b, &out, "a test", 1));
    _ = std.c.close(sv[1]);
}

const c_env = struct {
    extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
    extern "c" fn unsetenv(name: [*:0]const u8) c_int;
};

test "a rank that waits for the other to open waits longer than a card's start may take" {
    for ([_]u64{ 1, 20, 600 }) |s| try t.expect(forward.openWaitS(s * std.time.ns_per_s) > api.card_start_s + 2 * s);
}

test "TF_DS_CARD_PREFILL: off by default, needs the card, and is in the plan of both ranks" {
    const names = [_][*:0]const u8{ "TF_DS_CARD", "TF_DS_CARD_PREFILL" };
    defer for (names) |n| {
        _ = c_env.unsetenv(n);
    };
    var pb: [40]u8 = undefined;
    for ([_]struct { [*:0]const u8, [*:0]const u8, ?[]const u8 }{
        .{ "0", "0", "" },
        .{ "0", "1", null },
        .{ "", "1", null },
        .{ "1", "", " card=1 card_port=29652" },
        .{ "1", "0", " card=1 card_port=29652" },
        .{ "1", "1", " card=1 card_port=29652 card_prefill=1" },
        .{ "1", "2", null },
    }) |x| {
        for (names, [_][*:0]const u8{ x[0], x[1] }) |n, v| _ = c_env.setenv(n, v, 1);
        const got = forward.settings(29620);
        if (x[2]) |want| try t.expectEqualStrings(want, forward.Settings.plan(try got, &pb)) else try t.expectError(error.BadSetting, got);
    }
}

test "TF_DS_CARD: off reads nothing else and says nothing in the plan; on takes the start scripts' names" {
    const names = [_][*:0]const u8{ "TF_DS_CARD", "TF_DS_CARD_PORT", "TF_DS_CARD_SEND_CPU", "TF_DS_CARD_RECV_CPU", "TF_DS_CARD_SEND_CPU2", "TF_DS_CARD_RECV_CPU2", "TF_DS_CARD_LIB", "TF_DS_CARD_WEIGHTS" };
    defer for (names) |n| {
        _ = c_env.unsetenv(n);
    };
    _ = c_env.setenv("TF_DS_CARD_PORT", "nonsense", 1);
    for ([_]?[*:0]const u8{ null, "", "0" }) |v| {
        if (v) |x| _ = c_env.setenv("TF_DS_CARD", x, 1);
        try t.expectEqual(null, try forward.settings(29620));
    }
    var pb: [40]u8 = undefined;
    try t.expectEqualStrings("", forward.Settings.plan(null, &pb));
    _ = c_env.setenv("TF_DS_CARD", "yes", 1);
    try t.expectError(error.BadSetting, forward.settings(29620));
    _ = c_env.setenv("TF_DS_CARD", "1", 1);
    try t.expectError(error.BadSetting, forward.settings(29620)); // (the port)
    _ = c_env.unsetenv("TF_DS_CARD_PORT");
    const plain = (try forward.settings(29620)).?;
    try t.expect(plain.port == 29652 and plain.send_cpu == 2 and plain.recv_cpu == 3 and plain.send_cpu2 == 4 and plain.recv_cpu2 == 5 and plain.lib == null and plain.weights == null);
    try t.expectEqualStrings(" card=1 card_port=29652", forward.Settings.plan(plain, &pb));
    try t.expectEqual(65535, (try forward.settings(65510)).?.port); // (no room, which conflicts refuses; not a low port)
    for (names[1..], [_][*:0]const u8{ "30000", "22", "23", "20", "21", "/x/libcuda.so.1", "/x/card.bin" }) |n, v| _ = c_env.setenv(n, v, 1);
    const all = (try forward.settings(29620)).?;
    try t.expect(all.port == 30000 and all.send_cpu == 22 and all.recv_cpu == 23 and all.send_cpu2 == 20 and all.recv_cpu2 == 21);
    try t.expect(std.mem.eql(u8, all.lib.?, "/x/libcuda.so.1") and std.mem.eql(u8, all.weights.?, "/x/card.bin"));
}

test "the checkpoint's Engram layers must be the slab's, in its order" {
    try forward.engramOrder(&[_]u16{ 1, 14 });
    for ([_][]const u16{ &.{ 14, 1 }, &.{1}, &.{}, &.{ 1, 14, 20 } }) |ids| try t.expectError(error.BadSetting, forward.engramOrder(ids));
}

fn noCard(_: std.mem.Allocator, _: std.Io, _: api.Slab, _: *const api.CardOptions) anyerror!api.Card {
    return error.NoCard;
}
fn noLink(_: std.mem.Allocator, _: std.Io, _: api.Slab, _: *const api.LinkOptions) anyerror!api.Link {
    return error.NoCard;
}

fn noFillCard(_: std.mem.Allocator, _: std.Io, _: api.Card, _: fill.Fill) anyerror!fill.Card {
    return error.NoCard;
}
fn noFillLink(_: api.Link, _: fill.Fill) anyerror!fill.Link {
    return error.NoCard;
}

test "a start with the card on is refused beside whatever needs the iGPUs' own rounds, and nothing is with it off" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const floor = prompt.replay_floor;
    defer prompt.replay_floor = floor;
    prompt.replay_floor = true;
    var m: Model = undefined;
    m.loop = .{};
    m.loop_host = null;
    m.loop_resident = null;
    m.loop_k = null;
    m.head_argmax = .on;
    inline for (.{ "tile_select", "round_index", "dense_fuse" }) |n| @field(m, n) = .off;
    m.window_dir = null;
    m.context_cap = 2_097_152;
    m.card_set = .{ .port = 1, .send_cpu = 2, .recv_cpu = 3, .send_cpu2 = 4, .recv_cpu2 = 5, .lib = "/l", .weights = "/w" };
    const good: model.Options = .{ .model_dir = "", .cache_dir = "", .kit_dir = "", .rank = 0, .world = 2, .master = @splat(0), .port = 1, .engram_dir = "/e", .round_rows = 16, .streams = 16, .open_card = noCard, .open_link = noLink };
    try forward.conflicts(&m, &good);
    const Bad = struct {
        fn is(x: *const Model, o: model.Options) !void {
            try t.expectError(error.BadSetting, forward.conflicts(x, &o));
        }
    };
    inline for (.{ .{ "world", 4 }, .{ "round_rows", 17 }, .{ "streams", 17 }, .{ "open_card", null }, .{ "open_link", null }, .{ "engram_dir", null }, .{ "phase_timer", true }, .{ "pool", 8193 }, .{ "pool", 0 } }) |x| {
        var o = good;
        @field(o, x[0]) = x[1];
        try Bad.is(&m, o);
        o.rank = 1;
        if (comptime std.mem.eql(u8, x[0], "open_card")) try forward.conflicts(&m, &o) else try Bad.is(&m, o);
    }
    m.context_cap += 1;
    try Bad.is(&m, good);
    m.context_cap -= 1;
    for ([_]u16{ 0, 1, 65532, 65533, 65535 }) |p| {
        m.card_set.?.port = p;
        if (p == 1 or p == 65532) try forward.conflicts(&m, &good) else try Bad.is(&m, good);
    }
    m.card_set.?.port = 1;
    var second = good; // rank 1 has no card and needs neither its library nor its weights
    second.rank = 1;
    second.open_card = null;
    try forward.conflicts(&m, &second);
    inline for (.{ "head_argmax", "tile_select", "round_index", "dense_fuse" }) |n| {
        const was = @field(m, n);
        @field(m, n) = .check;
        try Bad.is(&m, good);
        @field(m, n) = was;
    }
    m.window_dir = "/w";
    try Bad.is(&m, good);
    m.window_dir = null;
    _ = c_env.setenv("TF_DS_EDIT", "/edit", 1);
    try Bad.is(&m, good);
    _ = c_env.unsetenv("TF_DS_EDIT");
    inline for (.{ "lib", "weights" }) |n| {
        const was = @field(m.card_set.?, n);
        @field(m.card_set.?, n) = null;
        try Bad.is(&m, good);
        try forward.conflicts(&m, &second); // (rank 0's alone)
        @field(m.card_set.?, n) = was;
    }
    // prompt chunks on the card have a list of their own, which is not read without them
    m.index_rows = .check;
    m.prefill_chunk = 4096;
    try forward.conflicts(&m, &good);
    m.card_set.?.prefill = true;
    try Bad.is(&m, good);
    m.index_rows = .off;
    try Bad.is(&m, good);
    m.prefill_chunk = 2048;
    try Bad.is(&m, good); // (a build without them)
    var both = good;
    both.open_fill_card = noFillCard;
    both.open_fill_link = noFillLink;
    try forward.conflicts(&m, &both);
    try Bad.is(&m, second);
    second.open_fill_link = noFillLink;
    try forward.conflicts(&m, &second);
    m.card_set.?.prefill = false;
    prompt.replay_floor = false;
    try Bad.is(&m, good);
    m.card_set = null; // off: the same settings are nobody's business
    try forward.conflicts(&m, &good);
}
