//! A chunk on the card when a disk, a thread or a GPU stream has stopped: the pair ends within its limits. No GPU work.
const std = @import("std");
const gpu = @import("gpu");
const fill_test = @import("fill_test.zig");
const lanes = @import("../lanes.zig");
const pair_exit = @import("../pair_exit.zig");
const prompt = @import("../prompt.zig");
const Config = @import("../config.zig").Config;
const Rec = fill_test.Rec;
const Rig = fill_test.Rig;
const t = std.testing;
const gpa = std.heap.c_allocator;

/// An Engram read that never ends; after 6 s it does, so that a wait without a limit fails a test and does not hang it.
const Read = struct {
    var over: std.atomic.Value(bool) = .init(false);
    var began: i96 = 0;
    var from: usize = 0; // ring: the reads of rows before it go through

    fn now() i96 {
        return std.Io.Timestamp.now(t.io, .awake).nanoseconds;
    }
    fn begin() void {
        over.store(false, .release);
        began = now();
    }
    fn run() void {
        while (!over.load(.acquire) and now() - began < 6 * std.time.ns_per_s) std.Thread.yield() catch {};
    }
    fn ring(ctx: *anyopaque, c: *const Config, seq: []const i32, start: usize, n: usize, j: usize, out: []u16) anyerror!void {
        if (start >= from) run();
        return prompt.engramPrefetchRead(ctx, c, seq, start, n, j, out);
    }

    /// After a failed chunk: the engine comes past Lanes.closeFill to the pair's end, in time.
    fn ends(x: *Rig) !void {
        const failed = x.r.m.contextFailed();
        x.r.m.joinAhead();
        const took = now() - began;
        over.store(true, .release);
        if (x.j.feed.thread) |th| th.join();
        x.j.feed.thread = null;
        x.r.j.side.hung = false;
        try t.expect(took < 4 * std.time.ns_per_s);
        try t.expect(failed and x.r.j.side.mem.failed());
    }
};

/// No thread can be made: no memory for a stack, and those that ended threads left are taken.
const Starve = struct {
    var had: std.c.rlimit = undefined;
    var taken: [16]std.Thread = undefined;
    var n: usize = 0;
    var over: std.atomic.Value(bool) = .init(false);

    fn begin() void {
        over.store(false, .release);
        n = 0;
        if (std.c.getrlimit(.AS, &had) != 0) @panic("getrlimit");
        const none: std.c.rlimit = .{ .cur = 1 << 20, .max = had.max };
        if (std.c.setrlimit(.AS, &none) != 0) @panic("setrlimit");
        while (n < taken.len) : (n += 1) taken[n] = std.Thread.spawn(.{}, hold, .{}) catch return;
    }
    fn hold() void {
        while (!over.load(.acquire)) std.Thread.yield() catch {};
    }
    fn end() void {
        _ = std.c.setrlimit(.AS, &had);
        over.store(true, .release);
        for (taken[0..n]) |th| th.join();
    }
};

test "a chunk whose own Engram read never ends comes to the pair's end, with the ring too" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const level = t.log_level;
    t.log_level = .err;
    defer t.log_level = level;
    for ([_]u32{ 0, 1 }) |rank| for ([_]bool{ false, true }) |ring| {
        errdefer std.debug.print("rank {d} ring {}\n", .{ rank, ring });
        var x: Rig = undefined;
        try x.init(rank, ring);
        defer x.deinit();
        const eh = &x.r.m.eh.?;
        Read.begin();
        Read.from = 0;
        eh.ahead_start = 0;
        eh.ahead_n = 2048;
        if (ring) try x.ring.ensureStarted(eh, &x.r.m.cfg, Read.ring, x.seq, 0, 2048) else x.r.m.ahead = try std.Thread.spawn(.{}, Read.run, .{});
        Rec.fail = .{ .what = .take };
        // the card and the link end by the fault, before their rows came
        try t.expectError(error.CollectiveFailed, x.chunk(0, 2048, 1 << 20));
        const left = x.j.feed.thread != null;
        try Read.ends(&x);
        try t.expect(left);
    };
}

test "a read ahead for the next chunk that never ends does not hold a failed chunk either" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const level = t.log_level;
    t.log_level = .err;
    defer t.log_level = level;
    for ([_]u32{ 0, 1 }) |rank| for (0..3) |k| {
        errdefer std.debug.print("rank {d} case {d}\n", .{ rank, k });
        var x: Rig = undefined;
        try x.init(rank, k == 1);
        defer x.deinit();
        Read.begin();
        Read.from = 2048;
        if (k == 1) {
            // the ring: this chunk's rows came, the next one's do not
            try x.ring.ensureStarted(&x.r.m.eh.?, &x.r.m.cfg, Read.ring, x.seq, 0, 2048);
            Rec.fail = .{ .what = .mirror };
        } else {
            // the thread the chunk before started: this one fails before its Feed took it over
            x.r.m.ahead = try std.Thread.spawn(.{}, Read.run, .{});
            Rec.fail = .{ .what = if (k == 0) .link_begin else .lend };
        }
        if (x.chunk(0, 2048, 1 << 20)) |_| return error.NoFault else |_| {}
        if (k == 2) x.r.j.side.mem.fail(.host, .{ .why = .driver }); // (state.lend's own)
        try Read.ends(&x);
    };
}

test "a chunk whose Feed gets no thread fails at once: its reads never run on the engine's thread" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const level = t.log_level;
    t.log_level = .err;
    defer t.log_level = level;
    for ([_]u32{ 0, 1 }) |rank| {
        errdefer std.debug.print("rank {d}\n", .{rank});
        var x: Rig = undefined;
        try x.init(rank, false);
        defer x.deinit();
        try Rec.got.ensureTotalCapacity(gpa, 4096);
        Read.begin();
        x.r.m.eh.?.ahead_start = 0;
        x.r.m.eh.?.ahead_n = 2048;
        x.r.m.ahead = try std.Thread.spawn(.{}, Read.run, .{});
        Rec.begun = Starve.begin;
        const got = x.chunk(0, 2048, 1 << 20);
        Rec.begun = null;
        Starve.end();
        try t.expectError(error.CollectiveFailed, got);
        for (Rec.got.items) |e| try t.expect(e.what != .take);
        try Read.ends(&x);
    }
}

/// c_allocator, which notes a block that goes while `ids`, what a reader left behind reads, lies in it.
const Kept = struct {
    var ids: []const i32 = &.{};
    var gone = false;
    var idle: std.atomic.Value(bool) = .init(false); // the reader is past its last look at them
    var fatal = false; // in a forked child: 92
    const ally: std.mem.Allocator = .{ .ptr = undefined, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };

    fn look(b: []const u8) void {
        if (ids.len == 0 or @intFromPtr(b.ptr) > @intFromPtr(ids.ptr) or @intFromPtr(ids.ptr) >= @intFromPtr(b.ptr) + b.len) return;
        if (idle.load(.acquire)) return;
        gone = true;
        if (fatal) std.c._exit(92);
    }
    fn alloc(_: *anyopaque, n: usize, al: std.mem.Alignment, ra: usize) ?[*]u8 {
        return gpa.rawAlloc(n, al, ra);
    }
    fn resize(_: *anyopaque, b: []u8, al: std.mem.Alignment, n: usize, ra: usize) bool {
        look(b);
        return gpa.rawResize(b, al, n, ra);
    }
    fn remap(_: *anyopaque, b: []u8, al: std.mem.Alignment, n: usize, ra: usize) ?[*]u8 {
        look(b);
        return gpa.rawRemap(b, al, n, ra);
    }
    fn free(_: *anyopaque, b: []u8, al: std.mem.Alignment, ra: usize) void {
        look(b);
        gpa.rawFree(b, al, ra);
    }
};

/// Rank 1's loop on a socket, a prompt of 4,096 ids begun.
const Follower = struct {
    x: Rig,
    sv: [2]std.c.fd_t,
    w: lanes.Wire = .{},

    fn init(f: *Follower, ring: bool) !void {
        f.w = .{};
        try f.x.init(1, ring);
        if (std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &f.sv) != 0) return error.NoSocket;
        const m = &f.x.r.m;
        m.world = 2;
        m.fan = .{};
        m.fan.links[0] = .{ .fd = f.sv[1] };
        m.pool_cap = 1 << 20;
        Kept.ids = &.{};
        Kept.gone = false;
        Kept.idle = .init(false);
        const w = &f.w;
        try w.begin(gpa, .fill_begin, 0);
        try w.int(gpa, u32, 2);
        try w.int(gpa, u64, 4096);
        try w.int(gpa, u8, 0);
        try w.ids(gpa, f.x.seq[0..4096]);
        try w.int(gpa, u32, 0); // no pictures
        try f.send();
    }
    fn send(f: *Follower) !void {
        const to: @TypeOf(f.x.r.m.fan.links[0].?) = .{ .fd = f.sv[0] };
        try to.send(f.w.buf.items);
    }
    fn deinit(f: *Follower) void {
        for (f.sv) |fd| _ = std.c.close(fd);
        f.w.deinit(gpa);
        f.x.deinit();
    }
};

test "rank 1's loop ends with a reader left behind: the prompt's ids it reads are not freed" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const level = t.log_level;
    t.log_level = .err;
    defer t.log_level = level;
    var f: Follower = undefined;
    try f.init(false);
    defer f.deinit();
    const w = &f.w;
    try w.begin(gpa, .fill_card, 1);
    try w.int(gpa, u64, 0);
    try w.int(gpa, u32, 2048);
    try w.int(gpa, u64, 1 << 20);
    try w.int(gpa, u8, 0);
    try w.int(gpa, u8, 0);
    try f.send();
    Read.begin();
    Rec.fail = .{ .what = .link_begin };
    Rec.begun = struct {
        fn ahead() void { // the read ahead that the chunk before began
            const r = &Rec.rig.r.m;
            Kept.ids = r.fill_seq;
            r.ahead = std.Thread.spawn(.{}, Read.run, .{}) catch null;
        }
    }.ahead;
    defer Rec.begun = null;
    const got = lanes.follow(Kept.ally, &f.x.r.m);
    const gone = Kept.gone;
    const seen = Kept.ids.len;
    try Read.ends(&f.x);
    try t.expectError(error.CollectiveFailed, got);
    try t.expect(seen == 4096 and !gone);
}

/// Rank 0 goes while rank 1 reads the next chunk's rows ahead, as after a good chunk; the reader then uses the ids.
const Leaves = struct {
    var sum: i64 = 0;
    var held_ms: u32 = 0;
    var reads: std.atomic.Value(bool) = .init(false);

    fn use(seq: []const i32) void {
        reads.store(true, .release);
        const ts: std.c.timespec = .{ .sec = held_ms / 1000, .nsec = held_ms % 1000 * std.time.ns_per_ms };
        _ = std.c.nanosleep(&ts, null);
        var n: i64 = 0;
        for (seq) |id| n += id;
        sum = n;
        Kept.idle.store(true, .release);
    }
    fn ring(_: *anyopaque, _: *const Config, seq: []const i32, _: usize, _: usize, _: usize, _: []u16) anyerror!void {
        use(seq);
    }
    fn go(f: *Follower, on_ring: bool) void {
        const m = &f.x.r.m;
        const seq: *const volatile []const i32 = &m.fill_seq;
        while (seq.len != 4096) std.Thread.yield() catch {};
        _ = std.c.nanosleep(&.{ .sec = 0, .nsec = 50 * std.time.ns_per_ms }, null); // (the loop waits for a frame now)
        Kept.ids = m.fill_seq;
        reads.store(false, .release);
        if (on_ring) f.x.ring.ensureStarted(&m.eh.?, &m.cfg, ring, m.fill_seq, 2048, 2048) catch @panic("ring") else m.ahead = std.Thread.spawn(.{}, use, .{m.fill_seq}) catch @panic("thread");
        while (!reads.load(.acquire)) std.Thread.yield() catch {};
        _ = std.c.shutdown(f.sv[0], std.c.SHUT.RDWR);
    }
    fn follow(f: *Follower, on_ring: bool) !void {
        const th = try std.Thread.spawn(.{}, go, .{ f, on_ring });
        defer th.join();
        return lanes.follow(Kept.ally, &f.x.r.m);
    }

    /// The same with a read that never ends.
    fn Never(comptime on_ring: bool) type {
        return struct {
            fn child() noreturn {
                var f: Follower = undefined;
                f.init(on_ring) catch std.c._exit(90);
                @import("../engram_prefetch.zig").read_limit_ns = 300 * std.time.ns_per_ms;
                held_ms = 60_000;
                Kept.fatal = true;
                follow(&f, on_ring) catch {};
                std.c._exit(93); // (it came back, all freed)
            }
        };
    }
};

test "rank 0 leaves while rank 1 reads ahead: the ids stay until the reader has ended, or the process ends" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const level = t.log_level;
    t.log_level = .err;
    defer t.log_level = level;
    inline for (.{ false, true }) |ring| {
        errdefer std.debug.print("ring {}\n", .{ring});
        try t.expectEqual(@as(?u8, pair_exit.code), try pair_exit.statusUnderHeldFini(Leaves.Never(ring).child, 5000));
        var f: Follower = undefined;
        try f.init(ring);
        defer f.deinit();
        Leaves.held_ms = 300;
        Leaves.sum = 0;
        try t.expectError(error.PeerDown, Leaves.follow(&f, ring));
        var want: i64 = 0;
        for (f.x.seq[0..4096]) |id| want += id;
        try t.expect(!Kept.gone);
        try t.expectEqual(want, Leaves.sum);
    }
}

/// Rank 0 with a reader left behind, in the half second before the process ends: the next prompt, or the host's stop.
fn After(comptime what: enum { prompt, stop, close }) type {
    return struct {
        fn child() noreturn {
            var x: Rig = undefined;
            x.init(0, false) catch std.c._exit(90);
            var ln: lanes.Lanes = .{ .gpa = Kept.ally, .m = &x.r.m, .peer = null };
            ln.seqs[0].appendSlice(Kept.ally, x.seq[0..64]) catch std.c._exit(90);
            Kept.ids = ln.seqs[0].items;
            Kept.gone = false;
            Kept.idle = .init(false);
            x.r.m.streams = 1;
            x.r.m.context_cap = 1 << 18;
            x.r.m.pool_cap = 1 << 18;
            x.r.j.side.hung = true;
            switch (what) {
                .prompt => {
                    var s = @import("lanes").Stream.init(gpa, .{ .id = "x", .prompt = &@as([4096]u32, @splat(5)), .max_new = 20 }) catch std.c._exit(90);
                    const b = ln.backend();
                    if (b.vtable.prefill(b.ptr, &s)) |_| std.c._exit(91) else |_| {}
                    std.c._exit(if (!Kept.gone and std.mem.eql(i32, Kept.ids, x.seq[0..64])) 0 else 92);
                },
                .stop => ln.deinit(),
                .close => x.r.m.close(),
            }
            std.c._exit(93); // (it came back, all freed)
        }
    };
}

test "rank 0 with a reader left behind takes no prompt, and a stop frees nothing: the process ends as a failed pair's" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    try t.expectEqual(@as(?u8, 0), try pair_exit.statusUnderHeldFini(After(.prompt).child, 10_000));
    try t.expectEqual(@as(?u8, pair_exit.code), try pair_exit.statusUnderHeldFini(After(.stop).child, 10_000));
    try t.expectEqual(@as(?u8, pair_exit.code), try pair_exit.statusUnderHeldFini(After(.close).child, 10_000));
}
