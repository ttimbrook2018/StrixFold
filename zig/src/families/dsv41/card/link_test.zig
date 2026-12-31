//! link_core.zig over loopback, with CPU threads as the GPUs and a relay on each cable that cuts, stalls or flips.
const std = @import("std");
const slab = @import("slab.zig");
const core = @import("link_core.zig");
const play = @import("link_play.zig");
const rig = @import("link_rig.zig");
const Core = core.Core;
const Rank = rig.Rank;
const Relay = rig.Relay;
const ports = rig.ports;
const pair = rig.pair;
const through = rig.through;
const show = rig.show;
const quiet = rig.quiet;
const home = rig.home;
const ms = rig.ms;
const c = std.c;
const t = std.testing;

test "2,000 rounds of random shapes over the epoch's wrap, and states between them, byte for byte, on two cables; 500 on one" {
    for ([_]usize{ 2, 1 }, [_]usize{ 2000, 500 }) |cables, rounds| {
        const port = ports();
        var a: Rank = .{ .rank = 0, .port = port, .cables = cables, .epoch = 0xffffffff - 400, .rounds = rounds, .seed = 11 };
        var b = a;
        b.rank = 1;
        try pair(&a, &b);
        try a.result;
        try b.result;
    }
}

test "over the rewrite of all flags at a multiple of 2^30" {
    const port = ports();
    var a: Rank = .{ .rank = 0, .port = port, .epoch = (1 << 30) - 20, .rounds = 40, .seed = 12 };
    var b = a;
    b.rank = 1;
    try pair(&a, &b);
    try a.result;
    try b.result;
}

test "messages in pieces, with pauses, on one cable, either of two, or both" {
    const Case = struct { piece: [2]usize, cables: usize, rounds: usize };
    for ([_]Case{
        .{ .piece = .{ 40, 0 }, .cables = 1, .rounds = 1 },
        .{ .piece = .{ 1500, 0 }, .cables = 1, .rounds = 10 },
        .{ .piece = .{ 40, 65536 }, .cables = 2, .rounds = 1 },
        .{ .piece = .{ 1500, 65536 }, .cables = 2, .rounds = 10 },
        .{ .piece = .{ 65536, 1500 }, .cables = 2, .rounds = 10 },
        .{ .piece = .{ 9000, 9000 }, .cables = 2, .rounds = 40 },
    }) |x| {
        var a: Rank = .{ .rank = 0, .port = ports(), .rounds = x.rounds, .seed = x.piece[0] };
        var b: Rank = .{ .rank = 1, .port = ports(), .rounds = x.rounds, .seed = x.piece[0] };
        if (x.piece[0] == 40) { // (headers in several pieces; one round without states)
            a.job = small;
            b.job = small;
        }
        var relays: [2]Relay = undefined;
        for (&relays, x.piece) |*r, p| r.* = .{ .piece = p, .pauses = p > 40 and p < 65536 };
        try through(relays[0..x.cables], &a, &b);
        try a.result;
        try b.result;
    }
}

fn small(r: *Rank, l: *Core, mem: slab.Slab) !void {
    return play.round(r.rank, .{ .mem = mem, .link = l }, &play.desc(1, 3, true), .{});
}

fn few(r: *Rank, l: *Core, mem: slab.Slab) !void {
    for (1..4) |e| try play.round(r.rank, .{ .mem = mem, .link = l }, &play.desc(@intCast(e), 4, true), .{});
}

/// Bytes on cable k's socket of one way before message i of few()'s first round, the opening's included.
fn before(way: u1, k: usize, i: usize) u64 {
    const d = play.desc(1, 4, true);
    var n: u64 = @sizeOf(core.Hello) + if (k == 0) @as(u64, @sizeOf(core.Accepted)) else 0;
    for (0..i) |j| {
        const m = (if (way == 0) slab.toRank1(&d, j) else slab.toRank0(&d, j)) orelse break;
        const h = core.half(m.len(), 2, k);
        n += @sizeOf(slab.Wire) + h.hi - h.lo;
    }
    return n;
}

test "either cable's connection that ends anywhere ends both ranks at once" {
    const level = quiet();
    defer t.log_level = level;
    var prng = std.Random.DefaultPrng.init(3);
    for (0..40) |k| {
        const way: u1 = @intCast(k % 2);
        const cable = k / 2 % 2;
        const hello = before(way, cable, 0);
        // (not the third round's last taps: nobody waits for anything after them)
        const at = if (k < 4) k * 1000 else hello + prng.random().uintLessThan(u64, 2 * (before(way, cable, 1000) - hello));
        var a: Rank = .{ .rank = 0, .port = ports(), .job = few };
        var b: Rank = .{ .rank = 1, .port = ports(), .job = few };
        var relays: [2]Relay = .{ .{}, .{} };
        relays[cable] = .{ .act = .cut, .way = way, .at = at };
        try through(&relays, &a, &b);
        errdefer show(k, &a, &b, relays[cable].acted_at);
        try t.expect(relays[cable].acted);
        for ([_]*Rank{ &a, &b }) |r| {
            try t.expectEqual(k >= 4, r.opened);
            if (k < 4) {
                try t.expect(if (r.result) |_| false else |_| true);
                continue;
            }
            try t.expectError(error.PeerLost, r.result);
            try t.expectEqual(slab.Why.peer, r.fault.?.why);
            try t.expect(r.ended_at -| relays[cable].acted_at < 1000 * ms and r.close_ns < 1000 * ms);
        }
    }
}

test "either cable that falls silent anywhere ends both ranks within the limits" {
    const level = quiet();
    defer t.log_level = level;
    var prng = std.Random.DefaultPrng.init(4);
    for (0..16) |k| {
        const way: u1 = @intCast(k % 2);
        const cable = k / 2 % 2;
        const hello = before(way, cable, 0);
        const at = hello + prng.random().uintLessThan(u64, 2 * (before(way, cable, 1000) - hello));
        var a: Rank = .{ .rank = 0, .port = ports(), .job = few, .wait_ns = 400 * ms, .progress_ns = 400 * ms };
        var b = a;
        b.rank = 1;
        b.port = ports();
        var relays: [2]Relay = .{ .{}, .{} };
        relays[cable] = .{ .act = .stall, .way = way, .at = at };
        try through(&relays, &a, &b);
        errdefer show(k, &a, &b, relays[cable].acted_at);
        try t.expect(relays[cable].acted);
        for ([_]*Rank{ &a, &b }) |r| {
            try t.expect(if (r.result) |_| false else |_| true);
            try t.expect(r.fault.?.why == .timeout or r.fault.?.why == .peer);
            try t.expect(r.ended_at -| relays[cable].acted_at < 1800 * ms and r.close_ns < 1000 * ms);
        }
        try t.expect(a.fault.?.why == .timeout or b.fault.?.why == .timeout);
    }
}

test "a half that does not follow the other is given up after progress_ns, not after a GPU's wait; its flag stays down" {
    const level = quiet();
    defer t.log_level = level;
    for (0..4) |k| {
        const way: u1 = @intCast(k % 2);
        const cable = k / 2;
        const i = 5 + @as(usize, way); // B of layer 2 (rank 1's first message is Engram's)
        const Watch = struct {
            var up: bool = false;
            fn job(r: *Rank, l: *Core, mem: slab.Slab) !void {
                defer if (r.seed == 1) {
                    up = mem.isUp(slab.flagAt(if (r.rank == 1) .pub_x else .r1, 1, 2), 1);
                };
                return few(r, l, mem);
            }
        };
        const receiver: u32 = 1 - @as(u32, way);
        var a: Rank = .{ .rank = 0, .port = ports(), .job = Watch.job, .wait_ns = 5000 * ms, .progress_ns = 200 * ms, .seed = @intFromBool(receiver == 0) };
        var b = a;
        b.rank = 1;
        b.port = ports();
        b.seed = @intFromBool(receiver == 1);
        var relays: [2]Relay = .{ .{}, .{} };
        relays[cable] = .{ .act = .hush, .way = way, .at = before(way, cable, i) };
        try through(&relays, &a, &b);
        const r, const s = if (receiver == 0) .{ &a, &b } else .{ &b, &a };
        try t.expectError(error.Timeout, r.result);
        try t.expectEqual(slab.Fault{ .why = .timeout, .at = if (receiver == 1) .pub_x else .r1, .group = 1, .step = 2 }, r.fault.?);
        try t.expect(!Watch.up);
        try t.expectError(error.PeerLost, s.result);
        try t.expect(r.took_ns >= 200 * ms and a.took_ns < 2500 * ms and b.took_ns < 2500 * ms);
    }
}

test "a half that is late by less than progress_ns costs only the time" {
    for (0..4) |k| {
        const way: u1 = @intCast(k % 2);
        const cable = k / 2;
        var a: Rank = .{ .rank = 0, .port = ports(), .job = few };
        var b: Rank = .{ .rank = 1, .port = ports(), .job = few };
        var relays: [2]Relay = .{ .{}, .{} };
        relays[cable] = .{ .act = .late, .way = way, .at = before(way, cable, 7) + 5 * k };
        try through(&relays, &a, &b);
        try t.expect(relays[cable].acted);
        try a.result;
        try b.result;
        try t.expect(a.took_ns >= 300 * ms);
    }
}

test "a header with any byte wrong is a mismatch that names its message, and its flag stays down" {
    const level = quiet();
    defer t.log_level = level;
    for (0..@sizeOf(slab.Wire)) |k| {
        const way: u1 = @intCast(k % 2);
        const i = 5 + @as(usize, way); // B of layer 2 (rank 1's first message is Engram's)
        const cable = k / 2 % 2;
        const Watch = struct {
            var up: bool = false;
            fn job(r: *Rank, l: *Core, mem: slab.Slab) !void {
                defer if (r.seed == 1) {
                    up = mem.isUp(slab.flagAt(if (r.rank == 1) .pub_x else .r1, 1, 2), 1);
                };
                return few(r, l, mem);
            }
        };
        const receiver: u32 = 1 - @as(u32, way);
        var a: Rank = .{ .rank = 0, .port = ports(), .job = Watch.job, .seed = @intFromBool(receiver == 0) };
        var b: Rank = .{ .rank = 1, .port = ports(), .job = Watch.job, .seed = @intFromBool(receiver == 1) };
        var relays: [2]Relay = .{ .{}, .{} };
        relays[cable] = .{ .act = .flip, .way = way, .at = before(way, cable, i) + k };
        try through(&relays, &a, &b);
        const r, const s = if (receiver == 0) .{ &a, &b } else .{ &b, &a };
        try t.expectError(error.Mismatch, r.result);
        try t.expectEqual(slab.Fault{ .why = .mismatch, .at = if (receiver == 1) .pub_x else .r1, .group = 1, .step = 2 }, r.fault.?);
        try t.expect(!Watch.up);
        try t.expectError(error.PeerLost, s.result);
        try t.expect(a.took_ns < 2000 * ms and b.took_ns < 2000 * ms);
    }
}

test "ranks of different builds, settings or limits refuse each other" {
    const level = quiet();
    defer t.log_level = level;
    for (0..6) |k| {
        const port = ports();
        var a: Rank = .{ .rank = 0, .port = port };
        var b: Rank = .{ .rank = 1, .port = port };
        switch (k) {
            0 => b.identity = "build=2 plan=a",
            1 => b.identity = "build=1",
            4 => a.cables = 1,
            5 => b.cables = 1,
            2 => b.wait_ns += 1,
            else => b.progress_ns += 1,
        }
        try pair(&a, &b);
        try t.expectError(error.Mismatch, a.result);
        try t.expectError(error.Mismatch, b.result);
    }
}

test "a hello wrong for one rank only: neither opens" {
    const level = quiet();
    defer t.log_level = level;
    for (0..4) |k| {
        const way: u1 = @intCast(k % 2);
        const cable = k / 2;
        var a: Rank = .{ .rank = 0, .port = ports(), .open_s = 1, .job = few };
        var b: Rank = .{ .rank = 1, .port = ports(), .open_s = 1, .job = few };
        var relays: [2]Relay = .{ .{}, .{} };
        relays[cable] = .{ .act = .flip, .way = way, .at = 20 }; // (in the text)
        try through(&relays, &a, &b);
        try t.expect(relays[cable].acted and !a.opened and !b.opened);
        const refuses, const other = if (way == 0) .{ &b, &a } else .{ &a, &b };
        try t.expectError(error.Mismatch, refuses.result);
        try t.expect(if (other.result) |_| false else |_| true);
        if (cable == 1) try t.expectError(error.PeerLost, other.result);
    }
}

test "open_s is for the whole opening: cable 1's hello late, cable 2's never" {
    const level = quiet();
    defer t.log_level = level;
    var a: Rank = .{ .rank = 0, .port = ports() };
    var b: Rank = .{ .rank = 1, .port = ports(), .open_s = 2 };
    var relays: [2]Relay = .{ .{ .act = .late, .late_ns = 1200 * ms }, .{ .act = .hush } };
    try through(&relays, &a, &b);
    try t.expect(relays[0].acted and relays[1].acted);
    try t.expectError(error.Timeout, b.result);
    try t.expect(b.open_ns >= 2000 * ms and b.open_ns < 3000 * ms);
    try t.expectError(error.PeerLost, a.result);
}

test "a cable that drops the connection's first packet: open_s; and no connection there: accept does not block" {
    const level = quiet();
    defer t.log_level = level;
    var b: Rank = .{ .rank = 1, .port = ports(), .cables = 1, .open_s = 1 };
    var ears: [2]c.fd_t = undefined;
    try core.listen(home, b.port, &ears);
    defer for (ears) |fd| {
        _ = c.close(fd);
    };
    try t.expectEqual(c.E.AGAIN, c.errno(c.accept(ears[0], null, null)));
    try t.expectError(error.PeerNeverLinked, core.accept(ears[0], core.monotonicNs() + 20 * ms));
    // a full queue of connections nobody takes: the kernel drops the next one's packets
    var fill: [4]c.fd_t = undefined;
    const to: c.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, b.port), .addr = @bitCast(home) };
    for (&fill) |*fd| {
        fd.* = c.socket(c.AF.INET, c.SOCK.STREAM | c.SOCK.NONBLOCK, 0);
        _ = c.connect(fd.*, @ptrCast(&to), @sizeOf(c.sockaddr.in));
    }
    defer for (fill) |fd| {
        _ = c.close(fd);
    };
    b.run();
    try t.expectError(error.ConnectFailed, b.result);
    try t.expect(b.open_ns >= 1000 * ms and b.open_ns < 3000 * ms);
}

/// Rank 0 pushes more than the sockets hold; rank 1 reads none of it until rank 0 is done.
const Deaf = struct {
    var done: std.atomic.Value(bool) = .init(false);
    fn job(r: *Rank, l: *Core, _: slab.Slab) !void {
        if (r.rank == 0) {
            defer done.store(true, .release);
            const big = try std.heap.page_allocator.alloc(u8, 64 << 20);
            defer std.heap.page_allocator.free(big);
            @memset(big, 1);
            return l.push(.{ .kind = .state }, big);
        }
        const t0 = core.monotonicNs();
        while (!done.load(.acquire) and core.monotonicNs() - t0 < 10_000 * ms) core.sleepNs(ms);
    }
};

test "a message begun that the peer stops reading: progress_ns, not a GPU's wait too" {
    const level = quiet();
    defer t.log_level = level;
    const port = ports();
    var a: Rank = .{ .rank = 0, .port = port, .job = Deaf.job, .wait_ns = 3000 * ms, .progress_ns = 200 * ms };
    var b = a;
    b.rank = 1;
    Deaf.done.store(false, .release);
    try pair(&a, &b);
    try b.result;
    try t.expectError(error.CollectiveFailed, a.result);
    try t.expectEqual(slab.Fault{ .why = .timeout, .at = .state }, a.fault.?);
    try t.expect(a.took_ns >= 200 * ms and a.took_ns < 2500 * ms);
}

test "the relay ends at its limit though the rank it sends to reads nothing" {
    const level = quiet();
    defer t.log_level = level;
    var a: Rank = .{ .rank = 0, .port = ports(), .job = Deaf.job, .progress_ns = 5000 * ms };
    var b: Rank = .{ .rank = 1, .port = ports(), .job = Deaf.job, .progress_ns = 5000 * ms };
    var relays: [1]Relay = .{.{ .limit_ns = 1000 * ms }};
    Deaf.done.store(false, .release);
    try through(&relays, &a, &b);
    try t.expectEqual(error.RelayTooLong, relays[0].err.?);
    try t.expectError(error.CollectiveFailed, a.result);
    try t.expectEqual(slab.Why.peer, a.fault.?.why);
    try t.expect(a.took_ns < 3000 * ms);
}

/// Four threads of rank 0 give up at once, each for its own reason; then (seed 2) after another writer's fault.
const Race = struct {
    const whys = [_]slab.Why{ .timeout, .mismatch, .peer, .driver };
    var go: std.atomic.Value(bool) = .init(false);
    var wrote: [4]bool = undefined;
    fn one(l: *Core, n: usize) void {
        while (!go.load(.acquire)) std.atomic.spinLoopHint();
        wrote[n] = l.giveUp(n % 2, whys[n], .{ .kind = .x, .layer = @intCast(n) });
    }
    fn job(r: *Rank, l: *Core, mem: slab.Slab) !void {
        if (r.rank == 1) return;
        go.store(false, .release);
        if (r.seed == 2) mem.fail(.igpu, first_fault);
        var th: [4]std.Thread = undefined;
        for (&th, 0..) |*x, n| x.* = try std.Thread.spawn(.{}, one, .{ l, n });
        go.store(true, .release);
        for (th) |x| x.join();
    }
};

test "threads that give up together: one writes the fault and may log it; a socket's end after another writer's fault is .stopped" {
    const level = quiet();
    defer t.log_level = level;
    for (0..40) |k| {
        const port = ports();
        var a: Rank = .{ .rank = 0, .port = port, .job = Race.job, .seed = 1 + k % 2 };
        var b = a;
        b.rank = 1;
        try pair(&a, &b);
        try a.result;
        try b.result;
        try t.expectEqual(1, std.mem.count(bool, &Race.wrote, &.{true}));
        const n = std.mem.indexOfScalar(bool, &Race.wrote, true).?;
        try t.expectEqual(n, a.fault.?.layer);
        try t.expectEqual(if (a.seed == 2 and n >= 2) slab.Why.stopped else Race.whys[n], a.fault.?.why);
    }
}

const first_fault: slab.Fault = .{ .why = .data, .at = .engram, .group = 1, .layer = 9 };
var host_fault: ?slab.Fault = null;

/// Rank 0 raises nothing (seed 1), closes (2), has another writer's fault (3), or that and the link's line taken (4).
fn hold(r: *Rank, l: *Core, mem: slab.Slab) !void {
    const d = play.desc(1, 4, true);
    if (r.rank == 1) return play.round(1, .{ .mem = mem, .link = l }, &d, .{});
    mem.publish(d);
    try l.begin(&d);
    if (r.seed == 2) {
        core.sleepNs(20 * ms);
        return; // close() while both threads are in the round
    }
    if (r.seed == 4) mem.fail(.link, first_fault);
    if (r.seed >= 3) mem.fail(.host, .{ .why = .driver });
    defer if (r.seed >= 3) {
        host_fault = mem.fault(.host);
    };
    return l.finish();
}

/// A fault at a round's first wait. Which thread sees it first is chance: x, a partial, or the Engram rows before them.
fn first(f: slab.Fault) bool {
    return f.group == 0 and switch (f.at) {
        .pub_x, .r1 => f.step == 0,
        .engram => f.step == slab.engram_at[0],
        else => false,
    };
}

/// A limit no busy machine reaches: what ends before it did not wait for it.
const at_once = 20_000 * ms;

test "a flag that never comes, a close in the round and another writer's fault end both ranks" {
    const level = quiet();
    defer t.log_level = level;
    for (1..5) |k| {
        const port = ports();
        var a: Rank = .{ .rank = 0, .port = port, .job = hold, .seed = k };
        // only case 1 is about the limits: in the others they are far off, also for a slow machine
        a.wait_ns = if (k == 1) 150 * ms else at_once;
        a.progress_ns = if (k == 1) 100 * ms else at_once;
        var b = a;
        b.rank = 1;
        try pair(&a, &b);
        errdefer show(k, &a, &b, 0);
        try t.expect(a.opened and b.opened);
        switch (k) {
            1 => { // (both ranks wait for a flag here, no GPU does: the one that began first gives up first, and ends the
                // other, which may then have waited less than the limit)
                try t.expect(a.fault.?.why == .timeout or b.fault.?.why == .timeout);
                for ([_]*Rank{ &a, &b }) |r| {
                    try t.expect(r.fault.?.why == .timeout or r.fault.?.why == .peer);
                    try t.expect(r.took_ns < at_once and (r.fault.?.why == .peer or r.took_ns >= 250 * ms));
                }
                for ([_]*Rank{ &a, &b }) |r| try t.expect(first(r.fault.?));
                continue;
            },
            2 => try a.result,
            else => {
                try t.expectError(error.CollectiveFailed, a.result);
                try t.expectEqual(slab.Fault{ .why = .driver }, host_fault.?); // the cause, untouched
                if (k == 4) {
                    try t.expectEqual(first_fault, a.fault.?);
                } else try t.expect(a.fault.?.why == .stopped and first(a.fault.?));
            },
        }
        try t.expect(a.close_ns < at_once and b.close_ns < at_once and b.took_ns < at_once);
        try t.expectError(error.PeerLost, b.result);
        try t.expect(b.fault.?.why == .peer and first(b.fault.?));
    }
}

/// A round that ends well on both ranks; then rank 0 finds a failure of its own, and rank 1 goes on.
fn after(r: *Rank, l: *Core, mem: slab.Slab) !void {
    const e: play.End = .{ .mem = mem, .link = l };
    try play.round(r.rank, e, &play.desc(1, 4, true), .{});
    if (r.rank == 0) {
        if (r.seed == 1) mem.fail(.host, .{ .why = .data });
        l.abort();
        l.abort(); // (once more does nothing)
        try t.expectError(error.CollectiveFailed, l.push(.{ .kind = .state }, "x"));
        return l.begin(&play.desc(2, 4, true));
    }
    if (r.seed == 1) return play.round(1, e, &play.desc(2, 4, true), .{});
    var one: [1]u8 = undefined;
    return l.pull(.{ .kind = .state }, &one);
}

test "a failure found while the threads sleep: abort, and the peer's next use of the link ends at once" {
    const level = quiet();
    defer t.log_level = level;
    for (1..3) |k| {
        const port = ports();
        var a: Rank = .{ .rank = 0, .port = port, .job = after, .seed = k, .wait_ns = at_once, .progress_ns = at_once };
        var b = a;
        b.rank = 1;
        try pair(&a, &b);
        try t.expectError(error.CollectiveFailed, a.result);
        try t.expectEqual(slab.Why.stopped, a.fault.?.why);
        try t.expect(if (b.result) |_| false else |_| true);
        try t.expectEqual(slab.Why.peer, b.fault.?.why);
        try t.expect(a.took_ns < at_once and b.took_ns < at_once);
    }
}

test "nobody comes: open ends by itself" {
    var mem = try slab.Slab.map();
    defer mem.unmap();
    mem.init(0, ms);
    try t.expectError(error.PeerNeverLinked, Core.open(t.allocator, t.io, mem, .{ .rank = 0, .ip = home, .ip2 = home, .port = ports(), .open_s = 1, .progress_ns = ms }));
}

test "between rounds the threads use no core" {
    const Idle = struct {
        var used: u64 = 0;
        fn cpu() u64 {
            var ts: c.timespec = undefined;
            _ = c.clock_gettime(c.CLOCK.PROCESS_CPUTIME_ID, &ts);
            return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
        }
        fn job(r: *Rank, l: *Core, mem: slab.Slab) !void {
            const e: play.End = .{ .mem = mem, .link = l };
            try play.round(r.rank, e, &play.desc(1, 2, true), .{});
            core.sleepNs(50 * ms); // (the other rank's end of the round)
            const at_start = cpu();
            core.sleepNs(300 * ms);
            if (r.rank == 0) used = cpu() - at_start;
            core.sleepNs(50 * ms);
            try play.round(r.rank, e, &play.desc(2, 2, true), .{});
        }
    };
    const port = ports();
    var a: Rank = .{ .rank = 0, .port = port, .job = Idle.job };
    var b: Rank = .{ .rank = 1, .port = port, .job = Idle.job };
    try pair(&a, &b);
    try a.result;
    try b.result;
    try t.expect(Idle.used < 10 * ms); // eight link threads, 300 ms
}
