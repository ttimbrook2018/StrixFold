//! Prompt chunks over link_core.zig on loopback, between decode rounds, and through relays where a cable has to fail.
const std = @import("std");
const slab = @import("slab.zig");
const fill = @import("fill_slab.zig");
const core = @import("link_core.zig");
const rounds = @import("link_play.zig");
const play = @import("fill_play.zig");
const relay = @import("link_rig.zig");
const Core = core.Core;
const Relay = relay.Relay;
const c = std.c;
const t = std.testing;
const ms = relay.ms;

/// One rank: both slabs, its link, a job on them, and how that ended.
const Rank = struct {
    rank: u32,
    port: u16 = 0,
    cables: usize = 2,
    wait_ns: u64 = 3000 * ms,
    /// the rounds' slab's, if another
    round_wait_ns: ?u64 = null,
    progress_ns: u64 = 1500 * ms,
    job: *const fn (*Rank, *Core, slab.Slab, fill.Fill) anyerror!void = one,
    /// `one`: the chunk, and how it is played
    x: fill.Chunk = play.shape(1, 1024, 5),
    how: play.How = .{},
    n: usize = 0,
    /// `one`: a rank that is done stays connected so long, as the engine does
    stay_ns: u64 = 0,
    /// the chunks' slab says another wait than the peer's
    odd: bool = false,
    /// a flag (its place) to look at after the job
    watch: ?usize = null,
    up: bool = false,
    result: anyerror!void = error.NeverRan,
    attached: bool = false,
    fault: ?slab.Fault = null,
    took_ns: u64 = 0,
    ended_at: u64 = 0,
    close_ns: u64 = 0,

    fn run(r: *Rank) void {
        r.result = r.go();
        r.ended_at = core.monotonicNs();
    }

    fn go(r: *Rank) !void {
        var mem = try slab.Slab.map();
        defer mem.unmap();
        mem.init(r.rank, r.round_wait_ns orelse r.wait_ns);
        var chunks = try fill.Fill.map(r.rank);
        defer chunks.unmap();
        chunks.init(r.rank, if (r.odd) r.wait_ns + ms else r.wait_ns);
        const l = try Core.open(std.heap.page_allocator, t.io, mem, .{ .rank = r.rank, .ip = relay.home, .ip2 = if (r.cables == 2) relay.home else null, .port = r.port, .open_s = 5, .progress_ns = r.progress_ns, .share = relay.few() });
        defer {
            const t0 = core.monotonicNs();
            l.close();
            r.close_ns = core.monotonicNs() - t0;
        }
        try l.attach(chunks.s);
        r.attached = true;
        const t0 = core.monotonicNs();
        defer {
            r.took_ns = core.monotonicNs() - t0;
            r.fault = chunks.s.fault(.link);
            if (r.watch) |f| r.up = chunks.s.isUp(f, r.x.epoch);
        }
        return r.job(r, l, mem, chunks);
    }

    fn one(r: *Rank, l: *Core, _: slab.Slab, chunks: fill.Fill) !void {
        try play.chunk(r.rank, .{ .mem = chunks, .link = l }, &r.x, r.how);
        core.sleepNs(r.stay_ns);
    }
};

fn pair(a: *Rank, b: *Rank) !void {
    const port = relay.ports();
    a.port = port;
    b.port = port;
    try both(a, b);
}

fn both(a: *Rank, b: *Rank) !void {
    const th = try std.Thread.spawn(.{}, Rank.run, .{b});
    a.run();
    th.join();
}

fn through(relays: *[2]Relay, a: *Rank, b: *Rank) !void {
    a.port = relay.ports();
    b.port = relay.ports();
    var th: [2]std.Thread = undefined;
    for (relays, 0..) |*r, k| {
        r.to = a.port + @as(u16, @intCast(2 * k));
        r.port = b.port + @as(u16, @intCast(2 * k));
        th[k] = try std.Thread.spawn(.{}, Relay.run, .{r});
    }
    try both(a, b);
    for (th) |x| x.join();
}

fn show(k: usize, a: *const Rank, b: *const Rank, acted_at: u64) void {
    for ([_]*const Rank{ a, b }) |r| std.debug.print("case {d}, rank {d}: {any}, {any}, {d} ms, {d} ms after the relay's act, close {d} ms\n", .{ k, r.rank, r.result, r.fault, r.took_ns / ms, (r.ended_at -| acted_at) / ms, r.close_ns / ms });
}

/// Bytes on cable k's socket of one way before message i of the first chunk, the opening's and attach's included.
fn before(x: *const fill.Chunk, way: u1, k: usize, i: usize) u64 {
    const opening: u64 = @sizeOf(core.Hello) + if (k == 0) @as(u64, @sizeOf(core.Accepted) + @sizeOf(@import("link_chunk.zig").Hello)) else 0;
    return opening + play.sent(x, way, k, 2, i);
}

/// Chunks of every shape with rounds, states and pauses between them.
fn mixed(r: *Rank, l: *Core, mem: slab.Slab, chunks: fill.Fill) !void {
    var prng = std.Random.DefaultPrng.init(r.how.seed); // (the same on both ranks)
    const random = prng.random();
    const shapes = [_][2]usize{ .{ 2048, 128 }, .{ 1024, 0 }, .{ 1500, 77 }, .{ 1537, 1 }, .{ 1500, 0 }, .{ 2048, 0 }, .{ 1024, 128 }, .{ 1535, 3 } };
    const e: rounds.End = .{ .mem = mem, .link = l };
    var epoch: u32 = r.x.epoch;
    chunks.setFlags(epoch -% 1);
    chunks.s.raise(slab.desc_off, epoch -% 1);
    var round: u32 = 1;
    for (0..r.n) |k| {
        for (0..random.uintLessThan(usize, 4)) |_| {
            try rounds.round(r.rank, e, &rounds.desc(round, 1 + random.uintLessThan(usize, slab.max_rows), true), .{});
            round += 1;
        }
        if (random.boolean()) try rounds.meet(r.rank, e);
        const s = shapes[k % shapes.len];
        var how = r.how;
        how.seed = random.int(u32);
        const late = random.uintLessThan(u32, 3) == 0; // one rank begins later
        const who = random.uintLessThan(u32, 2);
        if (late and who == r.rank) how.begin_ns = 5 * ms;
        try play.chunk(r.rank, .{ .mem = chunks, .link = l }, &play.shape(epoch, s[0], s[1]), how);
        epoch +%= 1;
    }
    try rounds.round(r.rank, e, &rounds.desc(round, 5, true), .{});
}

test "chunks of 1,024 to 2,048 rows between rounds and states, over the epoch's wrap and the flags' rewrite, on two cables and one" {
    for ([_]usize{ 2, 2, 1 }, [_]u32{ 0xffffffff - 3, (1 << 30) - 2, 1 }, [_]usize{ 16, 8, 8 }, 0..) |cables, epoch, n, k| {
        var a: Rank = .{ .rank = 0, .cables = cables, .job = mixed, .n = n, .x = play.shape(epoch, 1024, 0), .how = .{ .seed = 5 + k, .late_ns = if (k == 0) 2 * ms else 0 }, .wait_ns = 10_000 * ms };
        var b = a;
        b.rank = 1;
        try pair(&a, &b);
        errdefer show(k, &a, &b, 0);
        try a.result;
        try b.result;
    }
}

test "chunks in pieces with pauses, on either cable or both" {
    for ([_][2]usize{ .{ 9000, 65536 }, .{ 65536, 9000 }, .{ 20000, 20000 } }, 0..) |piece, k| {
        var a: Rank = .{ .rank = 0, .job = mixed, .n = 2, .how = .{ .seed = k }, .wait_ns = 10_000 * ms };
        var b = a;
        b.rank = 1;
        var relays: [2]Relay = undefined;
        for (&relays, piece) |*r, p| r.* = .{ .piece = p, .pauses = p < 65536 };
        try through(&relays, &a, &b);
        errdefer show(k, &a, &b, 0);
        try a.result;
        try b.result;
    }
}

test "a rank that begins later than progress_ns, but in time for a first byte: the chunk only takes longer" {
    for (0..2) |late| {
        var a: Rank = .{ .rank = 0, .wait_ns = 4000 * ms, .round_wait_ns = 100 * ms, .progress_ns = 200 * ms };
        var b = a;
        b.rank = 1;
        (if (late == 0) &a else &b).how.begin_ns = 700 * ms;
        try pair(&a, &b);
        errdefer show(late, &a, &b, 0);
        try a.result;
        try b.result;
    }
}

test "either cable's connection that ends anywhere in a chunk ends both ranks at once" {
    const level = relay.quiet();
    defer t.log_level = level;
    var prng = std.Random.DefaultPrng.init(3);
    for (0..16) |k| {
        const way: u1 = @intCast(k % 2);
        const cable = k / 2 % 2;
        var a: Rank = .{ .rank = 0 };
        var b: Rank = .{ .rank = 1 };
        const from = before(&a.x, way, cable, 0);
        // (not the last messages: a rank that waits for nothing any more ends well)
        const last: usize = if (way == 0) 38 else 43;
        var relays: [2]Relay = .{ .{}, .{} };
        relays[cable] = .{ .act = .cut, .way = way, .at = from + prng.random().uintLessThan(u64, before(&a.x, way, cable, last) - from) };
        try through(&relays, &a, &b);
        errdefer show(k, &a, &b, relays[cable].acted_at);
        try t.expect(relays[cable].acted);
        for ([_]*Rank{ &a, &b }) |r| {
            try t.expectError(error.PeerLost, r.result);
            try t.expectEqual(slab.Why.peer, r.fault.?.why);
            try t.expect(r.ended_at -| relays[cable].acted_at < 1000 * ms and r.close_ns < 1000 * ms);
        }
    }
}

test "either cable that falls silent anywhere in a chunk ends both ranks within the limits" {
    const level = relay.quiet();
    defer t.log_level = level;
    var prng = std.Random.DefaultPrng.init(4);
    for (0..12) |k| {
        const way: u1 = @intCast(k % 2);
        const cable = k / 2 % 2;
        var a: Rank = .{ .rank = 0, .wait_ns = 500 * ms, .progress_ns = 400 * ms };
        var b = a;
        b.rank = 1;
        const from = before(&a.x, way, cable, 0);
        var relays: [2]Relay = .{ .{}, .{} };
        relays[cable] = .{ .act = .stall, .way = way, .at = from + prng.random().uintLessThan(u64, before(&a.x, way, cable, 38) - from) };
        try through(&relays, &a, &b);
        errdefer show(k, &a, &b, relays[cable].acted_at);
        try t.expect(relays[cable].acted);
        for ([_]*Rank{ &a, &b }) |r| {
            try t.expect(if (r.result) |_| false else |_| true);
            try t.expect(r.fault.?.why == .timeout or r.fault.?.why == .peer);
            try t.expect(r.ended_at -| relays[cable].acted_at < 2000 * ms and r.close_ns < 1000 * ms);
        }
        try t.expect(a.fault.?.why == .timeout or b.fault.?.why == .timeout);
    }
}

/// Where a message stands for the receiver: its fault and its flag.
const Place = struct {
    i: usize,
    m: slab.Message,
    fn of(x: *const fill.Chunk, way: u1, i: usize) Place {
        return .{ .i = i, .m = (if (way == 0) fill.toRank1(x, i) else fill.toRank0(x, i)).? };
    }
    fn fault(p: *const Place, why: slab.Why) slab.Fault {
        const at: fill.Region = switch (@as(fill.Kind, @fromBackingInt(@backingInt(p.m.site.kind)))) {
            .xf => .xf,
            .own1 => .own1,
            .back => .back,
            .engram => .eg1,
        };
        return .{ .why = why, .at = at.at(), .group = p.m.site.group, .step = p.m.site.step };
    }
    /// Whether the sender's own limit ended at this message or one of the next three.
    fn stalls(p: *const Place, x: *const fill.Chunk, way: u1, f: ?slab.Fault) bool {
        for (p.i..p.i + 4) |i| {
            if ((if (way == 0) fill.toRank1(x, i) else fill.toRank0(x, i)) == null) return false;
            if (std.meta.eql(f, @as(?slab.Fault, of(x, way, i).fault(.timeout)))) return true;
        }
        return false;
    }
};
/// xf, back; Engram's first and second layer, a partial. (1,024 rows: two parts)
const places = [_]struct { u1, usize }{ .{ 0, 0 }, .{ 0, 15 }, .{ 0, 41 }, .{ 0, 42 }, .{ 1, 1 }, .{ 1, 9 }, .{ 1, 18 }, .{ 1, 19 } };

test "a half that does not come though the other did: progress_ns, the message by name, its flag down" {
    const level = relay.quiet();
    defer t.log_level = level;
    for (places, 0..) |p, k| {
        const way, const i = p;
        const cable = k % 2;
        var a: Rank = .{ .rank = 0, .wait_ns = 5000 * ms, .progress_ns = 300 * ms, .stay_ns = 1000 * ms };
        var b = a;
        b.rank = 1;
        const place = Place.of(&a.x, way, i);
        var relays: [2]Relay = .{ .{}, .{} };
        // (halfway into its bytes for the odd ones, before its header for the others)
        const into: u64 = if (k / 2 % 2 == 1) 16 + place.m.len() / 4 else 0;
        relays[cable] = .{ .act = .hush, .way = way, .at = before(&a.x, way, cable, i) + into };
        const r, const s = if (way == 1) .{ &a, &b } else .{ &b, &a };
        r.watch = place.m.flag;
        try through(&relays, &a, &b);
        errdefer show(k, &a, &b, relays[cable].acted_at);
        try t.expect(!r.up);
        try t.expect(a.took_ns < 4000 * ms and b.took_ns < 4000 * ms);
        if (way == 0 and i < 2) continue; // (the sender's stall, with an early message's limit, may be seen first)
        // the sender's limit is as long: on a full socket it may give up first, at this message or soon after
        if (r.fault != null and r.fault.?.why == .peer) {
            try t.expectError(error.PeerLost, r.result);
            try t.expect(place.stalls(&a.x, way, s.fault));
            continue;
        }
        try t.expectError(error.Timeout, r.result);
        try t.expectEqual(place.fault(.timeout), r.fault.?);
        // (the sender of the last layer's x and of back is done by then)
        if (way == 1 or i < 38) try t.expect(s.fault.?.why == .peer or s.fault.?.why == .timeout);
    }
}

test "a header with any byte wrong is a mismatch that names its message, its flag down" {
    const level = relay.quiet();
    defer t.log_level = level;
    for (0..@sizeOf(slab.Wire)) |k| {
        const way, const i = places[k % places.len];
        const cable = k / 2 % 2;
        var a: Rank = .{ .rank = 0 };
        var b: Rank = .{ .rank = 1 };
        const place = Place.of(&a.x, way, i);
        const r = if (way == 1) &a else &b;
        r.watch = place.m.flag;
        var relays: [2]Relay = .{ .{}, .{} };
        relays[cable] = .{ .act = .flip, .way = way, .at = before(&a.x, way, cable, i) + k };
        try through(&relays, &a, &b);
        errdefer show(k, &a, &b, relays[cable].acted_at);
        try t.expectError(error.Mismatch, r.result);
        try t.expectEqual(place.fault(.mismatch), r.fault.?);
        try t.expect(!r.up and a.took_ns < 2500 * ms and b.took_ns < 2500 * ms);
    }
}

/// Rank 1 runs a round where rank 0 runs a chunk.
fn roundInstead(r: *Rank, l: *Core, mem: slab.Slab, chunks: fill.Fill) !void {
    if (r.rank == 0) return play.chunk(0, .{ .mem = chunks, .link = l }, &r.x, r.how);
    return rounds.round(1, .{ .mem = mem, .link = l }, &rounds.desc(1, 4, true), .{});
}

test "ranks with another chunk, other rows, or a round in a chunk's place refuse each other's messages" {
    const level = relay.quiet();
    defer t.log_level = level;
    for (0..4) |k| {
        var a: Rank = .{ .rank = 0 };
        var b: Rank = .{ .rank = 1 };
        switch (k) {
            0 => b.x.epoch = 2,
            1 => b.x = play.shape(1, 1100, 5),
            2 => b.x = play.shape(1, 1024, 6), // (one more row handed back: only the last message differs)
            else => {
                a.job = roundInstead;
                b.job = roundInstead;
            },
        }
        try pair(&a, &b);
        errdefer show(k, &a, &b, 0);
        if (k == 2) {
            try t.expectError(error.Mismatch, b.result);
            try t.expectEqual(fill.Region.back.at(), b.fault.?.at);
            continue;
        }
        // (whichever sees it first; the other sees that or the first one's end)
        for ([_]*Rank{ &a, &b }) |r| try t.expect(r.result == error.Mismatch or r.result == error.PeerLost);
        try t.expect(a.result == error.Mismatch or b.result == error.Mismatch);
    }
}

test "slabs with other limits: neither rank attaches" {
    const level = relay.quiet();
    defer t.log_level = level;
    var a: Rank = .{ .rank = 0 };
    var b: Rank = .{ .rank = 1, .odd = true };
    try pair(&a, &b);
    for ([_]*Rank{ &a, &b }) |r| {
        try t.expect(!r.attached);
        try t.expectError(error.Mismatch, r.result);
    }
}

test "a flag that never comes, for each kind of message, ends both ranks" {
    const level = relay.quiet();
    defer t.log_level = level;
    for (places, 0..) |p, k| {
        const way, const i = p;
        var a: Rank = .{ .rank = 0, .wait_ns = 300 * ms, .progress_ns = 200 * ms };
        var b = a;
        b.rank = 1;
        const s = if (way == 0) &a else &b;
        const r = if (way == 0) &b else &a;
        s.how.mute_i = i;
        r.watch = Place.of(&a.x, way, i).m.flag;
        try pair(&a, &b);
        errdefer show(k, &a, &b, 0);
        try t.expect(!r.up);
        for ([_]*Rank{ &a, &b }) |x| {
            try t.expect(x.result == error.Timeout or x.result == error.PeerLost);
            try t.expect(x.took_ns < 3000 * ms and x.close_ns < 1000 * ms);
        }
        try t.expect(a.result == error.Timeout or b.result == error.Timeout);
    }
}

/// Rank n's writer `how.seed` fails in the middle of a chunk (0: this side closes instead).
fn breaks(r: *Rank, l: *Core, _: slab.Slab, chunks: fill.Fill) !void {
    if (r.n == 0) return play.chunk(r.rank, .{ .mem = chunks, .link = l }, &r.x, r.how);
    if (r.how.seed == 0) {
        chunks.publish(r.x);
        try l.beginChunk(&r.x);
        core.sleepNs(30 * ms);
        return; // close() with all threads in the chunk
    }
    const th = try std.Thread.spawn(.{}, struct {
        fn f(m: fill.Fill, by: slab.By) void {
            core.sleepNs(60 * ms);
            m.s.fail(by, .{ .why = .driver });
        }
    }.f, .{ chunks, @as(slab.By, @fromBackingInt(@intCast(r.how.seed))) });
    defer th.join();
    var how = r.how;
    how.late_ns = 20 * ms; // (so that the chunk is not over by then)
    defer core.sleepNs(400 * ms); // (this side closes long after: the peer must know before)
    return play.chunk(r.rank, .{ .mem = chunks, .link = l }, &r.x, how);
}

test "another writer's fault on either rank, or a close, in a chunk ends both; the fault's line stays" {
    const level = relay.quiet();
    defer t.log_level = level;
    for (0..8) |k| {
        var a: Rank = .{ .rank = 0, .job = breaks, .how = .{ .seed = k % 4 } };
        var b = a;
        b.rank = 1;
        const broken, const other = if (k < 4) .{ &a, &b } else .{ &b, &a };
        broken.n = 1;
        try pair(&a, &b);
        errdefer show(k, &a, &b, 0);
        try t.expectError(error.PeerLost, other.result);
        try t.expect(a.took_ns < 1500 * ms and b.took_ns < 1500 * ms and a.close_ns < 1000 * ms and b.close_ns < 1000 * ms);
        if (k % 4 == 0) {
            try broken.result;
        } else {
            try t.expectError(error.CollectiveFailed, broken.result);
            try t.expectEqual(slab.Why.stopped, broken.fault.?.why);
            try t.expect(other.ended_at + 200 * ms < broken.ended_at);
        }
    }
}

/// After finish, good or bad, any access to the chunks' slab fails; the sockets are the rounds' again.

/// The first of two good chunks has all its flags up, so that finish finds everything on its way.
fn sealed(r: *Rank, l: *Core, mem: slab.Slab, chunks: fill.Fill) !void {
    if (r.how.mute_i == null and r.n == 1) {
        _ = try play.flood(r.rank, .{ .mem = chunks, .link = l }, &r.x);
        try seal(chunks, true);
        core.sleepNs(50 * ms);
        try rounds.meet(r.rank, .{ .mem = mem, .link = l });
        try seal(chunks, false);
        r.x.epoch += 1;
    }
    const done = play.chunk(r.rank, .{ .mem = chunks, .link = l }, &r.x, r.how);
    try seal(chunks, true);
    defer seal(chunks, false) catch {};
    core.sleepNs(50 * ms);
    const e: rounds.End = .{ .mem = mem, .link = l };
    if (done) |_| {
        for (1..6) |k| try rounds.round(r.rank, e, &rounds.desc(@intCast(k), 1 + k, true), .{});
        return rounds.meet(r.rank, e);
    } else |err| {
        // a connection that is down stays down, for rounds and states too
        if (l.begin(&rounds.desc(1, 4, true))) |_| return error.BeganAfterFault else |_| {}
        if (rounds.meet(r.rank, e)) |_| return error.SentAfterFault else |_| {}
        return err;
    }
}
const linux = std.os.linux;

fn seal(m: fill.Fill, shut: bool) !void {
    if (linux.errno(linux.mprotect(m.s.mem.ptr, m.s.mem.len, if (shut) .{} else .{ .READ = true, .WRITE = true })) != .SUCCESS) return error.MprotectFailed;
}

test "after finish no thread touches the slab; rounds and states run on after a good chunk and are refused after a bad one" {
    const level = relay.quiet();
    defer t.log_level = level;
    for ([_]?usize{ null, 20 }) |mute| {
        var a: Rank = .{ .rank = 0, .job = sealed, .n = if (mute == null) 1 else 0, .how = .{ .mute_i = mute } };
        if (mute != null) {
            a.wait_ns = 300 * ms;
            a.progress_ns = 200 * ms;
        }
        var b = a;
        b.rank = 1;
        b.how.mute_i = null;
        try pair(&a, &b);
        errdefer show(0, &a, &b, 0);
        if (mute == null) {
            try a.result;
            try b.result;
        } else for ([_]*Rank{ &a, &b }) |r| try t.expect(r.result == error.Timeout or r.result == error.PeerLost);
    }
}

test "after a chunk the threads use no core" {
    const Idle = struct {
        var used: u64 = 0;
        fn cpu() u64 {
            var ts: c.timespec = undefined;
            _ = c.clock_gettime(c.CLOCK.PROCESS_CPUTIME_ID, &ts);
            return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
        }
        fn job(r: *Rank, l: *Core, _: slab.Slab, chunks: fill.Fill) !void {
            const e: play.End = .{ .mem = chunks, .link = l };
            try play.chunk(r.rank, e, &play.shape(1, 1024, 5), r.how);
            core.sleepNs(300 * ms); // (the other rank's end of the chunk)
            const at_start = cpu();
            core.sleepNs(300 * ms);
            if (r.rank == 0) used = cpu() - at_start;
            core.sleepNs(300 * ms);
            try play.chunk(r.rank, e, &play.shape(2, 1024, 5), r.how);
        }
    };
    var a: Rank = .{ .rank = 0, .job = Idle.job };
    var b: Rank = .{ .rank = 1, .job = Idle.job };
    try pair(&a, &b);
    try a.result;
    try b.result;
    try t.expect(Idle.used < 10 * ms); // eight link threads, 300 ms
}
