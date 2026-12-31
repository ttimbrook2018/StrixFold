//! forward.zig through Model.verify on either rank: the order of a round's calls, and every way it can fail.
const std = @import("std");
const gpu = @import("gpu");
const api = @import("api.zig");
const engram = @import("../engram.zig");
const round = @import("../round.zig");
const rig = @import("forward_rig.zig");
const slab = api.slab;
const Rig = rig.Rig;
const Log = rig.Log;
const Ev = rig.Ev;
const Two = rig.Two;
const t = std.testing;

const rank0_order = [_]Ev{ .image, .pool, .image, .pool, .begin, .queue_round, .launches, .sync, .card_finish, .link_finish, .card_check, .coll_check };

test "a round through Model.verify: the calls' order on both ranks, the state moved once, Engram's rows of both halves" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var r: Rig = undefined;
    try r.init(0);
    defer r.deinit();
    const rows = Two.rows();
    try r.verify(rows, .argmax);
    try Log.expect(&rank0_order);
    try t.expectEqual(322, Log.launches);
    const s = &r.j.side;
    try t.expect(s.epoch == 1 and !r.j.live and r.m.rd.r == 5 and r.m.rd.head == .argmax and r.m.rd.amax == r.m.amax);
    try t.expect(s.slots[3].owner == .card and s.slots[3].base == 8192 and s.slots[3].hip_to == 100 and s.slots[0].hip_to == 40 and s.slots[1].owner == .hip);
    for (0..2) |l| try t.expect(!s.mem.isUp(slab.flagAt(.engram, 0, l), 1)); // (the link raises them here: rank 1 reads)
    const d0 = s.mem.desc().*;
    // the next round: the card has the state already
    Log.reset();
    try r.verify(rows, .argmax);
    try Log.expect(rank0_order[4..]);
    // a new prompt in slot 3: HIP's until its first round, which moves it again, and only it
    try r.m.fillBegin(3, 8192);
    try t.expect(s.slots[3].owner == .hip and s.slots[0].owner == .card);
    Log.reset();
    try r.verify(rows, .argmax);
    try Log.expect(rank0_order[2..]);

    var q: Rig = undefined;
    try q.init(1);
    defer q.deinit();
    try q.verify(Two.rows(), .argmax);
    try Log.expect(&.{ .begin, .launches, .sync, .link_finish, .coll_check });
    try t.expectEqual(322, Log.launches);
    try t.expectEqualSlices(u8, std.mem.asBytes(&d0), std.mem.asBytes(q.j.side.mem.desc())); // the ranks' descriptors
    try t.expect(q.j.side.slots[3].owner == .card and q.j.side.slots[3].hip_to == 100);
    // each row's 24 columns: hashed alone, read by the pool, decoded, as the slab must have them
    const eh = &q.j.eh;
    const per = 2 * 24;
    for ([_][2]usize{ .{ 0, 100 }, .{ 1, 101 }, .{ 2, 40 }, .{ 3, 41 }, .{ 4, 42 } }) |x| {
        var h: [per]i64 = undefined;
        eh.hasher.hashes(if (x[0] < 2) &Two.a else &Two.b, x[1], 1, &h);
        for (q.c.engram_layers.slice(), 0..) |li, l| {
            var w: [24 * 256]u8 = undefined;
            var sc: [24 * 8]u8 = undefined;
            try q.pool.gather(q.tables.layers.get(li).?, h[l * 24 ..][0..24], &w, &sc);
            var want: [24 * 256]u16 = undefined;
            for (0..24) |k| engram.decodeRow(w[k * 256 ..][0..256], sc[k * 8 ..][0..8], want[k * 256 ..][0..256]);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&want), q.j.side.mem.mem[slab.engram_off + l * slab.engram_step + x[0] * slab.engram_row ..][0..slab.engram_row]);
            try t.expect(q.j.side.mem.isUp(slab.flagAt(.engram, 0, l), 1) and !q.j.side.mem.isUp(slab.flagAt(.engram, 0, l), 2));
        }
    }
}

/// A stream that never comes to its end.
const Never = struct {
    fn query(_: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
        return gpu.abi.error_not_ready;
    }
};

test "a flagged candidate row reads the card's full logits, never the ranks' gather; rank 1 does nothing for it" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var r: Rig = undefined;
    try r.init(0);
    defer r.deinit();
    const rows = Two.rows();
    try r.verify(rows, .candidates);
    try t.expect(!r.m.headFellBack() and r.m.rd.want == 24);
    // rank 0's flag on row 1 (the fake copies leave the host's buffer as the test wrote it)
    const at = for (0..r.cand.len) |i| {
        r.cand[i] = 1;
        if (round.candFlag(&r.cand, 0, 5, 1) != 0) break i;
        r.cand[i] = 0;
    } else unreachable;
    Log.reset();
    r.f.driver.api.hipStreamQuery = Rig.synchronize; // (the wait with a limit polls)
    try r.verify(rows, .candidates);
    try t.expect(r.m.headFellBack());
    try Log.expect(&(rank0_order[4..].* ++ [_]Ev{ .card_logits, .upload, .sync }));
    const l = try r.m.roundLogits(5);
    try t.expect(l.len == 5 * slab.vocab and l[1234] == 234 and l[l.len - 1] == @as(f32, @floatFromInt((l.len - 1) % 1000)));
    // the copy to the device that does not end
    r.f.driver.api.hipStreamQuery = Never.query;
    r.j.side.mem.at(slab.Head, slab.head_off).wait_ns = 10 * std.time.ns_per_ms;
    try t.expectError(error.CollectiveFailed, r.verify(rows, .candidates));
    try t.expect(r.m.leftBehind());

    var q: Rig = undefined;
    try q.init(1);
    defer q.deinit();
    q.cand[at] = 1;
    try q.verify(rows, .candidates);
    try t.expect(q.m.headFellBack());
    try Log.expect(&.{ .begin, .launches, .sync, .link_finish, .coll_check });
}

test "a full round's logits are the card's, row for row: what ROUND_LOGITS_SHA, TRACE_ROUNDS=2 and full draws read" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const Real = struct {
        /// card.tail's copy of a full round, and the driver's copy to the host, done here.
        fn tail(f: gpu.Function, c: gpu.Config, a: *const gpu.Args) gpu.Error!void {
            if (@intFromPtr(f.handle) == 0x400) {
                const d = Rig.now.j.side.mem.desc();
                std.debug.assert(d.head == 0);
                const at = d.start[@intCast(a.integer(1).?)] * slab.logits_row;
                const n = d.group(@intCast(a.integer(1).?)).n * slab.logits_row;
                const to: [*]u8 = @ptrFromInt(@as(usize, @intCast(a.integer(5).?)));
                @memcpy(to[at..][0..n], Rig.now.j.side.mem.mem[slab.logits_off + at ..][0..n]);
            }
            return Rig.before(f, c, a);
        }
        fn back(to: ?*anyopaque, from: ?*anyopaque, n: usize) callconv(.c) gpu.abi.Result {
            @memcpy(@as([*]u8, @ptrCast(to.?))[0..n], @as([*]const u8, @ptrCast(from.?))[0..n]);
            return 0;
        }
    };
    var r: Rig = undefined;
    try r.init(0);
    defer r.deinit();
    const dev = try std.heap.c_allocator.alloc(f32, 5 * slab.vocab);
    defer std.heap.c_allocator.free(dev);
    r.m.rd.logits = @intFromPtr(dev.ptr);
    gpu.launch.before = Real.tail;
    r.f.driver.api.hipMemcpyDtoH = Real.back;
    const card = std.mem.bytesAsSlice(f32, r.j.side.mem.mem[slab.logits_off..][0 .. 5 * slab.logits_row]);
    for (card, 0..) |*v, i| v.* = @floatFromInt(i % 65_521);
    try r.verify(Two.rows(), .full);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(card), std.mem.sliceAsBytes(try r.m.roundLogits(5)));
    try t.expect(!r.m.headFellBack());
}

test "what is refused before publish leaves no trace, alike on both ranks" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    for ([_]u32{ 0, 1 }) |rank| {
        var r: Rig = undefined;
        try r.init(rank);
        defer r.deinit();
        const good = Two.rows();
        var bad = good;
        bad.windows = null;
        try t.expectError(error.BadRound, r.verify(bad, .argmax));
        bad = good;
        bad.ids = &.{ 1, 2, slab.vocab, 3, 4 };
        try t.expectError(error.BadRound, r.verify(bad, .argmax));
        bad = good;
        bad.windows = &.{ .{ .row = 0, .n = 2, .seq = &Two.a }, .{ .row = 2, .n = 3, .seq = Two.b[0..42] } };
        try t.expectError(error.ShortSequence, r.verify(bad, .argmax));
        bad = good;
        bad.windows = &.{.{ .row = 0, .n = 2, .seq = &Two.a }};
        try t.expectError(error.BadRound, r.verify(bad, .argmax));
        bad = good;
        bad.slots = &.{ 3, 3, 9, 9, 9 };
        try t.expectError(error.BadRound, r.verify(bad, .argmax));
        try t.expect(Log.n == 0 and r.j.side.epoch == 0 and !r.j.side.mem.failed() and r.j.side.slots[3].owner == .hip);
        try r.verify(good, .argmax); // and the next round runs
    }
}

test "every failure of a round ends the pair, with nothing of the round left and no later round" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const Case = struct { rank: u32 = 0, ev: ?Ev = null, launch: ?usize = null, fault: ?slab.By = null, reads: bool = false, at: slab.At = .none };
    for ([_]Case{
        .{ .ev = .begin },
        .{ .ev = .queue_round },
        .{ .launch = 0 },
        .{ .launch = 200 },
        .{ .rank = 1, .reads = true, .at = .engram },
        .{ .ev = .card_finish },
        .{ .ev = .link_finish },
        .{ .ev = .card_check },
        .{ .fault = .igpu },
        .{ .fault = .link },
        .{ .rank = 1, .ev = .begin },
        .{ .rank = 1, .launch = 7 },
        .{ .rank = 1, .ev = .link_finish },
        .{ .rank = 1, .fault = .link },
    }) |x| {
        var r: Rig = undefined;
        try r.init(x.rank);
        defer r.deinit();
        const rows = Two.rows();
        try r.verify(rows, .argmax);
        Log.reset();
        Log.fail = x.ev;
        Log.fail_launch = x.launch;
        if (x.reads) r.j.eh.hasher.offsets[1][5] = 1 << 40;
        if (x.fault) |b| {
            // it gives up while the round runs: the driver's wait for the stream comes back, then the lines are read
            const Late = struct {
                var by: slab.By = undefined;
                fn sync(_: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
                    Rig.now.j.side.mem.fail(by, .{ .why = .timeout, .at = .pub_x, .group = 1, .step = 12 });
                    return 0;
                }
            };
            Late.by = b;
            r.f.driver.api.hipStreamSynchronize = Late.sync;
        }
        try t.expectError(error.CollectiveFailed, r.verify(rows, .argmax));
        const s = &r.j.side;
        try t.expect(s.mem.failed() and !r.j.live and Log.aborts == 1);
        // both waited for, on every path, before the error left
        try t.expect(std.mem.indexOfScalar(Ev, Log.got[0..Log.n], .link_finish) != null);
        if (x.rank == 0) try t.expect(std.mem.indexOfScalar(Ev, Log.got[0..Log.n], .card_finish) != null);
        try t.expect(std.mem.indexOfScalar(Ev, Log.got[0..Log.n], .coll_check) == null); // no result was read
        try t.expectEqual(x.at, s.mem.fault(.host).?.at);
        const epoch = s.epoch;
        Log.reset();
        try t.expectError(error.CollectiveFailed, r.verify(rows, .argmax));
        try t.expect(Log.n == 0 and s.epoch == epoch);
    }
}

test "any error of verify after the round is published ends the pair, the fault raised before the stream is waited for" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const Order = struct {
        var raised = false;
        fn query(_: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
            raised = Rig.now.j.side.mem.failed();
            return 0;
        }
    };
    for ([_]u32{ 0, 1 }) |rank| for ([_]bool{ false, true }) |absorb| {
        var r: Rig = undefined;
        try r.init(rank);
        defer r.deinit();
        r.f.driver.api.hipStreamQuery = Order.query;
        Order.raised = false;
        if (absorb) {
            // the drafter's rings refuse the round's rows (no slot): a recoverable error by itself
            r.m.dr = undefined;
            r.m.dr.?.taps_w = 1;
            r.m.dpool = undefined;
            r.m.dpool.?.slots = 0;
        } else Log.fail = .sync; // the engine's own call fails
        try t.expectError(error.CollectiveFailed, r.m.verify(Two.rows(), &.{ true, true }, .none, .argmax));
        try t.expect(Order.raised and !r.j.live and r.j.side.mem.failed() and Log.aborts == 1);
        try t.expect(std.mem.indexOfScalar(Ev, Log.got[0..Log.n], .link_finish) != null);
        Log.reset();
        try t.expectError(error.CollectiveFailed, r.verify(Two.rows(), .argmax));
        try t.expectEqual(0, Log.n);
    };
}

test "a failed round whose iGPU work does not end leaves the device behind" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    for ([_]bool{ false, true }) |ends| {
        var r: Rig = undefined;
        try r.init(0);
        defer r.deinit();
        r.j.side.mem.at(slab.Head, slab.head_off).wait_ns = 10 * std.time.ns_per_ms;
        try r.verify(Two.rows(), .argmax); // (the state is on the card now: the failure is the round's own)
        if (!ends) r.f.driver.api.hipStreamQuery = Never.query;
        Log.fail = .sync;
        try t.expectError(error.CollectiveFailed, r.verify(Two.rows(), .argmax));
        try t.expectEqual(!ends, r.m.leftBehind()); // (Model.close then ends the process first)
        try t.expectEqual(!ends, r.m.contextFailed());
    }
}

test "a close with a round still queued raises the fault first" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var r: Rig = undefined;
    try r.init(1);
    defer r.deinit();
    r.j.stop();
    try t.expect(!r.j.side.mem.failed()); // (no round)
    r.m.rd.head = .argmax;
    try r.j.queue(&r.m, Two.rows(), false);
    r.j.stop();
    try t.expectEqual(slab.Why.closed, r.j.side.mem.fault(.host).?.why);
}

test "land's limit: Engram reads that do not come end the round at the slab's limit" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var r: Rig = undefined;
    try r.init(1);
    defer r.deinit();
    // a batch that waits for one read more than were sent: as a drive that never answers
    const Stuck = struct {
        fn launch(f: gpu.Function, c: gpu.Config, a: *const gpu.Args) gpu.Error!void {
            if (Log.launches == 0) {
                var it = Rig.now.j.aio.?.batches.valueIterator();
                while (it.next()) |b| b.left += 1;
            }
            return Rig.before(f, c, a);
        }
    };
    gpu.launch.before = Stuck.launch;
    const t0 = std.Io.Timestamp.now(t.io, .awake);
    try t.expectError(error.CollectiveFailed, r.verify(Two.rows(), .argmax));
    const ms = @divTrunc(t0.durationTo(std.Io.Timestamp.now(t.io, .awake)).nanoseconds, std.time.ns_per_ms);
    try t.expect(ms >= 500 and ms < 10_000);
    const f = r.j.side.mem.fault(.host).?;
    try t.expect(f.why == .timeout and f.at == .engram and f.step == r.c.engram_layers.slice()[0]);
    const failed = r.m.contextFailed();
    var it = r.j.aio.?.batches.valueIterator();
    while (it.next()) |b| b.left -= 1; // (deinit waits for the rest)
    try t.expect(failed); // (lanes_main then leaves without Model.close, which has that wait)
}
