//! A stream's state between HIP and the card, and from rank 0 to rank 1: the same bytes on both sides, never converted.
const std = @import("std");
const gpu = @import("gpu");
const api = @import("api.zig");
const prompt = @import("../prompt.zig");
const slab = api.slab;
const Side = api.Side;
const Move = api.state.Move;

// OWNER: HIP from a slot's fill_begin on, the card from the stream's first round on. Both ranks keep Side.slots alike.

// Positions below a stream's cache length never change again, so hip_to only grows and toHip sends a pool row once.

comptime {
    api.same(@This(), api.state);
    std.debug.assert(slab.state_bufs == 2 and slab.state_step >= slab.image_bytes_pass);
}

// ---- who owns a slot (both ranks, at the same frames) ----

/// In Model.fillBegin: what follows writes HIP's state of the slot (a prompt's chunks, a restore, a resume from disk).
pub fn hipOwns(s: *Side, slot: usize) void {
    s.slots[slot] = .{};
}

/// The card has the slot, and HIP's pool rows are current for the stream's positions [0, to): the open pair apart.
fn cardOwns(s: *Side, slot: usize, base: usize, to: usize) void {
    s.slots[slot] = .{ .owner = .card, .base = base, .hip_to = to & ~@as(usize, 1) };
}

/// Both ranks, after describe and before publish: every stream of the round that HIP still owns goes to the card.
pub fn beforeRound(s: *Side, e: *const prompt.Engine, cs: *const prompt.Caches, rings: []const u64, d: *const slab.Desc, pass_rings: []const u64) anyerror!void {
    for ([_]bool{ false, true }) |move| for (0..d.rows) |i| {
        if (i > 0 and d.slot[i] == d.slot[i - 1]) continue; // (a window's rows lie together)
        const slot = std.math.cast(usize, d.slot[i]) orelse return error.BadRound;
        const base = std.math.cast(usize, d.base[i]) orelse return error.BadRound;
        const start = std.math.cast(usize, d.pos[i]) orelse return error.BadRound;
        if (slot >= @min(cs.slots, s.slots.len) or base % 2 != 0) return error.BadRound;
        const have = s.slots[slot];
        if (have.owner == .card) {
            // a round that starts below what HIP was given would rewrite rows a kept state counts on
            if (have.base != base or start < have.hip_to) return error.BadRound;
        } else if (move) {
            if (s.rank == 0) try toCard(s, e, cs, rings, slot, base, 0, start, pass_rings) else cardOwns(s, slot, base, start);
        }
    };
}

/// Both ranks, in snapSave after its frame, before Model.snapCopy: HIP's state of a card's slot current for [0, at).
pub fn beforeSave(s: *Side, e: *const prompt.Engine, cs: *const prompt.Caches, rings: []const u64, slot: usize, at: usize, pass_rings: []const u64) anyerror!void {
    if (slot >= s.slots.len) return error.BadSlot;
    const have = s.slots[slot];
    if (have.owner == .hip) return;
    if (s.rank != 0) return follow(s, e, cs, rings, slot, pass_rings);
    return toHip(s, e, cs, rings, slot, have.base, @min(have.hip_to, at & ~@as(usize, 1)), at, pass_rings);
}

// ---- the moves ----

pub fn toCard(s: *Side, e: *const prompt.Engine, cs: *const prompt.Caches, rings: []const u64, slot: usize, base: usize, from: usize, to: usize, pass_rings: []const u64) anyerror!void {
    var x: Copy = .{ .s = s, .e = e, .cs = cs, .rings = rings, .pass_rings = pass_rings, .m = .{ .slot = slot, .base = base, .from = from, .to = to } };
    x.out() catch |err| return x.gaveUp("to the card", err);
    cardOwns(s, slot, base, to);
}

pub fn toHip(s: *Side, e: *const prompt.Engine, cs: *const prompt.Caches, rings: []const u64, slot: usize, base: usize, from: usize, to: usize, pass_rings: []const u64) anyerror!void {
    var x: Copy = .{ .s = s, .e = e, .cs = cs, .rings = rings, .pass_rings = pass_rings, .m = .{ .slot = slot, .base = base, .from = from, .to = to } };
    x.back() catch |err| return x.gaveUp("back from the card", err);
    x.current();
}

pub fn follow(s: *Side, e: *const prompt.Engine, cs: *const prompt.Caches, rings: []const u64, slot: usize, pass_rings: []const u64) anyerror!void {
    var x: Copy = .{ .s = s, .e = e, .cs = cs, .rings = rings, .pass_rings = pass_rings, .m = .{ .slot = slot, .base = 0, .from = 0, .to = 0 } };
    x.take(slot) catch |err| return x.gaveUp("from rank 0", err);
    x.current();
}

/// A move's messages: site.group is the kind, site.layer counts pieces (mod 256), so one out of step is a Mismatch.
const What = enum(u8) { move = 0, image = 1, rows = 2 };

/// A move: piece 0 is the slot's image, the others pool rows of [from, to). Piece i goes through staging buffer i % 2.
const Copy = struct {
    s: *Side,
    e: *const prompt.Engine,
    cs: *const prompt.Caches,
    rings: []const u64,
    pass_rings: []const u64 = &.{},
    m: Move,
    i: usize = 0, // the piece in hand (the log line's)

    const Way = enum { from_hip, to_hip };

    fn out(x: *Copy) !void {
        try x.check();
        const card = x.s.card orelse return error.NoCard;
        const n = x.pieces();
        try x.hip(.from_hip, 0);
        for (0..n) |i| {
            x.i = i;
            try x.wait(); // piece i is in its buffer; the one after it fills the other buffer while the card reads this one
            if (i + 1 < n) try x.hip(.from_hip, i + 1);
            try x.onCard(card, .to_card, i);
        }
    }

    fn back(x: *Copy) !void {
        try x.check();
        const card = x.s.card orelse return error.NoCard;
        const have = x.s.slots[x.m.slot];
        // from past hip_to would leave rows that neither side sent
        if (have.owner != .card or have.base != x.m.base or x.m.from > have.hip_to) return error.BadMove;
        try x.s.link.push(site(.move, 0), std.mem.asBytes(&x.m));
        for (0..x.pieces()) |i| {
            x.i = i;
            if (i >= slab.state_bufs) try x.wait(); // HIP has read this buffer's piece before
            try x.onCard(card, .from_card, i);
            try x.hip(.to_hip, i);
            try x.s.link.push(x.siteOf(i), try x.bytes(i)); // (HIP and the link both only read it)
        }
        try x.wait();
    }

    fn take(x: *Copy, slot: usize) !void {
        var m: Move = undefined;
        try x.s.link.pull(site(.move, 0), std.mem.asBytes(&m));
        if (m.slot != slot) return error.Mismatch;
        x.m = m;
        try x.check();
        const have = x.s.slots[slot];
        if (have.owner != .card or have.base != m.base or m.from > have.hip_to) return error.Mismatch;
        for (0..x.pieces()) |i| {
            x.i = i;
            if (i >= slab.state_bufs) try x.wait();
            try x.s.link.pull(x.siteOf(i), try x.bytes(i));
            try x.hip(.to_hip, i);
        }
        try x.wait();
    }

    fn check(x: *const Copy) !void {
        const m = x.m;
        if (x.s.mem.failed()) return error.CollectiveFailed; // (nothing goes on after a fault)
        if (m.slot >= @min(x.cs.slots, x.s.slots.len) or m.base % 2 != 0 or m.from % 2 != 0 or m.from > m.to) return error.BadMove;
        if (m.base > x.cs.cap or m.to > x.cs.cap - m.base) return error.BadMove;
        // the engine's shapes are the slab's (a wrong one would shift every row after it)
        if (x.rings.len != slab.layers or x.e.ringBytes() != slab.ring_bytes) return error.BadShape;
        // the pass-1 rings: none (a stock image) or the whole core (the loop's); the card's flag must agree
        if (x.pass_rings.len != 0 and x.pass_rings.len != slab.pass_layers) return error.BadShape;
        for (x.cs.comp_codes[0..slab.layers], x.cs.idx_codes[0..slab.layers], x.cs.raw_kv[0..slab.layers], 0..) |c, k, r, l| {
            const p = std.mem.indexOfScalar(u8, &slab.pool_layers, @intCast(l));
            const pair = if (p) |j| slab.pool_ratio[j] == 2 else false;
            if ((c != 0) != (p != null) or (k != 0) != (p != null) or (r != 0) != pair) return error.BadShape;
        }
    }

    fn current(x: *const Copy) void {
        const have = &x.s.slots[x.m.slot];
        have.hip_to = @max(have.hip_to, x.m.to & ~@as(u64, 1));
    }

    fn pieces(x: *const Copy) usize {
        return 1 + (std.math.divCeil(usize, x.m.to - x.m.from, slab.piece_positions) catch unreachable);
    }

    /// Piece i's positions (i >= 1).
    fn span(x: *const Copy, i: usize) [2]usize {
        const a = x.m.from + (i - 1) * slab.piece_positions;
        return .{ a, @min(a + slab.piece_positions, x.m.to) };
    }

    fn site(what: What, i: usize) slab.Site {
        return .{ .kind = .state, .group = @backingInt(what), .step = @truncate(i) };
    }

    fn siteOf(_: *const Copy, i: usize) slab.Site {
        return site(if (i == 0) .image else .rows, i);
    }

    fn staging(x: *const Copy, i: usize) []u8 {
        return x.s.mem.mem[slab.state_off + (i % slab.state_bufs) * slab.state_step ..][0..slab.state_step];
    }

    /// The image's bytes: the stock layout, or the loop's with its pass-1 rings (check enforces 0 or all).
    fn imageLen(x: *const Copy) usize {
        return slab.imageBytes(x.pass_rings.len);
    }

    /// The bytes of piece i in its buffer.
    fn bytes(x: *const Copy, i: usize) ![]u8 {
        if (i == 0) return x.staging(i)[0..x.imageLen()];
        const p = x.span(i);
        var sp: [slab.pool_spans]slab.PoolSpan = undefined;
        return x.staging(i)[0..try slab.poolSpans(x.m.base, p[0], p[1], &sp)];
    }

    fn onCard(x: *const Copy, card: api.Card, dir: api.Card.Dir, i: usize) !void {
        const buf = i % slab.state_bufs;
        if (i == 0) return card.image(dir, x.m.slot, buf);
        const p = x.span(i);
        return card.pool(dir, x.m.base, p[0], p[1], buf);
    }

    /// Piece i between HIP's memory and its buffer, queued on the engine's stream.
    fn hip(x: *const Copy, way: Way, i: usize) !void {
        const buf = x.staging(i);
        if (i > 0) {
            const p = x.span(i);
            var sp: [slab.pool_spans]slab.PoolSpan = undefined;
            _ = try slab.poolSpans(x.m.base, p[0], p[1], &sp);
            for (sp) |r| {
                const l = slab.pool_layers[r.pool];
                const planes = [_]u64{ x.cs.comp_codes[l], x.cs.comp_scales[l], x.cs.idx_codes[l], x.cs.idx_scales[l] };
                try x.copy(way, planes[r.plane] + r.first * slab.plane_row[r.plane], buf[r.off..][0..r.len]);
            }
            return;
        }
        var at: usize = 0;
        for (x.rings) |r| {
            try x.copy(way, r + x.m.slot * slab.ring_bytes, buf[at..][0..slab.ring_bytes]);
            at += slab.ring_bytes;
        }
        for (x.pass_rings) |r| {
            try x.copy(way, r + x.m.slot * slab.ring_bytes, buf[at..][0..slab.ring_bytes]);
            at += slab.ring_bytes;
        }
        for (slab.pool_layers, slab.pool_ratio) |l, ratio| {
            if (ratio != 2) continue;
            for ([_]u64{ x.cs.raw_kv[l], x.cs.raw_score[l] }) |p| {
                try x.copy(way, p + x.m.slot * slab.raw_bytes, buf[at..][0..slab.raw_bytes]);
                at += slab.raw_bytes;
            }
        }
        std.debug.assert(at == x.imageLen());
    }

    /// Both are the driver's copies for pinned host memory, which the registered slab is.
    fn copy(x: *const Copy, way: Way, dev: u64, host: []u8) !void {
        switch (way) {
            .to_hip => try gpu.uploadPinned(x.e.d, x.e.s, dev, host),
            .from_hip => {
                const b: gpu.DeviceBuffer = .{ .d = x.e.d, .ptr = dev, .len = host.len };
                try b.downloadAsync(0, host, x.e.s.handle);
            },
        }
    }

    fn wait(x: *const Copy) !void {
        try gpu.synchronizeFor(x.e.s, x.s.mem.at(slab.Head, slab.head_off).wait_ns);
    }

    /// Nothing of the move runs any more when it returns, or Side.hung is set.
    fn gaveUp(x: *const Copy, what: []const u8, err: anyerror) error{CollectiveFailed} {
        const why: slab.Why = switch (err) {
            error.Timeout => .timeout,
            error.Mismatch, error.BadMove, error.BadShape => .mismatch,
            else => .driver,
        };
        const m = x.m;
        x.s.mem.fail(.host, .{ .why = why, .at = .state, .group = @truncate(m.slot), .step = @truncate(x.i) });
        x.s.link.abort();
        // copies queued before the error still use the slab
        x.wait() catch {
            x.s.hung = true;
        };
        std.log.warn("dsv41: rank {d}: slot {d}'s state {s} failed at piece {d} (extent {d}, positions {d} to {d}): {s}", .{ x.s.rank, m.slot, what, x.i, m.base, m.from, m.to, @errorName(err) });
        return error.CollectiveFailed;
    }
};
