//! The encoder's half of a stream's state around a prompt chunk on the card: rings 0 to 19, raw stores, pools 2, 8, 14.

// Between chunks HIP's state is whole on both ranks and is the one that counts. Side.lent says what the card has too.

// lend sends what is missing, mirror brings a chunk's rows back. Both use the decode slab's two staging buffers.

// Neither touches pool 20 or rings 20 to 39: HIP writes those itself, and the card gets them with the first round.

// Any chunk here replaces all 144 ring rows and all 64 raw rows, so mirror's image is whole.

// lend: rank 0 copies, rank 1 only notes it. mirror: rank 0 pushes each piece, rank 1 pulls it, in the same order.

// A failure ends the pair (error.CollectiveFailed, one log line), with the host's fault in both slabs.

const std = @import("std");
const gpu = @import("gpu");
const api = @import("api.zig");
const fill = @import("fill_api.zig");
const prompt = @import("../prompt.zig");
const slab = api.slab;
const fs = fill.slab;
const Side = fill.Side;

comptime {
    api.same(@This(), fill.state);
    std.debug.assert(slab.state_bufs == 2 and slab.state_step >= fs.encoder_image_bytes);
}

pub fn forget(s: *Side, slot: usize) void {
    if (slot < s.lent.len) s.lent[slot] = .{};
}

pub fn lend(s: *Side, e: *const prompt.Engine, cs: *const prompt.Caches, rings: []const u64, slot: usize, base: usize, upto: usize) anyerror!void {
    var x: Move = .{ .s = s, .e = e, .cs = cs, .rings = rings, .slot = slot, .base = base, .from = 0, .to = upto };
    x.check() catch |err| return x.gaveUp("to the card", err);
    const have = s.lent[slot];
    if (have.base == base and have.upto == upto) return;
    // rows below what the card had never change while the slot is not forgotten; the image does with every chunk on HIP
    if (have.base == base and have.upto < upto) x.from = have.upto & ~@as(usize, 1);
    if (s.base.rank == 0 and upto > 0) x.out() catch |err| return x.gaveUp("to the card", err);
    s.lent[slot] = .{ .base = base, .upto = upto };
}

pub fn mirror(s: *Side, e: *const prompt.Engine, cs: *const prompt.Caches, rings: []const u64, slot: usize, base: usize, from: usize, to: usize) anyerror!void {
    var x: Move = .{ .s = s, .e = e, .cs = cs, .rings = rings, .slot = slot, .base = base, .from = from, .to = to };
    x.check() catch |err| return x.gaveUp("back from the card", err);
    (if (s.base.rank == 0) x.back() else x.take()) catch |err| return x.gaveUp("back from the card", err);
    s.lent[slot] = .{ .base = base, .upto = to };
}

/// The link messages' site.group, apart from state.zig's (0 to 2); site.layer counts the pieces (mod 256).
const What = enum(u8) { image = 3, rows = 4 };

/// A move in progress: piece 0 is the image, the others the pool rows of [from, to), piece_positions at a time.

/// Piece i passes through staging buffer i % 2.
const Move = struct {
    s: *Side,
    e: *const prompt.Engine,
    cs: *const prompt.Caches,
    rings: []const u64,
    slot: usize,
    base: usize,
    from: usize,
    to: usize,
    i: usize = 0, // the piece in hand (the log line's)

    const Way = enum { from_hip, to_hip };

    fn out(x: *Move) !void {
        const card = x.s.card orelse return error.NoCard;
        const n = x.pieces();
        try x.hip(.from_hip, 0);
        for (0..n) |i| {
            x.i = i;
            try x.wait(); // piece i is in its buffer; the next fills the other one while the card reads this
            if (i + 1 < n) try x.hip(.from_hip, i + 1);
            try x.onCard(card, .to_card, i);
        }
    }

    fn back(x: *Move) !void {
        const card = x.s.card orelse return error.NoCard;
        for (0..x.pieces()) |i| {
            x.i = i;
            if (i >= slab.state_bufs) try x.wait(); // HIP has read this buffer's piece before
            try x.onCard(card, .from_card, i);
            try x.hip(.to_hip, i);
            try x.s.base.link.push(site(i), try x.bytes(i)); // (HIP and the link both only read it)
        }
        try x.wait();
    }

    fn take(x: *Move) !void {
        for (0..x.pieces()) |i| {
            x.i = i;
            if (i >= slab.state_bufs) try x.wait();
            try x.s.base.link.pull(site(i), try x.bytes(i));
            try x.hip(.to_hip, i);
        }
        try x.wait();
    }

    fn check(x: *const Move) !void {
        if (x.s.base.mem.failed() or x.s.mem.s.failed()) return error.CollectiveFailed; // (nothing goes on after a fault)
        if (x.slot >= @min(x.cs.slots, x.s.lent.len) or x.base % 2 != 0 or x.from % 2 != 0 or x.from > x.to) return error.BadMove;
        if (x.base > x.cs.cap or x.to > x.cs.cap - x.base) return error.BadMove;
        // the engine's shapes are the slab's (a wrong one would shift every row after it)
        if (x.rings.len != slab.layers or x.e.ringBytes() != slab.ring_bytes) return error.BadShape;
        for (0..fs.layers) |l| {
            const pool = std.mem.indexOfScalar(u8, slab.pool_layers[0..fs.encoder_pools], @intCast(l)) != null;
            for ([_]u64{ x.cs.comp_codes[l], x.cs.comp_scales[l], x.cs.idx_codes[l], x.cs.idx_scales[l], x.cs.raw_kv[l], x.cs.raw_score[l] }) |p| if ((p != 0) != pool) return error.BadShape;
        }
    }

    fn pieces(x: *const Move) usize {
        return 1 + (std.math.divCeil(usize, x.to - x.from, slab.piece_positions) catch unreachable);
    }

    /// Piece i's positions (i >= 1).
    fn span(x: *const Move, i: usize) [2]usize {
        const a = x.from + (i - 1) * slab.piece_positions;
        return .{ a, @min(a + slab.piece_positions, x.to) };
    }

    fn site(i: usize) slab.Site {
        return .{ .kind = .state, .group = @backingInt(if (i == 0) What.image else .rows), .step = @truncate(i) };
    }

    fn staging(x: *const Move, i: usize) []u8 {
        return x.s.base.mem.mem[slab.state_off + (i % slab.state_bufs) * slab.state_step ..][0..slab.state_step];
    }

    /// The bytes of piece i in its buffer.
    fn bytes(x: *const Move, i: usize) ![]u8 {
        if (i == 0) return x.staging(i)[0..fs.encoder_image_bytes];
        const p = x.span(i);
        var sp: [slab.pool_spans]slab.PoolSpan = undefined;
        return x.staging(i)[0..try fs.encoderPoolSpans(x.base, p[0], p[1], &sp)];
    }

    fn onCard(x: *const Move, card: fill.Card, dir: api.Card.Dir, i: usize) !void {
        const buf = i % slab.state_bufs;
        if (i == 0) return card.image(dir, x.slot, buf);
        const p = x.span(i);
        return card.pool(dir, x.base, p[0], p[1], buf);
    }

    /// Piece i between HIP's memory and its buffer, queued on the engine's stream.
    fn hip(x: *const Move, way: Way, i: usize) !void {
        const buf = x.staging(i);
        if (i > 0) {
            const p = x.span(i);
            var sp: [slab.pool_spans]slab.PoolSpan = undefined;
            _ = try fs.encoderPoolSpans(x.base, p[0], p[1], &sp);
            for (sp[0..fs.encoder_spans]) |r| {
                if (r.len == 0) continue; // (a last piece of one position: its pair is open)
                const l = slab.pool_layers[r.pool];
                const planes = [_]u64{ x.cs.comp_codes[l], x.cs.comp_scales[l], x.cs.idx_codes[l], x.cs.idx_scales[l] };
                try x.copy(way, planes[r.plane] + r.first * slab.plane_row[r.plane], buf[r.off..][0..r.len]);
            }
            return;
        }
        var at: usize = 0;
        for (x.rings[0..fs.layers]) |r| {
            try x.copy(way, r + x.slot * slab.ring_bytes, buf[at..][0..slab.ring_bytes]);
            at += slab.ring_bytes;
        }
        for (slab.pool_layers[0..fs.encoder_pools]) |l| for ([_]u64{ x.cs.raw_kv[l], x.cs.raw_score[l] }) |p| {
            try x.copy(way, p + x.slot * slab.raw_bytes, buf[at..][0..slab.raw_bytes]);
            at += slab.raw_bytes;
        };
        std.debug.assert(at == fs.encoder_image_bytes);
    }

    /// Both are the driver's copies for pinned host memory, which the registered slab is.
    fn copy(x: *const Move, way: Way, dev: u64, host: []u8) !void {
        switch (way) {
            .to_hip => try gpu.uploadPinned(x.e.d, x.e.s, dev, host),
            .from_hip => {
                const b: gpu.DeviceBuffer = .{ .d = x.e.d, .ptr = dev, .len = host.len };
                try b.downloadAsync(0, host, x.e.s.handle);
            },
        }
    }

    fn wait(x: *const Move) !void {
        try gpu.synchronizeFor(x.e.s, x.s.base.mem.at(slab.Head, slab.head_off).wait_ns);
    }

    /// As state.zig's: nothing of the move runs any more when it returns, or api.Side.hung is set.
    fn gaveUp(x: *const Move, what: []const u8, err: anyerror) error{CollectiveFailed} {
        const why: slab.Why = switch (err) {
            error.Timeout => .timeout,
            error.PeerLost => .peer,
            error.Mismatch, error.BadMove, error.BadShape => .mismatch,
            error.CollectiveFailed => .stopped,
            else => .driver,
        };
        const f: slab.Fault = .{ .why = why, .at = .state, .group = @truncate(x.slot), .step = @truncate(x.i) };
        for ([_]slab.Slab{ x.s.base.mem, x.s.mem.s }) |m| m.fail(.host, f);
        x.s.base.link.abort();
        // copies queued before the error still use the slab
        x.wait() catch {
            x.s.base.hung = true;
        };
        std.log.warn("dsv41: rank {d}: slot {d}'s encoder state {s} failed at piece {d} (extent {d}, positions {d} to {d}): {s}", .{ x.s.base.rank, x.slot, what, x.i, x.base, x.from, x.to, @errorName(err) });
        return error.CollectiveFailed;
    }
};
