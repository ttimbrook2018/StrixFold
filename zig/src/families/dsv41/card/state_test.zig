//! state.zig over host memory, no GPU: the copies are memcpy, at once or late (which shows a missing wait).
const std = @import("std");
const gpu = @import("gpu");
const api = @import("api.zig");
const state = @import("state.zig");
const prompt = @import("../prompt.zig");
const model = @import("../model.zig");
const Config = @import("../config.zig").Config;
const slab = api.slab;
const t = std.testing;
const gpa = std.heap.c_allocator;
extern "c" fn memcmp(a: [*]const u8, b: [*]const u8, n: usize) c_int; // (std.mem's compare is slow in Debug)

pub const streams = 4;
pub const cap = 4 * slab.piece_positions;
const gap = 4096; // between any two stores

/// One processor's stores, laid out as Caches.init's list with gaps; `shift` moves them, so no two processors agree.
pub const Mem = struct {
    bytes: []align(4096) u8,
    rings: [slab.layers]u64 = undefined,
    pass: [slab.pass_layers]u64 = undefined,
    raw: [3][2]u64 = undefined,
    pool: [4][4]u64 = undefined,

    pub fn init(shift: usize) !Mem {
        var m: Mem = .{ .bytes = undefined };
        for (0..2) |pass| {
            const zero: u64 = if (pass == 0) 0 else @intFromPtr(m.bytes.ptr);
            var at: usize = gap * (1 + shift);
            for (&m.rings) |*r| place(r, zero, &at, streams * slab.ring_bytes);
            for (&m.pass) |*r| place(r, zero, &at, streams * slab.pass_ring_bytes);
            for (&m.raw) |*l| for (l) |*r| place(r, zero, &at, streams * slab.raw_bytes);
            for (&m.pool, slab.pool_ratio) |*l, ratio| for (l, slab.plane_row) |*r, row| place(r, zero, &at, (cap / @as(usize, ratio) + 2) * row);
            if (pass == 0) m.bytes = try gpa.alignedAlloc(u8, .fromByteUnits(4096), at);
        }
        return m;
    }

    fn place(to: *u64, zero: u64, at: *usize, n: usize) void {
        to.* = zero + at.*;
        at.* = std.mem.alignForward(usize, at.* + n + gap, 64);
    }

    /// Random bytes that repeat after a prime: no row looks like the one a row, a slot or a store further.
    pub fn noise(m: Mem, seed: u64) void {
        var some: [262147]u8 = undefined;
        var rng: std.Random.DefaultPrng = .init(seed);
        rng.random().bytes(&some);
        var at: usize = 0;
        while (at < m.bytes.len) : (at += some.len) @memcpy(m.bytes[at..][0..@min(some.len, m.bytes.len - at)], some[0..@min(some.len, m.bytes.len - at)]);
    }

    fn caches(m: *const Mem) prompt.Caches {
        var cs: prompt.Caches = .{ .cap = cap, .slots = streams };
        for (slab.pool_layers, m.pool, 0..) |l, p, i| {
            cs.comp_codes[l], cs.comp_scales[l], cs.idx_codes[l], cs.idx_scales[l] = p;
            if (i < 3) cs.raw_kv[l], cs.raw_score[l] = m.raw[i];
        }
        return cs;
    }
};

pub fn ptr(a: u64) [*]u8 {
    return @ptrFromInt(a);
}

/// What a move may change in `dst`, by setGlue's formulas: the slot's image, and the rows of whole pairs in [from, to).
pub fn expectMove(dst: *const Mem, src: *const Mem, slot: usize, base: usize, from: usize, to: usize) void {
    expectMovePass(dst, src, slot, base, from, to, false);
}

/// The same, with the pass-1 rings' rows when the move carries them (a loop resident's image).
pub fn expectMovePass(dst: *const Mem, src: *const Mem, slot: usize, base: usize, from: usize, to: usize, pass: bool) void {
    for (dst.rings, src.rings) |d, s| for (0..144) |r| {
        const o = (slot * 144 + r) * 1024;
        @memcpy(ptr(d + o)[0..1024], ptr(s + o));
    };
    if (pass) for (dst.pass, src.pass) |d, s| for (0..144) |r| {
        const o = (slot * 144 + r) * 1024;
        @memcpy(ptr(d + o)[0..1024], ptr(s + o));
    };
    for (dst.raw, src.raw) |dl, sl| for (dl, sl) |d, s| for (0..64) |r| {
        const o = (slot * 64 + r) * 2048;
        @memcpy(ptr(d + o)[0..2048], ptr(s + o));
    };
    for (dst.pool, src.pool, [_]usize{ 2, 2, 2, 1 }) |dl, sl, ratio| for (dl, sl, [_]usize{ 256, 32, 64, 4 }) |d, s, row| {
        var p = from;
        while (p + ratio <= to) : (p += ratio) {
            const o = (base + p) / ratio * row;
            @memcpy(ptr(d + o)[0..row], ptr(s + o));
        }
    };
}

/// The driver's calls the moves make, over host memory.
pub const Drv = struct {
    const Op = struct { dst: u64, src: u64, n: usize };
    pub var late = false;
    pub var dead = false; // the stream never finishes
    pub var fail_at: ?usize = null; // this copy is refused
    pub var calls: usize = 0;
    var ops: std.ArrayList(Op) = .empty;

    fn put(dst: u64, src: u64, n: usize) c_int {
        defer calls += 1;
        if (fail_at == calls) return gpu.abi.error_not_ready; // (the one result Driver.check does not log)
        if (late) ops.append(gpa, .{ .dst = dst, .src = src, .n = n }) catch return 2 else @memcpy(ptr(dst)[0..n], ptr(src));
        return 0;
    }
    fn ask() bool {
        if (dead) return false;
        const n = @min(7, ops.items.len);
        for (ops.items[0..n]) |o| @memcpy(ptr(o.dst)[0..o.n], ptr(o.src));
        ops.replaceRangeAssumeCapacity(0, n, &.{});
        return ops.items.len == 0;
    }
    pub fn reset(is_late: bool) void {
        ops.clearRetainingCapacity();
        late, dead, fail_at, calls = .{ is_late, false, null, 0 };
    }

    const Hip = struct {
        fn copy(dst: ?*anyopaque, src: ?*anyopaque, n: usize, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
            return put(@intFromPtr(dst), @intFromPtr(src), n);
        }
        fn query(_: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
            return if (ask()) 0 else gpu.abi.error_not_ready;
        }
    };
    const Cuda = struct {
        fn up(dst: gpu.abi.DevicePtr, src: ?*const anyopaque, n: usize, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
            return put(dst, @intFromPtr(src), n);
        }
        fn down(dst: ?*anyopaque, src: gpu.abi.DevicePtr, n: usize, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
            return put(@intFromPtr(dst), src, n);
        }
        fn across(dst: gpu.abi.DevicePtr, src: gpu.abi.DevicePtr, n: usize, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
            return put(dst, src, n);
        }
    };
    fn driver() gpu.Driver {
        var d: gpu.Driver = undefined;
        if (gpu.backend == .hip) {
            d.api.hipMemcpyHtoDAsync = Hip.copy;
            d.api.hipMemcpyDtoHAsync = Hip.copy;
            d.api.hipMemcpyDtoDAsync = Hip.copy;
            d.api.hipStreamQuery = Hip.query;
        } else {
            d.api.cuMemcpyHtoDAsync_v2 = Cuda.up;
            d.api.cuMemcpyDtoHAsync_v2 = Cuda.down;
            d.api.cuMemcpyDtoDAsync_v2 = Cuda.across;
            d.api.cuStreamQuery = Hip.query;
        }
        return d;
    }
};

/// The waits' limit: a busy machine takes tens of milliseconds for a move of a debug build.
pub const limit = std.time.ns_per_s;

/// Both ranks: rank 0's HIP memory and card, rank 1's HIP memory, a slab each, the link a queue between them.
pub const Pair = struct {
    d: gpu.Driver,
    c: Config,
    e: prompt.Engine,
    hip: [2]Mem,
    card: Mem,
    cs: [2]prompt.Caches,
    side: [2]api.Side,
    wire: std.ArrayList(u8) = .empty,
    msgs: std.ArrayList(struct { site: slab.Site, len: usize }) = .empty,
    pushes: usize = 0,
    ops: usize = 0,
    aborts: usize = 0,
    fail_push: ?usize = null,
    fail_card: ?usize = null,
    pass: bool = false, // the slot image carries the pass-1 rings (the fake card's CardOptions.pass_rings)

    pub fn init(p: *Pair) !void {
        p.* = .{ .d = Drv.driver(), .c = undefined, .e = undefined, .hip = .{ try Mem.init(0), try Mem.init(2) }, .card = try Mem.init(1), .cs = undefined, .side = undefined };
        p.c.window = 128;
        p.c.head_dim = 512;
        p.c.layers = slab.layers;
        p.e.d = &p.d;
        p.e.c = &p.c;
        p.e.s = .{ .d = &p.d, .handle = null };
        for (&p.side, &p.cs, &p.hip, 0..) |*s, *cs, *h, r| {
            cs.* = h.caches();
            const mem = try api.Slab.map();
            mem.init(@intCast(r), limit);
            s.* = .{
                .gpa = gpa,
                .rank = @intCast(r),
                .mem = mem,
                .hip = 0,
                .kernels = undefined,
                .link = .{ .ptr = p, .vtable = &.{ .begin = undefined, .finish = undefined, .push = push, .pull = pull, .abort = abort, .close = undefined } },
                .card = if (r == 0) .{ .ptr = p, .vtable = &.{ .queueRound = undefined, .finish = undefined, .check = undefined, .logits = undefined, .image = image, .pool = pool, .close = undefined } } else null,
            };
        }
        p.reset(false);
    }

    pub fn deinit(p: *Pair) void {
        for (&p.side) |*s| s.mem.unmap();
        for ([_]Mem{ p.hip[0], p.hip[1], p.card }) |m| gpa.free(m.bytes);
        p.wire.deinit(gpa);
        p.msgs.deinit(gpa);
    }

    pub fn reset(p: *Pair, late: bool) void {
        Drv.reset(late);
        p.wire.clearRetainingCapacity();
        p.msgs.clearRetainingCapacity();
        p.pushes, p.ops, p.aborts = .{ 0, 0, 0 };
        p.fail_push, p.fail_card = .{ null, null };
        for (&p.side, 0..) |*s, r| {
            s.mem.init(@intCast(r), limit);
            s.slots = @splat(.{});
            s.hung = false;
        }
    }

    fn push(o: *anyopaque, site: slab.Site, bytes: []const u8) @import("../coll.zig").Error!void {
        const p: *Pair = @ptrCast(@alignCast(o));
        defer p.pushes += 1;
        if (p.fail_push == p.pushes) return error.PeerLost;
        p.wire.appendSlice(gpa, bytes) catch return error.CollectiveFailed;
        p.msgs.append(gpa, .{ .site = site, .len = bytes.len }) catch return error.CollectiveFailed;
    }

    fn pull(o: *anyopaque, site: slab.Site, out: []u8) @import("../coll.zig").Error!void {
        const p: *Pair = @ptrCast(@alignCast(o));
        if (p.msgs.items.len == 0) return error.Timeout;
        const m = p.msgs.orderedRemove(0);
        if (m.site != site or m.len != out.len) return error.Mismatch;
        @memcpy(out, p.wire.items[0..m.len]);
        p.wire.replaceRangeAssumeCapacity(0, m.len, &.{});
    }

    fn abort(o: *anyopaque) void {
        const p: *Pair = @ptrCast(@alignCast(o));
        p.aborts += 1;
    }

    pub fn staging(p: *Pair, buf: usize) [*]u8 {
        return p.side[0].mem.mem.ptr + slab.state_off + buf * slab.state_step;
    }

    pub fn move(dir: api.Card.Dir, card: u64, host: [*]u8, n: usize) void {
        if (dir == .to_card) @memcpy(ptr(card)[0..n], host) else @memcpy(host[0..n], ptr(card));
    }

    fn image(o: *anyopaque, dir: api.Card.Dir, slot: usize, buf: usize) anyerror!void {
        const p: *Pair = @ptrCast(@alignCast(o));
        defer p.ops += 1;
        if (p.fail_card == p.ops) return error.DeviceFault;
        var h = p.staging(buf);
        for (p.card.rings) |r| {
            move(dir, r + slot * slab.ring_bytes, h, slab.ring_bytes);
            h += slab.ring_bytes;
        }
        if (p.pass) for (p.card.pass) |r| {
            move(dir, r + slot * slab.ring_bytes, h, slab.ring_bytes);
            h += slab.ring_bytes;
        };
        for (p.card.raw) |l| for (l) |r| {
            move(dir, r + slot * slab.raw_bytes, h, slab.raw_bytes);
            h += slab.raw_bytes;
        };
    }

    fn pool(o: *anyopaque, dir: api.Card.Dir, base: usize, from: usize, to: usize, buf: usize) anyerror!void {
        const p: *Pair = @ptrCast(@alignCast(o));
        defer p.ops += 1;
        if (p.fail_card == p.ops) return error.DeviceFault;
        var sp: [slab.pool_spans]slab.PoolSpan = undefined;
        _ = try slab.poolSpans(base, from, to, &sp);
        for (sp) |r| move(dir, p.card.pool[r.pool][r.plane] + r.first * slab.plane_row[r.plane], p.staging(buf) + r.off, r.len);
    }

    fn toCard(p: *Pair, slot: usize, base: usize, from: usize, to: usize) !void {
        const pr: []const u64 = if (p.pass) p.hip[0].pass[0..] else &.{};
        try state.toCard(&p.side[0], &p.e, &p.cs[0], &p.hip[0].rings, slot, base, from, to, pr);
    }
    fn toHip(p: *Pair, slot: usize, base: usize, from: usize, to: usize) !void {
        const pr: []const u64 = if (p.pass) p.hip[0].pass[0..] else &.{};
        try state.toHip(&p.side[0], &p.e, &p.cs[0], &p.hip[0].rings, slot, base, from, to, pr);
    }
    fn follow(p: *Pair, slot: usize) !void {
        const pr: []const u64 = if (p.pass) p.hip[1].pass[0..] else &.{};
        try state.follow(&p.side[1], &p.e, &p.cs[1], &p.hip[1].rings, slot, pr);
    }
    /// Both sides as after a stream's first round at `to`, nothing copied.
    fn own(p: *Pair, slot: usize, base: usize, to: usize) void {
        for (&p.side) |*s| s.slots[slot] = .{ .owner = .card, .base = base, .hip_to = to };
    }
};

/// A copy of a memory's bytes, with the addresses of its stores in the copy.
pub fn twin(m: *const Mem) !Mem {
    var c = m.*;
    c.bytes = try gpa.alignedAlloc(u8, .fromByteUnits(4096), m.bytes.len);
    @memcpy(c.bytes, m.bytes);
    const o = @intFromPtr(c.bytes.ptr) -% @intFromPtr(m.bytes.ptr);
    for (&c.rings) |*r| r.* +%= o;
    for (&c.pass) |*r| r.* +%= o;
    for (&c.raw) |*l| for (l) |*r| {
        r.* +%= o;
    };
    for (&c.pool) |*l| for (l) |*r| {
        r.* +%= o;
    };
    return c;
}

pub fn expectSame(want: *const Mem, got: *const Mem) !void {
    if (memcmp(want.bytes.ptr, got.bytes.ptr, want.bytes.len) == 0) return;
    const at = std.mem.indexOfDiff(u8, want.bytes, got.bytes).?;
    std.debug.print("the first wrong byte is at {d} of {d}\n", .{ at, want.bytes.len });
    return error.WrongBytes;
}

const Case = struct { slot: usize, base: usize, from: usize, to: usize };
/// Ring wraps, open pairs, no rows at all, one piece, a piece and one position, three pieces, the pool's end.
const cases = [_]Case{
    .{ .slot = 0, .base = 0, .from = 0, .to = 0 },
    .{ .slot = 3, .base = 2, .from = 0, .to = 1 },
    .{ .slot = 1, .base = 2048, .from = 0, .to = 143 },
    .{ .slot = 2, .base = 4096, .from = 142, .to = 144 },
    .{ .slot = 0, .base = 6144, .from = 128, .to = 145 },
    .{ .slot = 1, .base = 0, .from = 0, .to = 8191 },
    .{ .slot = 1, .base = 2, .from = 0, .to = 8192 },
    .{ .slot = 2, .base = 2048, .from = 0, .to = 8193 },
    .{ .slot = 3, .base = 8190, .from = 2, .to = 8195 },
    .{ .slot = 0, .base = 4096, .from = 0, .to = 3 * 8192 + 77 },
    .{ .slot = 3, .base = cap - 8194, .from = 0, .to = 8194 },
    .{ .slot = 0, .base = 0, .from = 0, .to = cap },
};

fn randomCase(r: std.Random) Case {
    const base = 2 * r.uintLessThan(usize, cap / 2);
    const to = r.uintAtMost(usize, @min(cap - base, if (r.boolean()) @as(usize, 400) else cap));
    return .{ .slot = r.uintLessThan(usize, streams), .base = base, .from = if (r.boolean()) 0 else 2 * r.uintAtMost(usize, to / 2), .to = to };
}

test "to the card, and back on both ranks: the slot's and the extent's bytes move, no other byte of any memory changes" {
    var p: Pair = undefined;
    try p.init();
    defer p.deinit();
    var rng: std.Random.DefaultPrng = .init(0x5eed);
    for (0..cases.len + 20) |i| for ([_]bool{ false, true }) |late| {
        const x = if (i < cases.len) cases[i] else randomCase(rng.random());
        errdefer std.debug.print("case {d} {any} late {}\n", .{ i, x, late });
        p.reset(late);
        p.hip[0].noise(3 * i + 1);
        p.hip[1].noise(3 * i + 2);
        p.card.noise(3 * i + 3);
        const hip = try twin(&p.hip[0]);
        defer gpa.free(hip.bytes);
        const card = try twin(&p.card);
        defer gpa.free(card.bytes);
        expectMove(&card, &p.hip[0], x.slot, x.base, x.from, x.to);
        try p.toCard(x.slot, x.base, x.from, x.to);
        try expectSame(&card, &p.card);
        try expectSame(&hip, &p.hip[0]); // (only read)
        try t.expectEqual(@as(usize, 0), p.msgs.items.len);
        try t.expectEqual(api.Slot{ .owner = .card, .base = x.base, .hip_to = x.to / 2 * 2 }, p.side[0].slots[x.slot]);
        // the card goes on alone: other bytes everywhere, then back
        p.card.noise(3 * i + 4);
        p.own(x.slot, x.base, x.from);
        const h1 = try twin(&p.hip[1]);
        defer gpa.free(h1.bytes);
        const c2 = try twin(&p.card);
        defer gpa.free(c2.bytes);
        expectMove(&hip, &p.card, x.slot, x.base, x.from, x.to);
        expectMove(&h1, &p.card, x.slot, x.base, x.from, x.to);
        try p.toHip(x.slot, x.base, x.from, x.to);
        try expectSame(&hip, &p.hip[0]); // (before rank 1's half: the fake ranks share a stream)
        try p.follow(x.slot);
        try expectSame(&h1, &p.hip[1]);
        try expectSame(&c2, &p.card);
        try t.expectEqual(@as(usize, 0), p.msgs.items.len);
        for (&p.side) |*s| {
            try t.expect(!s.mem.failed());
            for (s.slots, 0..) |have, k| try t.expectEqual(if (k == x.slot) api.Slot{ .owner = .card, .base = x.base, .hip_to = x.to / 2 * 2 } else api.Slot{}, have);
        }
    };
}

test "the image is Model.snapCopy's, byte for byte" {
    var p: Pair = undefined;
    try p.init();
    defer p.deinit();
    p.hip[0].noise(1);
    var m: model.Model = undefined;
    m.loop = .{};
    m.loop_host = null;
    m.loop_resident = null;
    m.loop_k = null;
    m.eng = p.e;
    m.rings = &p.hip[0].rings;
    m.caches = p.cs[0];
    var ctx: gpu.Context = undefined;
    ctx.d = &p.d;
    m.ctx = &ctx;
    m.stream = p.e.s;
    try t.expectEqual(@as(usize, slab.image_bytes), m.snapBytes());
    const kept = try gpa.alloc(u8, slab.image_bytes);
    defer gpa.free(kept);
    for (0..streams) |slot| {
        try m.snapCopy(slot, @intFromPtr(kept.ptr), true);
        try p.toCard(slot, 0, 0, 0);
        try t.expectEqualSlices(u8, kept, p.staging(0)[0..slab.image_bytes]);
    }
}

// The pass-1 rings hydrate from HIP's prefilled pass-1 KV on every move, whole rings: a slot reused
// by a shorter second prompt reads exactly what HIP holds now (rows the shorter prompt never wrote too).
test "the pass-1 rings hydrate from HIP, whole rings, on every move: a slot reused with a shorter prompt" {
    var p: Pair = undefined;
    try p.init();
    defer p.deinit();
    p.pass = true;
    for (0..2) |req| {
        p.reset(false);
        p.hip[0].noise(101 + req);
        p.card.noise(202 + req);
        if (req == 1) {
            // the shorter prompt: only the first 40 rows of each pass-1 ring are its; the rest is request 1's
            for (p.hip[0].pass) |r| @memset(ptr(r)[0 .. 40 * 1024], @truncate(0x5a + req));
        }
        const hip = try twin(&p.hip[0]);
        defer gpa.free(hip.bytes);
        const card = try twin(&p.card);
        defer gpa.free(card.bytes);
        expectMovePass(&card, &p.hip[0], 0, 0, 0, 0, true);
        try p.toCard(0, 0, 0, 0);
        try expectSame(&card, &p.card); // (the whole ring, so the stale rows a shorter prompt leaves are HIP's)
        try expectSame(&hip, &p.hip[0]); // (only read)
        // the card goes on alone, then back: both ranks' HIP is what the card left
        p.card.noise(303 + req);
        p.own(0, 0, 0);
        const h1 = try twin(&p.hip[1]);
        defer gpa.free(h1.bytes);
        const c2 = try twin(&p.card);
        defer gpa.free(c2.bytes);
        expectMovePass(&hip, &p.card, 0, 0, 0, 0, true);
        expectMovePass(&h1, &p.card, 0, 0, 0, 0, true);
        try p.toHip(0, 0, 0, 0);
        try expectSame(&hip, &p.hip[0]);
        try p.follow(0);
        try expectSame(&h1, &p.hip[1]);
        try expectSame(&c2, &p.card);
        try t.expect(!p.side[0].mem.failed() and !p.side[1].mem.failed());
    }
}

/// A round's stores as round.setGlue addresses them: position pos of the stream in `slot`, extent [base, end).
pub fn storeRow(m: *const Mem, slot: usize, base: usize, end: usize, pos: usize, v: u64) void {
    for (m.rings, 0..) |r, l| @memset(ptr(r + (slot * 144 + pos % 144) * 1024)[0..1024], @truncate(v *% 31 +% l));
    for (m.raw, 0..) |l, i| for (l, 0..) |r, j| @memset(ptr(r + (slot * 64 + pos % 64) * 2048)[0..2048], @truncate(v *% 37 +% i * 2 + j));
    for (m.pool, [_]usize{ 2, 2, 2, 1 }, 0..) |planes, ratio, i| {
        const row = if (ratio == 1) base + pos else if (pos % 2 == 1) (base + pos) / 2 else end / 2 - 1;
        // a pair's row comes from both of its raw rows
        var pair: u64 = v;
        if (ratio == 2 and pos % 2 == 1) for (0..2) |k| {
            pair = pair *% 41 +% ptr(m.raw[i][0] + (slot * 64 + (pos - 1 + k) % 64) * 2048)[0];
        };
        for (planes, slab.plane_row, 0..) |a, n, j| @memset(ptr(a + row * n)[0..n], @truncate(pair *% 43 +% j));
    }
}

test "streams side by side, drafts refused, states kept inside replies, slots used again: both ranks' HIP state is what HIP rounds alone leave" {
    var p: Pair = undefined;
    try p.init();
    defer p.deinit();
    for ([_]u64{ 1, 2 }) |seed| {
        p.reset(seed % 2 == 0);
        for ([_]Mem{ p.hip[0], p.card }, 0..) |m, i| m.noise(seed * 8 + i);
        // rank 1's HIP state is rank 0's; `alone` is a rank whose rounds all ran on HIP
        const alone = try twin(&p.hip[0]);
        defer gpa.free(alone.bytes);
        for (0..streams) |slot| expectMove(&p.hip[1], &p.hip[0], slot, 0, 0, cap);
        var rng: std.Random.DefaultPrng = .init(seed);
        const r = rng.random();
        const room = cap / streams / 2048 * 2048;
        var len: [streams]usize = @splat(0);
        var kept: [streams]usize = @splat(0);
        var live: [streams]bool = @splat(false);
        var v: u64 = seed << 32;
        var saves: usize = 0;
        for (0..900) |_| {
            const slot = r.uintLessThan(usize, streams);
            const base = (streams - 1 - slot) * room;
            if (!live[slot] or len[slot] + 20 > room - 2 or r.uintLessThan(u8, 100) == 0) {
                // a new prompt, or the next turn after the kept state: HIP's again, on both ranks
                for (&p.side) |*s| state.hipOwns(s, slot);
                // (a resume starts from the kept image, HIP's; rows past it and an older stream's are never read)
                expectMove(&alone, &p.hip[0], slot, 0, 0, 0);
                const from = if (live[slot] and r.boolean()) kept[slot] / 2 * 2 else 0;
                const to = @min(from + r.uintAtMost(usize, 300), room - 400);
                for (from..@max(from, to)) |pos| {
                    v += 1;
                    for ([_]*const Mem{ &p.hip[0], &p.hip[1], &alone }) |m| storeRow(m, slot, base, base + room, pos, v);
                }
                len[slot] = @max(from, to);
                kept[slot] = len[slot];
                live[slot] = true;
                continue;
            }
            // a round of this stream and perhaps the next one: up to 11 rows, some kept
            var d: slab.Desc = .{ .rows = 0, .groups = 1, .start = @splat(0), .count = @splat(0), .head = 0, .streams = 0, .bucket = 0 };
            var keep: [streams]usize = @splat(0);
            for ([_]usize{ slot, (slot + 1) % streams }) |k| {
                if (!live[k] or len[k] + 20 > room - 2) continue;
                const n = r.intRangeAtMost(usize, 1, @min(11, slab.max_rows - d.rows));
                for (0..n) |i| {
                    d.slot[d.rows] = @intCast(k);
                    d.base[d.rows] = @intCast((streams - 1 - k) * room);
                    d.pos[d.rows] = @intCast(len[k] + i);
                    d.rows += 1;
                }
                keep[k] = r.intRangeAtMost(usize, 1, n);
                if (d.rows == slab.max_rows) break;
            }
            for (&p.side, &p.cs, &p.hip) |*s, *cs, *h| try state.beforeRound(s, &p.e, cs, &h.rings, &d, &[_]u64{});
            for (0..d.rows) |i| {
                v += 1;
                const k: usize = @intCast(d.slot[i]);
                const b: usize = @intCast(d.base[i]);
                for ([_]*const Mem{ &p.card, &alone }) |m| storeRow(m, k, b, b + room, @intCast(d.pos[i]), v);
            }
            for (&len, keep) |*l, n| l.* += n;
            // a state inside the reply, not at every mark (one already kept is skipped)
            const at = len[slot] / 128 * 128;
            if (at <= kept[slot] or r.uintLessThan(u8, 3) == 0) continue;
            for (&p.side, &p.cs, &p.hip, 0..) |*s, *cs, *h, rank| try state.beforeSave(s, &p.e, cs, &h.rings, slot, if (rank == 0) at else 0, &[_]u64{});
            kept[slot] = at;
            saves += 1;
            // all of the image, and every pool row below the state, those of earlier states too
            for (&p.hip) |*h| {
                const want = try twin(h);
                defer gpa.free(want.bytes);
                expectMove(&want, &alone, slot, base, 0, at);
                try expectSame(&want, h);
            }
        }
        try t.expect(saves > 30);
        for (p.side[0].slots, p.side[1].slots) |a, b| try t.expectEqual(a, b);
    }
}

test "a round that cannot be, and a save of a slot HIP owns, move nothing" {
    var p: Pair = undefined;
    try p.init();
    defer p.deinit();
    var d: slab.Desc = .{ .rows = 3, .groups = 2, .start = .{ 0, 2 }, .count = .{ 2, 1 }, .head = 0, .streams = 2, .bucket = 0 };
    d.slot[0..3].* = .{ 0, 0, 1 };
    d.pos[0..3].* = .{ 10, 11, 40 };
    const s = &p.side[0];
    const cs = &p.cs[0];
    const rings = &p.hip[0].rings;
    for ([_]struct { slot: i64 = 1, base: i64 = 4096, pos: i64 = 40 }{ .{ .slot = streams }, .{ .slot = -1 }, .{ .base = 4097 }, .{ .pos = -1 } }) |bad| {
        d.slot[2] = bad.slot;
        d.base[2] = bad.base;
        d.pos[2] = bad.pos;
        try t.expectError(error.BadRound, state.beforeRound(s, &p.e, cs, rings, &d, &[_]u64{}));
    }
    // a slot the card owns: another extent, or a start below what HIP was given
    d.slot[2] = 1;
    d.pos[2] = 40;
    d.base[2] = 4096;
    for ([_]api.Slot{ .{ .owner = .card, .base = 0, .hip_to = 40 }, .{ .owner = .card, .base = 4096, .hip_to = 42 } }) |have| {
        s.slots[1] = have;
        try t.expectError(error.BadRound, state.beforeRound(s, &p.e, cs, rings, &d, &[_]u64{}));
    }
    try t.expectEqual(api.Slot{}, s.slots[0]);
    try state.beforeSave(s, &p.e, cs, rings, 0, 128, &[_]u64{});
    try t.expect(!s.mem.failed() and p.ops == 0 and Drv.calls == 0 and p.pushes == 0);
}

test "a move that fails sets one fault that names it, ends the link, and waits for the copies already queued" {
    const level = t.log_level;
    t.log_level = .err; // (the expected warnings)
    defer t.log_level = level;
    var p: Pair = undefined;
    try p.init();
    defer p.deinit();
    const far = 2 * slab.piece_positions + 10; // image and three pieces
    const Want = struct {
        fn fault(m: api.Slab, why: slab.Why, slot: u8, piece: ?u8) !void {
            const f = m.fault(.host).?;
            try t.expect(f.why == why and f.at == .state and f.group == slot);
            if (piece) |i| try t.expectEqual(i, f.step);
        }
    };
    // a wait that never ends
    for (0..2) |k| {
        p.reset(true);
        p.own(2, 0, 0);
        Drv.dead = true;
        try t.expectError(error.CollectiveFailed, if (k == 0) p.toCard(2, 0, 0, far) else p.toHip(2, 0, 0, far));
        try Want.fault(p.side[0].mem, .timeout, 2, if (k == 0) 0 else 2);
        try t.expect(p.side[0].hung and p.aborts == 1); // (the copies may still come: the slab must stay)
        // nothing goes on after a fault
        Drv.reset(false);
        const n = p.ops;
        try t.expectError(error.CollectiveFailed, p.toCard(1, 0, 0, 2));
        try t.expect(p.ops == n and Drv.calls == 0);
    }
    // the driver, the card and the link refuse, each at a later piece
    p.reset(false);
    Drv.fail_at = 46 + 3;
    try t.expectError(error.CollectiveFailed, p.toCard(1, 0, 0, far));
    try Want.fault(p.side[0].mem, .driver, 1, 0); // (piece 1 is queued while piece 0 is in hand)
    p.reset(false);
    p.fail_card = 2;
    try t.expectError(error.CollectiveFailed, p.toCard(1, 0, 0, far));
    try Want.fault(p.side[0].mem, .driver, 1, 2);
    // the card's error with HIP's next copy on its way: over when the move returns
    p.reset(true);
    p.fail_card = 1;
    try t.expectError(error.CollectiveFailed, p.toCard(1, 0, 0, far));
    try Want.fault(p.side[0].mem, .driver, 1, 1);
    try t.expect(Drv.ops.items.len == 0 and !p.side[0].hung and p.aborts == 1);
    p.reset(false);
    p.own(1, 0, 0);
    p.fail_push = 3;
    try t.expectError(error.CollectiveFailed, p.toHip(1, 0, 0, far));
    try Want.fault(p.side[0].mem, .driver, 1, 2);
    // moves that cannot be: odd ends, past the pool, no such slot, not the card's, rows neither side sent
    for ([_]Case{ .{ .slot = 0, .base = 1, .from = 0, .to = 4 }, .{ .slot = 0, .base = 0, .from = 1, .to = 4 }, .{ .slot = 0, .base = 0, .from = 6, .to = 4 }, .{ .slot = 0, .base = 4, .from = 0, .to = cap - 2 }, .{ .slot = 0, .base = cap + 2, .from = 0, .to = 0 }, .{ .slot = streams, .base = 0, .from = 0, .to = 4 } }) |x| {
        p.reset(false);
        try t.expectError(error.CollectiveFailed, p.toCard(x.slot, x.base, x.from, x.to));
        try Want.fault(p.side[0].mem, .mismatch, @intCast(x.slot), 0);
        try t.expect(p.ops == 0 and Drv.calls == 0 and p.side[0].slots[0].owner == .hip);
    }
    for ([_]api.Slot{ .{}, .{ .owner = .card, .base = 2, .hip_to = 8 }, .{ .owner = .card, .base = 0, .hip_to = 6 } }) |have| {
        p.reset(false);
        p.side[0].slots[0] = have;
        try t.expectError(error.CollectiveFailed, p.toHip(0, 0, 8, 12));
        try t.expect(p.ops == 0 and p.pushes == 0);
    }
    // rank 1: another slot's move, another extent, a gap, a message lost or out of order
    for (0..6) |k| {
        p.reset(false);
        p.own(1, 0, 4);
        try p.toHip(1, 0, 4, far);
        var slot: usize = 1;
        switch (k) {
            0 => slot = 2,
            1 => p.side[1].slots[1].base = 2,
            2 => p.side[1].slots[1].hip_to = 2,
            3 => p.side[1].slots[1].owner = .hip,
            4 => std.mem.swap(@TypeOf(p.msgs.items[0]), &p.msgs.items[2], &p.msgs.items[3]),
            else => p.msgs.shrinkRetainingCapacity(3),
        }
        try t.expectError(error.CollectiveFailed, p.follow(slot));
        try Want.fault(p.side[1].mem, if (k == 5) .timeout else .mismatch, @intCast(slot), ([_]u8{ 0, 0, 0, 0, 1, 2 })[k]);
    }
    // a pass-1 ring list that is neither empty nor the whole core: refused before any copy
    p.reset(false);
    try t.expectError(error.CollectiveFailed, state.toCard(&p.side[0], &p.e, &p.cs[0], &p.hip[0].rings, 0, 0, 0, 0, &[_]u64{ 1, 2 }));
    try Want.fault(p.side[0].mem, .mismatch, 0, 0);
    try t.expect(p.ops == 0 and Drv.calls == 0 and p.pushes == 0);
}
