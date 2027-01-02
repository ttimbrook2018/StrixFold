//! fill_state.zig on state_test.zig's host memories: what lend and mirror may change, row by row, and nothing else.

// Then prompts with chunks on HIP or the card in turn, resumes, copies, rounds: HIP's state is what HIP alone leaves.

const std = @import("std");
const api = @import("api.zig");
const fill = @import("fill_api.zig");
const fill_state = @import("fill_state.zig");
const state = @import("state.zig");
const st = @import("state_test.zig");
const slab = api.slab;
const fs = fill.slab;
const t = std.testing;
const gpa = std.heap.c_allocator;
const Mem = st.Mem;
const ptr = st.ptr;
const streams = st.streams;
const cap = st.cap;

/// state_test's two ranks with a fill side each; the card's encoder calls over its memory.
const Rig = struct {
    p: st.Pair,
    side: [2]fill.Side,

    fn init(r: *Rig) !void {
        try r.p.init();
        for (&r.side, &r.p.side, 0..) |*s, *b, k| {
            s.* = .{ .base = b, .mem = try fill.Fill.map(@intCast(k)), .hip = 0, .kernels = undefined, .link = undefined, .card = if (k == 0) .{ .ptr = r, .vtable = &.{ .begin = undefined, .finish = undefined, .check = undefined, .image = image, .pool = pool, .close = undefined } } else null };
            s.mem.init(@intCast(k), st.limit);
        }
    }

    fn deinit(r: *Rig) void {
        for (&r.side) |*s| s.mem.unmap();
        r.p.deinit();
    }

    fn reset(r: *Rig, late: bool) void {
        r.p.reset(late);
        for (&r.side, 0..) |*s, k| {
            s.mem.init(@intCast(k), st.limit);
            s.lent = @splat(.{});
        }
    }

    fn image(o: *anyopaque, dir: api.Card.Dir, slot: usize, buf: usize) anyerror!void {
        const r: *Rig = @ptrCast(@alignCast(o));
        defer r.p.ops += 1;
        if (r.p.fail_card == r.p.ops) return error.DeviceFault;
        var h = r.p.staging(buf);
        for (r.p.card.rings[0..20]) |a| {
            st.Pair.move(dir, a + slot * slab.ring_bytes, h, slab.ring_bytes);
            h += slab.ring_bytes;
        }
        for (r.p.card.raw) |l| for (l) |a| {
            st.Pair.move(dir, a + slot * slab.raw_bytes, h, slab.raw_bytes);
            h += slab.raw_bytes;
        };
    }

    fn pool(o: *anyopaque, dir: api.Card.Dir, base: usize, from: usize, to: usize, buf: usize) anyerror!void {
        const r: *Rig = @ptrCast(@alignCast(o));
        defer r.p.ops += 1;
        if (r.p.fail_card == r.p.ops) return error.DeviceFault;
        var sp: [slab.pool_spans]slab.PoolSpan = undefined;
        _ = try slab.poolSpans(base, from, to, &sp);
        for (sp[0..12]) |x| st.Pair.move(dir, r.p.card.pool[x.pool][x.plane] + x.first * slab.plane_row[x.plane], r.p.staging(buf) + x.off, x.len);
    }

    fn lend(r: *Rig, slot: usize, base: usize, upto: usize) !void {
        for (&r.side, &r.p.cs, &r.p.hip) |*s, *cs, *h| try fill_state.lend(s, &r.p.e, cs, &h.rings, slot, base, upto);
    }
    fn mirror(r: *Rig, rank: usize, slot: usize, base: usize, from: usize, to: usize) !void {
        try fill_state.mirror(&r.side[rank], &r.p.e, &r.p.cs[rank], &r.p.hip[rank].rings, slot, base, from, to);
    }
    fn forget(r: *Rig, slot: usize) void {
        for (&r.side) |*s| fill_state.forget(s, slot);
        for (&r.p.side) |*s| state.hipOwns(s, slot);
    }
};

/// What a move may change: rings 0 to 19, the raw stores, the pairs of [from, to) in pools 2, 8, 14.
fn expectEncoder(dst: *const Mem, src: *const Mem, slot: usize, base: usize, from: usize, to: usize) void {
    for (dst.rings[0..20], src.rings[0..20]) |d, s| for (0..144) |r| {
        const o = (slot * 144 + r) * 1024;
        @memcpy(ptr(d + o)[0..1024], ptr(s + o));
    };
    for (dst.raw, src.raw) |dl, sl| for (dl, sl) |d, s| {
        const o = slot * 64 * 2048;
        @memcpy(ptr(d + o)[0 .. 64 * 2048], ptr(s + o));
    };
    for (dst.pool[0..3], src.pool[0..3]) |dl, sl| for (dl, sl, [_]usize{ 256, 32, 64, 4 }) |d, s, row| {
        var p = from;
        while (p + 2 <= to) : (p += 2) {
            const o = (base + p) / 2 * row;
            @memcpy(ptr(d + o)[0..row], ptr(s + o));
        }
    };
}

const Case = struct { slot: usize, base: usize, have: usize, start: usize, to: usize };
const cases = [_]Case{
    .{ .slot = 0, .base = 0, .have = 0, .start = 0, .to = 1024 },
    .{ .slot = 3, .base = 2, .have = 0, .start = 0, .to = 2047 },
    .{ .slot = 1, .base = 2048, .have = 0, .start = 2048, .to = 4096 },
    .{ .slot = 2, .base = 4096, .have = 2048, .start = 2048, .to = 4096 },
    .{ .slot = 1, .base = 6144, .have = 2048, .start = 3000, .to = 4099 },
    .{ .slot = 0, .base = 0, .have = 0, .start = 2 * 8192 + 2, .to = 2 * 8192 + 1027 },
    .{ .slot = 3, .base = cap - 10240, .have = 6, .start = 8200, .to = 10240 },
};

test "lend and mirror: the encoder's bytes of the slot and the extent move, no other byte of any memory changes" {
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    const p = &r.p;
    var rng: std.Random.DefaultPrng = .init(0xf111);
    for (0..cases.len + 14) |i| for ([_]bool{ false, true }) |late| {
        const x: Case = if (i < cases.len) cases[i] else blk: {
            const q = rng.random();
            const start = 2 * q.uintAtMost(usize, 9000);
            break :blk .{ .slot = q.uintLessThan(usize, streams), .base = 2 * q.uintLessThan(usize, 5000), .have = 2 * q.uintAtMost(usize, start / 2), .start = start, .to = start + q.intRangeAtMost(usize, 1024, 2048) };
        };
        errdefer std.debug.print("case {d} {any} late {}\n", .{ i, x, late });
        r.reset(late);
        for ([_]Mem{ p.hip[0], p.hip[1], p.card }, 1..) |m, k| m.noise(5 * i + k);
        const hip = [2]Mem{ try st.twin(&p.hip[0]), try st.twin(&p.hip[1]) };
        defer for (hip) |m| gpa.free(m.bytes);
        const card = try st.twin(&p.card);
        defer gpa.free(card.bytes);
        // the card has the rows below `have`
        for (&r.side) |*s| s.lent[x.slot] = .{ .base = x.base, .upto = x.have };
        if (x.have != x.start) expectEncoder(&card, &p.hip[0], x.slot, x.base, x.have, x.start);
        const copies = st.Drv.calls;
        try r.lend(x.slot, x.base, x.start);
        if (x.have == x.start) try t.expect(st.Drv.calls == copies and p.ops == 0);
        try st.expectSame(&card, &p.card);
        for (&hip, &p.hip) |*want, *got| try st.expectSame(want, got); // (only read)
        try t.expectEqual(@as(usize, 0), p.msgs.items.len); // rank 1's HIP state is rank 0's
        // a second lend at the same place has nothing to do
        const n = st.Drv.calls;
        try r.lend(x.slot, x.base, x.start);
        try t.expectEqual(n, st.Drv.calls);
        // the chunk: other bytes everywhere on the card, then back on both ranks
        p.card.noise(5 * i + 4);
        const c2 = try st.twin(&p.card);
        defer gpa.free(c2.bytes);
        for (&hip, 0..) |*want, rank| {
            expectEncoder(want, &p.card, x.slot, x.base, x.start, x.to);
            try r.mirror(rank, x.slot, x.base, x.start, x.to);
            try st.expectSame(want, &p.hip[rank]);
        }
        try st.expectSame(&c2, &p.card);
        try t.expectEqual(@as(usize, 0), p.msgs.items.len);
        for (&r.side) |*s| {
            try t.expect(!s.mem.s.failed() and !s.base.mem.failed());
            for (s.lent, 0..) |have, k| try t.expectEqual(if (k == x.slot) fill.Lent{ .base = x.base, .upto = x.to } else fill.Lent{}, have);
        }
        r.forget(x.slot);
        for (&r.side) |*s| try t.expectEqual(fill.Lent{}, s.lent[x.slot]);
    };
}

test "a chunk of 2,048 rows moves 4.83 MB back, in two pieces" {
    var sp: [slab.pool_spans]slab.PoolSpan = undefined;
    try t.expectEqual(@as(usize, 3_735_552), fs.encoder_image_bytes);
    try t.expectEqual(@as(usize, 1_093_632), try fs.encoderPoolSpans(4096, 2048, 4096, &sp));
}

/// The layers a processor runs. A row is made of the ring's rows 1 and 127 back, a pool row and the pair's raw rows.

/// Rows a processor lacks show in every later row.
const Half = enum { encoder, decoder, both };

fn runRows(m: *const Mem, half: Half, slot: usize, base: usize, start: usize, n: usize, seed: u64) void {
    const lo: usize = if (half == .decoder) 20 else 0;
    const hi: usize = if (half == .encoder) 20 else 40;
    for (start..start + n) |pos| {
        const v = seed *% 1000003 +% pos;
        for (m.rings[lo..hi], lo..) |a, l| {
            var x = v *% 31 +% l;
            for ([_]usize{ 1, 127 }) |back| if (pos >= back) {
                x = x *% 41 +% ptr(a + (slot * 144 + (pos - back) % 144) * 1024)[pos % 1024];
            };
            @memset(ptr(a + (slot * 144 + pos % 144) * 1024)[0..1024], @truncate(x ^ (x >> 9)));
        }
        for (m.pool, slab.pool_ratio, 0..) |planes, ratio, i| {
            if (if (i < 3) half == .decoder else half == .encoder) continue;
            var x = v *% 43 +% i;
            if (i < 3) for (m.raw[i], 0..) |a, j| {
                const row = a + slot * 64 * 2048;
                @memset(ptr(row + pos % 64 * 2048)[0..2048], @truncate(v *% 37 +% j));
                if (pos % 2 == 1) x = x *% 41 +% ptr(row + (pos - 1) % 64 * 2048)[7];
            };
            if ((pos + 1) % ratio != 0) continue;
            const g = pos / ratio;
            if (g > 0) x = x *% 47 +% ptr(planes[0] + (base / ratio + v % g) * 256)[pos % 256];
            for (planes, slab.plane_row, 0..) |a, row, j| @memset(ptr(a + (base / ratio + g) * row)[0..row], @truncate((x ^ (x >> 9)) +% j));
        }
    }
}

extern "c" fn memcmp(a: [*]const u8, b: [*]const u8, n: usize) c_int; // (std.mem's compare is slow in Debug)

/// `n` bytes at `o` of two stores.
fn equal(a: u64, b: u64, o: usize, n: usize) bool {
    return memcmp(ptr(a + o), ptr(b + o), n) == 0;
}

/// Whether two memories agree in all that a stream of `len` positions can still be read from, in every layer.
fn sameLive(x: *const Mem, y: *const Mem, slot: usize, base: usize, len: usize) bool {
    var ok = true;
    for (x.rings, y.rings) |a, b| for (len -| 144..len) |pos| {
        ok = ok and equal(a, b, (slot * 144 + pos % 144) * 1024, 1024);
    };
    for (x.raw, y.raw) |al, bl| for (al, bl) |a, b| for (len -| 64..len) |pos| {
        ok = ok and equal(a, b, (slot * 64 + pos % 64) * 2048, 2048);
    };
    for (x.pool, y.pool, slab.pool_ratio) |al, bl, ratio| for (al, bl, slab.plane_row) |a, b, row| {
        ok = ok and equal(a, b, base / ratio * row, len / ratio * row);
    };
    return ok;
}

const Kept = struct { m: [3]Mem, slot: usize, base: usize, at: usize };

test "chunks on HIP and on the card in turn, resumes, copies, cancels, cut-ins, rounds, slots used again: HIP's state is what HIP alone leaves" {
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    const p = &r.p;
    const room: usize = cap / streams / 2; // two extents a slot
    for ([_]u64{ 1, 2, 3 }) |seed| {
        r.reset(seed == 2);
        var rng: std.Random.DefaultPrng = .init(seed);
        const q = rng.random();
        for ([_]Mem{ p.hip[0], p.hip[1], p.card }, 0..) |m, i| m.noise(seed * 8 + i);
        // `alone`: a rank without a card
        const alone = try st.twin(&p.hip[0]);
        defer gpa.free(alone.bytes);
        for (0..streams) |slot| st.expectMove(&p.hip[1], &alone, slot, 0, 0, cap);
        const all = [3]*const Mem{ &p.hip[0], &p.hip[1], &alone };
        var kept: ?Kept = null;
        defer if (kept) |k| for (k.m) |m| gpa.free(m.bytes);
        var base: [streams]usize = undefined;
        for (&base, 0..) |*b, i| b.* = 2 * i * room;
        var len: [streams]usize = @splat(0);
        var seen: [6]usize = @splat(0);
        for (0..260) |step| {
            const slot = q.uintLessThan(usize, streams);
            const owned = p.side[0].slots[slot].owner == .card;
            errdefer std.debug.print("seed {d} step {d} slot {d} len {d} {any}\n", .{ seed, step, slot, len[slot], r.side[0].lent[slot] });
            const what = q.uintLessThan(u8, 20);
            if (what == 0 or owned and what < 8 or len[slot] + 700 > room) {
                // a new prompt, perhaps from a kept state, perhaps in the other extent
                seen[0] += 1;
                r.forget(slot);
                base[slot] = 2 * slot * room + if (q.boolean()) room else @as(usize, 0);
                len[slot] = 0;
                if (kept) |k| if (q.boolean()) {
                    seen[1] += 1;
                    for (all, &k.m) |m, *old| {
                        const here = m.*; // copyExtent and snapCopy: the kept bytes at another slot's and extent's place
                        for (&here.rings, old.rings) |a, b| @memcpy(ptr(a + slot * slab.ring_bytes)[0..slab.ring_bytes], ptr(b + k.slot * slab.ring_bytes));
                        for (&here.raw, old.raw) |a, b| for (a, b) |c, d| @memcpy(ptr(c + slot * slab.raw_bytes)[0..slab.raw_bytes], ptr(d + k.slot * slab.raw_bytes));
                        for (here.pool, old.pool, slab.pool_ratio) |a, b, ratio| for (a, b, slab.plane_row) |c, d, row| @memcpy(ptr(c + base[slot] / ratio * row)[0 .. k.at / ratio * row], ptr(d + k.base / ratio * row));
                    }
                    len[slot] = k.at;
                };
                continue;
            }
            if (owned or what == 1) {
                // a round of the stream on the card, from its first one on the card's own state
                seen[2] += 1;
                const n = q.intRangeAtMost(usize, 1, 9);
                var d: slab.Desc = .{ .rows = @intCast(n), .groups = 1, .start = @splat(0), .count = @splat(0), .head = 0, .streams = 1, .bucket = 0 };
                for (0..n) |i| {
                    d.slot[i] = @intCast(slot);
                    d.base[i] = @intCast(base[slot]);
                    d.pos[i] = @intCast(len[slot] + i);
                }
                for (&p.side, &p.cs, &p.hip) |*s, *cs, *h| try state.beforeRound(s, &p.e, cs, &h.rings, &d, &[_]u64{});
                for ([_]*const Mem{ &p.card, &alone }) |m| runRows(m, .both, slot, base[slot], len[slot], n, step);
                len[slot] += n;
                if (q.boolean()) continue;
                // and the reply's state kept: HIP's again complete
                for (&p.side, &p.cs, &p.hip, 0..) |*s, *cs, *h, rank| try state.beforeSave(s, &p.e, cs, &h.rings, slot, if (rank == 0) len[slot] else 0, &[_]u64{});
            } else {
                if (what == 2) {
                    // a cut-in ran since: fillBegin again on the pass's own slot
                    seen[3] += 1;
                    r.forget(slot);
                }
                const n = q.intRangeAtMost(usize, 1, 700);
                const start = len[slot];
                if (start % 2 == 0 and q.uintLessThan(u8, 3) != 0) {
                    seen[4] += 1;
                    try r.lend(slot, base[slot], start);
                    runRows(&p.card, .encoder, slot, base[slot], start, n, step);
                    runRows(&alone, .both, slot, base[slot], start, n, step);
                    // the decoder's half may run before the mirror or after it
                    const first = q.boolean();
                    for (0..2) |rank| {
                        if (first) runRows(&p.hip[rank], .decoder, slot, base[slot], start, n, step);
                        try r.mirror(rank, slot, base[slot], start, start + n);
                        if (!first) runRows(&p.hip[rank], .decoder, slot, base[slot], start, n, step);
                    }
                } else {
                    seen[5] += 1;
                    for (all) |m| runRows(m, .both, slot, base[slot], start, n, step);
                }
                len[slot] = start + n;
            }
            for (&p.hip) |*h| try t.expect(sameLive(h, &alone, slot, base[slot], len[slot]));
            for (r.side[0].lent, r.side[1].lent) |a, b| try t.expectEqual(a, b);
            if (len[slot] % 2 == 0 and q.uintLessThan(u8, 4) == 0) {
                if (kept) |k| for (k.m) |m| gpa.free(m.bytes);
                kept = .{ .m = .{ try st.twin(all[0]), try st.twin(all[1]), try st.twin(all[2]) }, .slot = slot, .base = base[slot], .at = len[slot] };
            }
        }
        for (seen) |n| try t.expect(n > 3);
    }
}

test "each failure of an encoder move ends the pair with one fault in both slabs" {
    const level = t.log_level;
    t.log_level = .err; // (the expected warnings)
    defer t.log_level = level;
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    const p = &r.p;
    const far = 8192 + 1024;
    for (0..9) |k| {
        r.reset(k == 0);
        const rank: usize = if (k >= 5) 1 else 0;
        switch (k) {
            0 => st.Drv.dead = true,
            1 => st.Drv.fail_at = 30,
            2 => p.fail_card = 1,
            3 => p.fail_push = 1,
            4 => {},
            5 => {}, // nothing comes
            else => try r.mirror(0, 1, 0, 0, 1024),
        }
        if (k == 6) std.mem.swap(@TypeOf(p.msgs.items[0]), &p.msgs.items[0], &p.msgs.items[1]);
        if (k == 7) p.msgs.items.len = 1;
        const got = switch (k) {
            0, 1, 2 => r.lend(1, 0, far),
            4 => r.mirror(0, 1, 0, 1, 1025), // an odd start
            8 => r.mirror(1, 1, 0, 0, 2048), // more rows than rank 0 sends
            else => r.mirror(rank, 1, 0, 0, 1024),
        };
        try t.expectError(error.CollectiveFailed, got);
        const why: slab.Why = switch (k) {
            0, 5, 7 => .timeout,
            3 => .peer,
            4, 6, 8 => .mismatch,
            else => .driver,
        };
        for ([_]slab.Slab{ r.side[rank].base.mem, r.side[rank].mem.s }) |m| {
            const f = m.fault(.host).?;
            try t.expect(f.why == why and f.at == .state and f.group == 1);
        }
        // the copies already queued are over, or the slab stays; the other rank hears of it
        try t.expect(r.side[rank].base.hung == (k == 0) and p.aborts == 1);
        // nothing goes on after a fault, and the slot is not lent
        try t.expectError(error.CollectiveFailed, fill_state.lend(&r.side[rank], &p.e, &p.cs[rank], &p.hip[rank].rings, 2, 0, 0));
        try t.expectEqual(fill.Lent{}, r.side[rank].lent[1]);
    }
}
