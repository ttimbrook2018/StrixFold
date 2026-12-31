//! A prompt chunk's slab: Zig against the C header, no overlap, the cuts, the link's messages, and the protocol itself.

// Threads in the places of the card, iGPUs, hosts and link run chunks by the flags alone; every place is stamped.

const std = @import("std");
const slab = @import("slab.zig");
const fill = @import("fill_slab.zig");
const C = @import("card_fill_slab_h");
const Chunk = fill.Chunk;
const Fill = fill.Fill;
const Region = fill.Region;
const t = std.testing;

test "the C header's values are fill_slab.zig's, every one" {
    const same = .{
        .{ C.TF_DS_FILL_MAGIC, fill.magic },                      .{ C.TF_DS_FILL_VERSION, fill.version },
        .{ C.TF_DS_FILL_ROWS, fill.max_rows },                    .{ C.TF_DS_FILL_PARTS, fill.max_parts },
        .{ C.TF_DS_FILL_PART_ROWS, fill.part_rows },              .{ C.TF_DS_FILL_PART_STEP, fill.part_step },
        .{ C.TF_DS_FILL_LAYERS, fill.layers },                    .{ C.TF_DS_FILL_HC, fill.hc },
        .{ C.TF_DS_FILL_BACK_ROWS, fill.back_rows },              .{ C.TF_DS_FILL_EG_K, fill.eg_k },
        .{ C.TF_DS_FILL_DESC_OFF, fill.desc_off },                .{ C.TF_DS_FILL_XFF_OFF, Region.xf.flagsOff() },
        .{ C.TF_DS_FILL_OWN0F_OFF, Region.own0.flagsOff() },      .{ C.TF_DS_FILL_OWN1F_OFF, Region.own1.flagsOff() },
        .{ C.TF_DS_FILL_EMBF_OFF, Region.emb.flagsOff() },        .{ C.TF_DS_FILL_EG0F_OFF, Region.eg0.flagsOff() },
        .{ C.TF_DS_FILL_EG1F_OFF, Region.eg1.flagsOff() },        .{ C.TF_DS_FILL_BACKF_OFF, Region.back.flagsOff() },
        .{ C.TF_DS_FILL_XF_OFF, fill.xf_off },                    .{ C.TF_DS_FILL_OWN1_OFF, fill.own1_off },
        .{ C.TF_DS_FILL_BACK_H_OFF, fill.back_h_off },            .{ C.TF_DS_FILL_BACK_PRE_OFF, fill.back_pre_off },
        .{ C.TF_DS_FILL_EG1_OFF, fill.eg1_off },                  .{ C.TF_DS_FILL_EG_STEP, fill.eg_step },
        .{ C.TF_DS_FILL_BYTES1, fill.bytes1 },                    .{ C.TF_DS_FILL_OWN0_OFF, fill.own0_off },
        .{ C.TF_DS_FILL_EG0_OFF, fill.eg0_off },                  .{ C.TF_DS_FILL_EMB_OFF, fill.emb_off },
        .{ C.TF_DS_FILL_BYTES, fill.bytes },                      .{ C.TF_DS_FILL_AT_XF, @backingInt(Region.xf.at()) },
        .{ C.TF_DS_FILL_AT_OWN0, @backingInt(Region.own0.at()) }, .{ C.TF_DS_FILL_AT_OWN1, @backingInt(Region.own1.at()) },
        .{ C.TF_DS_FILL_AT_EMB, @backingInt(Region.emb.at()) },   .{ C.TF_DS_FILL_AT_EG0, @backingInt(Region.eg0.at()) },
        .{ C.TF_DS_FILL_AT_EG1, @backingInt(Region.eg1.at()) },   .{ C.TF_DS_FILL_AT_BACK, @backingInt(Region.back.at()) },
    };
    inline for (same, 0..) |p, i| t.expectEqual(@as(u64, p[0]), @as(u64, p[1])) catch |e| {
        std.debug.print("pair {d} of the list differs\n", .{i});
        return e;
    };
    comptime var n: usize = 0; // a new constant in the header must be added above
    @setEvalBranchQuota(4_000_000);
    inline for (comptime std.meta.declarations(C)) |d| if (comptime std.mem.startsWith(u8, d, "TF_DS_FILL_")) {
        n += 1;
    };
    try t.expectEqual(same.len, n);
    try t.expectEqual(@sizeOf(C.tf_ds_fill_chunk), @sizeOf(Chunk));
    const names = @typeInfo(Chunk).@"struct".field_names;
    try t.expectEqual(@typeInfo(C.tf_ds_fill_chunk).@"struct".field_names.len, names.len);
    inline for (names) |f| {
        try t.expectEqual(@offsetOf(C.tf_ds_fill_chunk, f), @offsetOf(Chunk, f));
        try t.expectEqual(@sizeOf(@FieldType(C.tf_ds_fill_chunk, f)), @sizeOf(@FieldType(Chunk, f)));
    }
    // the decode slab's head, fault lines and epoch are at the same places, so its kernels' functions serve here
    try t.expect(fill.head_off == C.TF_DS_CARD_HEAD_OFF and fill.fault_off == C.TF_DS_CARD_FAULT_OFF and fill.desc_off == C.TF_DS_CARD_DESC_OFF);
    try t.expect(@offsetOf(Chunk, "epoch") == @offsetOf(slab.Desc, "epoch"));
    for (std.enums.values(Region)) |r| for (0..if (r == .back) 1 else fill.max_parts) |p| for (0..r.count()) |i|
        try t.expectEqual(C.tf_ds_card_flag_at(@intCast(r.flagsOff()), @intCast(p), @intCast(i)), fill.flagAt(r, p, i));
}

const Place = struct { off: usize, len: usize };

test "no two places overlap, rank 1's lie in its mapping, every part starts on a page" {
    var c = try fill.describe(3, 4096, 6144, 2048, 6144 + 2048 - 128);
    try t.expectEqual(@as(u32, 128), c.back_count);
    var all: [256]Place = undefined;
    var n: usize = 0;
    for ([_]usize{ fill.head_off, fill.fault_off, fill.desc_off }) |o| {
        all[n] = .{ .off = o, .len = 4096 };
        n += 1;
    }
    try t.expect(@sizeOf(Chunk) <= 4096);
    for (std.enums.values(Region)) |r| for (0..if (r == .back) 1 else c.parts) |p| {
        try t.expect(r.count() * fill.flag_step <= fill.flag_part);
        all[n] = .{ .off = fill.flagAt(r, p, 0), .len = fill.flag_part };
        n += 1;
        for (0..switch (r) {
            .eg0, .eg1 => 2,
            else => 1,
        }) |i| {
            const s = fill.spanOf(&c, r, p, i);
            try t.expect(s.off % 4096 == 0 and s.len % 16 == 0 and s.len > 0 and s.off >= fill.xf_off);
            const both = switch (r) {
                .xf, .own1, .eg1, .back => true,
                else => false,
            };
            try t.expect(if (both) s.off + s.len <= fill.bytes1 else s.off >= fill.bytes1 and s.off + s.len <= fill.bytes);
            all[n] = .{ .off = s.off, .len = s.len };
            n += 1;
        }
    };
    const pre = fill.backPre(&c);
    all[n] = .{ .off = pre.off, .len = pre.len };
    n += 1;
    for (all[0..n], 0..) |a, i| for (all[i + 1 .. n]) |b| try t.expect(a.off + a.len <= b.off or b.off + b.len <= a.off);
    // (the sizes the plan counts with: 173 MiB on rank 0, 89 on rank 1)
    try t.expect(fill.bytes == 0xAD30000 and fill.bytes1 == 0x5930000);
}

test "the cuts of every chunk: two or three parts, whole steps of 128, none over 1,024 rows, the last not tiny" {
    for (fill.min_rows..fill.max_rows + 1) |n| {
        const c = try fill.describe(0, 0, 0, n, 1 << 30);
        try t.expectEqual(@as(u32, if (n >= fill.three_parts) 3 else 2), c.parts);
        var at: usize = 0;
        var most: usize = 0;
        for (0..c.parts) |p| {
            const x = c.part(p);
            try t.expect(x.first == at and x.first % 128 == 0 and x.n > 128 and x.n <= fill.part_rows);
            most = @max(most, x.n);
            at += x.n;
        }
        try t.expect(at == n and most < n / c.parts + 256 and c.cut[fill.max_parts] == n);
        try t.expect(c.back_count == 0 and c.back_first == n);
    }
    const c = try fill.describe(1, 0, 0, 2048, 1 << 30);
    try t.expectEqual([4]u32{ 0, 768, 1408, 2048 }, c.cut);
}

test "which chunks fit, and the rows handed back" {
    try t.expect(fill.fits(0, 1024, 1 << 20, true) and fill.fits(4096, 2048, 6144 - 128, true));
    for ([_]struct { usize, usize, usize, bool }{
        .{ 0, 1023, 1 << 20, true }, .{ 0, 2049, 1 << 20, true }, .{ 1, 2048, 1 << 20, true }, // too short, too long, an odd start
        .{ 0, 2048, 1 << 20, false }, .{ 0, 2048, 1919, true }, // pictures or a cut-in; more rows from replay on than the window
    }) |x| try t.expect(!fill.fits(x[0], x[1], x[2], x[3]));
    try t.expectError(error.BadChunk, fill.describe(0, 1, 0, 2048, 1 << 20)); // an odd extent
    try t.expectError(error.BadChunk, fill.describe(0, 0, 0, 100, 1 << 20));
    // a prompt of 5,000: its last chunk is short; one of 4,224: the cut is the second chunk's end exactly
    const a = try fill.describe(2, 64, 2048, 2048, 4096 - 60);
    try t.expect(a.back_first == 1988 and a.back_count == 60 and fill.spanOf(&a, .back, 0, 0).len == 60 * 40960 and fill.backPre(&a).len == 960);
    const b = try fill.describe(2, 64, 2048, 2048, 4096);
    try t.expect(b.back_first == 2048 and b.back_count == 0);
}

fn chunkOf(n: usize, back: usize, epoch: u32) Chunk {
    var c = fill.describe(1, 0, 2048, n, 2048 + n - back) catch unreachable;
    c.epoch = epoch;
    return c;
}

test "the link's messages: each place once a layer, in an order that never waits for itself" {
    for ([_]usize{ 1024, 1100, 1535, 1536, 2047, 2048 }) |n| for ([_]usize{ 0, 1, 128 }) |back| {
        const c = chunkOf(n, back, 1);
        var out: usize = 0;
        var i: usize = 0;
        while (fill.toRank1(&c, i)) |m| : (i += 1) out += m.len();
        try t.expectEqual(21 * c.parts + @intFromBool(back > 0), i);
        try t.expectEqual(n * 21 * 10240 + back * (40960 + 16), out);
        try t.expectEqual(null, fill.toRank1(&c, i + 1));
        var in: usize = 0;
        var own: usize = 0;
        i = 0;
        while (fill.toRank0(&c, i)) |m| : (i += 1) {
            in += m.len();
            if (m.site.kind == @as(slab.Kind, @fromBackingInt(@intCast(@backingInt(fill.Kind.engram))))) {
                const j: usize = if (m.site.step == 1) 0 else 1;
                try t.expectEqual(fill.engram_before[j] * c.parts, own);
                try t.expectEqual(fill.flagAt(.eg1, m.site.group, j), m.flag);
                continue;
            }
            try t.expect(m.site.group == own % c.parts and m.site.step == own / c.parts);
            try t.expectEqual(fill.flagAt(.own1, m.site.group, m.site.step), m.flag);
            own += 1;
        }
        try t.expectEqual(20 * c.parts, own);
        try t.expectEqual(22 * c.parts, i);
        try t.expectEqual(n * (20 * 20480 + 2 * 6144), in);
        // an Engram layer's rows go well before its partials' turn: nothing the card needs waits behind that layer
        for (fill.engram_at, fill.engram_before) |l, before| try t.expect(before < l);
        // without Engram: the partials alone
        var plain = c;
        plain.engram = 0;
        i = 0;
        while (fill.toRank0(&plain, i)) |m| : (i += 1) try t.expect(m.site.step == i / c.parts);
        try t.expectEqual(20 * c.parts, i);
    };
}

// ---- the protocol with threads ----

/// Both ranks of a chunk, or several, by the flags alone.

/// Each place's rows carry a stamp at both ends, written before the flag, checked after it: too early or late shows.
const Play = struct {
    m: [2]Fill,
    c: Chunk = undefined,
    /// The flag nobody raises, on one rank (off 0: none).
    withhold: struct { rank: usize = 0, flag: usize = 0 } = .{},
    wrong: std.atomic.Value(u32) = .init(0),
    /// what each way of the link waited for when it gave up.

    /// The link's fault line has two writers, both ways', and keeps the first: it may be the other way's end.
    gave_up: [2]?slab.Site = @splat(null),

    fn stamp(c: *const Chunk, r: Region, index: usize, row: usize) u64 {
        return @as(u64, c.epoch) << 32 | @as(u64, @backingInt(r) + 1) << 24 | @as(u64, index) << 16 | row;
    }

    fn rowBytes(s: slab.Span, n: usize) usize {
        return s.len / n;
    }

    /// Bytes of (r, p, index), and its first row's number and rows.
    fn place(p: *Play, rank: usize, r: Region, part: usize, index: usize) struct { []u8, usize, usize } {
        const b = p.m[rank].bytesAt(&p.c, r, part, index);
        if (r == .back) return .{ b, p.c.back_first, p.c.back_count };
        const x = p.c.part(part);
        return .{ b, x.first, x.n };
    }

    fn write(p: *Play, rank: usize, r: Region, part: usize, index: usize) void {
        const b, const first, const n = p.place(rank, r, part, index);
        const w = b.len / n;
        for (0..n) |i| for ([_]usize{ i * w, (i + 1) * w - 8 }) |at| std.mem.writeInt(u64, b[at..][0..8], stamp(&p.c, r, index, first + i), .little);
        p.raise(rank, r, part, index);
    }

    fn raise(p: *Play, rank: usize, r: Region, part: usize, index: usize) void {
        const f = fill.flagAt(r, part, index);
        if (p.withhold.flag == f and p.withhold.rank == rank) return;
        p.m[rank].s.raise(f, p.c.epoch);
    }

    fn check(p: *Play, rank: usize, r: Region, part: usize, index: usize) void {
        const b, const first, const n = p.place(rank, r, part, index);
        const w = b.len / n;
        for (0..n) |i| for ([_]usize{ i * w, (i + 1) * w - 8 }) |at| {
            if (std.mem.readInt(u64, b[at..][0..8], .little) != stamp(&p.c, r, index, first + i)) _ = p.wrong.fetchAdd(1, .monotonic);
        };
    }

    /// A bounded wait, as every one of the kernels': false after it wrote its own line.
    fn wait(p: *Play, rank: usize, by: slab.By, flag: usize, r: Region, part: usize, layer: usize) bool {
        const m = p.m[rank];
        const limit = m.s.at(slab.Head, fill.head_off).wait_ns;
        const t0 = now();
        while (!m.s.isUp(flag, p.c.epoch)) {
            const why: slab.Why = if (m.s.failed()) .stopped else if (now() - t0 > limit) .timeout else {
                std.Thread.yield() catch {};
                continue;
            };
            m.s.fail(by, .{ .why = why, .at = r.at(), .group = @intCast(part), .layer = @intCast(layer) });
            return false;
        }
        return true;
    }

    fn get(p: *Play, rank: usize, by: slab.By, r: Region, part: usize, index: usize) bool {
        const layer = switch (r) {
            .eg0, .eg1 => fill.engram_at[index],
            .back => fill.layers,
            else => index,
        };
        if (!p.wait(rank, by, fill.flagAt(r, part, index), r, part, layer)) return false;
        p.check(rank, r, part, index);
        return true;
    }

    fn card(p: *Play) void {
        for (0..fill.layers + 1) |l| for (0..p.c.parts) |k| {
            if (l == 0) {
                if (!p.get(0, .card, .emb, k, 0)) return;
            } else for ([_]Region{ .own0, .own1 }) |r| if (!p.get(0, .card, r, k, l - 1)) return;
            for (fill.engram_at, 0..) |at, j| if (at == l) for ([_]Region{ .eg0, .eg1 }) |r| if (!p.get(0, .card, r, k, j)) return;
            p.write(0, .xf, k, l);
        };
        if (p.c.back_count > 0) p.write(0, .back, 0, 0);
    }

    fn igpu(p: *Play, rank: usize) void {
        for (0..fill.layers + 1) |l| for (0..p.c.parts) |k| {
            if (!p.get(rank, .igpu, .xf, k, l)) return;
            if (l < fill.layers) p.write(rank, if (rank == 0) .own0 else .own1, k, l);
        };
        if (p.c.back_count > 0) _ = p.get(rank, .igpu, .back, 0, 0);
    }

    /// The host's rows, the later layer's first: their order is nobody's business.
    fn host(p: *Play, rank: usize) void {
        for (0..2) |j| for (0..p.c.parts) |k| p.write(rank, if (rank == 0) .eg0 else .eg1, k, 1 - j);
        if (rank == 0) for (0..p.c.parts) |k| p.write(0, .emb, k, 0);
    }

    /// One way of the link: the sender's wait on one rank, the bytes and the flag on the other.
    fn link(p: *Play, from: usize) void {
        var i: usize = 0;
        while (if (from == 0) fill.toRank1(&p.c, i) else fill.toRank0(&p.c, i)) |m| : (i += 1) {
            const r: Region = switch (@as(fill.Kind, @fromBackingInt(@intCast(@backingInt(m.site.kind))))) {
                .xf => .xf,
                .own1 => .own1,
                .back => .back,
                .engram => .eg1,
            };
            if (!p.wait(from, .link, m.flag, r, m.site.group, m.site.step)) {
                p.gave_up[from] = m.site;
                // (what a closed socket does: the other rank's receiver gives up too)
                p.m[1 - from].s.fail(.link, .{ .why = .peer, .at = r.at(), .group = m.site.group, .step = m.site.step });
                return;
            }
            for (m.parts[0..m.n]) |s| @memcpy(p.m[1 - from].s.span(s), p.m[from].s.span(s));
            if (p.withhold.flag == m.flag and p.withhold.rank == 1 - from) continue;
            p.m[1 - from].s.raise(m.flag, p.c.epoch);
        }
    }

    fn run(p: *Play, c: Chunk) !void {
        p.c = c;
        for (p.m) |m| m.publish(c);
        var th: [7]std.Thread = undefined;
        th[0] = try std.Thread.spawn(.{}, card, .{p});
        for (0..2) |k| {
            th[1 + k] = try std.Thread.spawn(.{}, igpu, .{ p, k });
            th[3 + k] = try std.Thread.spawn(.{}, host, .{ p, k });
            th[5 + k] = try std.Thread.spawn(.{}, link, .{ p, k });
        }
        for (th) |x| x.join();
    }

    fn open(wait_ns: u64) !Play {
        var a = try Fill.map(0);
        errdefer a.unmap();
        const b = try Fill.map(1);
        a.init(0, wait_ns);
        b.init(1, wait_ns);
        return .{ .m = .{ a, b } };
    }

    fn close(p: *Play) void {
        for (&p.m) |*m| m.unmap();
    }
};

fn now() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

test "chunks of every shape one after the other, across the epoch's wrap: no place is read before or after its time" {
    var p = try Play.open(20 * std.time.ns_per_s);
    defer p.close();
    for (p.m) |m| m.setFlags(0xfffffffc);
    var e: u32 = 0xfffffffd;
    for ([_][2]usize{ .{ 2048, 0 }, .{ 1024, 128 }, .{ 2048, 128 }, .{ 1537, 1 }, .{ 1100, 0 }, .{ 2047, 77 } }) |x| {
        try p.run(chunkOf(x[0], x[1], e));
        for (p.m) |m| try t.expect(!m.s.failed());
        try t.expectEqual(@as(u32, 0), p.wrong.load(.monotonic));
        e +%= 1;
    }
    // the check itself sees a wrong byte
    p.m[0].bytesAt(&p.c, .xf, 1, 20)[0] ^= 1;
    p.check(0, .xf, 1, 20);
    try t.expectEqual(@as(u32, 1), p.wrong.load(.monotonic));
}

test "a flag that never comes: every waiter on both ranks ends, and its line says what was missing" {
    const Case = struct { rank: usize, r: Region, part: usize, index: usize, by: slab.By };
    for ([_]Case{
        .{ .rank = 0, .r = .emb, .part = 1, .index = 0, .by = .card },
        .{ .rank = 0, .r = .xf, .part = 2, .index = 7, .by = .igpu },
        .{ .rank = 1, .r = .xf, .part = 0, .index = 20, .by = .igpu },
        .{ .rank = 0, .r = .own0, .part = 0, .index = 19, .by = .card },
        .{ .rank = 0, .r = .own1, .part = 1, .index = 3, .by = .card },
        .{ .rank = 0, .r = .eg0, .part = 2, .index = 1, .by = .card },
        .{ .rank = 1, .r = .eg1, .part = 0, .index = 0, .by = .link },
        .{ .rank = 1, .r = .back, .part = 0, .index = 0, .by = .igpu },
    }) |x| {
        var p = try Play.open(150 * std.time.ns_per_ms);
        defer p.close();
        p.withhold = .{ .rank = x.rank, .flag = fill.flagAt(x.r, x.part, x.index) };
        const t0 = now();
        try p.run(chunkOf(2048, 128, 1)); // (it returns: every thread ended)
        try t.expect(now() - t0 < 5 * std.time.ns_per_s);
        try t.expectEqual(@as(u32, 0), p.wrong.load(.monotonic)); // nobody went on with bytes that had not come
        const f = p.m[x.rank].s.fault(x.by) orelse return error.NoFault;
        if (x.by == .link) { // (rank 1's sender)
            const m = fill.toRank0(&p.c, 0).?;
            try t.expectEqual(fill.flagAt(x.r, x.part, x.index), m.flag);
            try t.expectEqual(m.site, p.gave_up[1].?);
            if (f.why == .peer) continue;
        }
        try t.expectEqual(x.r.at(), f.at);
        try t.expectEqual(x.part, f.group);
        try t.expectEqualStrings(@tagName(x.r), fill.atName(f.at));
    }
}

test "publish: no flag of an old chunk passes for a new one's; the epochs' rewrite; init" {
    var f = try Fill.map(1);
    defer f.unmap();
    f.init(1, 1000);
    try t.expectEqual(fill.magic, f.s.at(slab.Head, 0).magic);
    const third = fill.flagAt(.xf, 2, 20); // (a chunk of two parts never raises it)
    f.s.raise(third, 5);
    var e: u32 = 0;
    for (0..5) |_| {
        e +%= 1 << 30;
        f.publish(chunkOf(1024, 0, e));
        try t.expect(!f.s.isUp(third, e) and f.s.isUp(third, e -% 1) and f.s.isUp(fill.desc_off, e));
    }
    try t.expectEqual(chunkOf(1024, 0, e), f.chunk().*);
    f.s.fail(.igpu, .{ .why = .timeout, .at = Region.back.at() });
    f.init(1, 1000);
    try t.expect(!f.s.failed() and !f.s.isUp(third, 1));
}

test "a fault of one slab ends the other's waits, and says where it came from" {
    var f = try Fill.map(1);
    defer f.unmap();
    f.init(1, 1000);
    var d = try slab.Slab.map();
    defer d.unmap();
    d.init(1, 1000);
    try t.expect(!fill.carry(f.s, d) and !fill.carry(d, f.s) and !d.failed());
    f.s.fail(.igpu, .{ .why = .timeout, .at = Region.xf.at(), .group = 2, .layer = 9 });
    try t.expect(fill.carry(f.s, d));
    try t.expectEqual(slab.Fault{ .why = .stopped, .at = Region.xf.at(), .group = 2, .step = 9 }, d.fault(.host).?);
    try t.expectEqualStrings("xf", fill.atName(d.fault(.host).?.at));
    try t.expectEqualStrings("ret", fill.atName(.ret));
    try t.expectEqualStrings("?", fill.atName(@fromBackingInt(@intCast(99))));
}

test "the encoder's half of the state: the first bytes of the whole's order, without pool 20 and rings 20 to 39" {
    try t.expectEqual(20 * slab.ring_bytes + 6 * slab.raw_bytes, fill.encoder_image_bytes);
    var whole: [slab.pool_spans]slab.PoolSpan = undefined;
    var half: [slab.pool_spans]slab.PoolSpan = undefined;
    const all = try slab.poolSpans(4096, 2048, 4096, &whole);
    const n = try fill.encoderPoolSpans(4096, 2048, 4096, &half);
    try t.expectEqual(2048 / 2 * 3 * (256 + 32 + 64 + 4), n);
    try t.expect(n < all);
    for (half[0..fill.encoder_spans], whole[0..fill.encoder_spans]) |a, b| {
        try t.expectEqual(b, a);
        try t.expect(slab.pool_layers[a.pool] < fill.layers and a.off + a.len <= n);
    }
    // one chunk's rows and the image fit one staging buffer together
    try t.expect(n + fill.encoder_image_bytes <= slab.state_step);
}
