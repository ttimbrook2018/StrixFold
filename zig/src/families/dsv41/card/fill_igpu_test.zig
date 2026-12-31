//! card_fill.hip's kernels on the host's CPU (tools/dsv41-hip/card/cpu_shim), launched by fill_igpu.zig on a real slab.
const std = @import("std");
const gpu = @import("gpu");
const api = @import("fill_api.zig");
const igpu = @import("fill_igpu.zig");
const decode_slab = @import("slab.zig");
const slab = api.slab;
const Fill = slab.Fill;
const t = std.testing;

extern fn tf_cpu_launch(symbol: [*:0]const u8, grid: u32, block: u32, args: [*]const ?*anyopaque) c_int;
/// The kernels' count of finished blocks: zero between launches.
extern fn tf_cpu_blocks() u32;
extern fn memcmp(a: [*]const u8, b: [*]const u8, n: usize) c_int;

fn sleepMs(ms: u64) void {
    const ts: std.c.timespec = .{ .sec = @intCast(ms / 1000), .nsec = @intCast(ms % 1000 * 1_000_000) };
    _ = std.c.nanosleep(&ts, null);
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

const canary = 0xa5;
const x_rows = slab.part_rows + 1; // one more than a part: nothing may be written there

const Rig = struct {
    driver: gpu.Driver,
    s: gpu.Stream,
    k: api.igpu.Kernels,
    mem: Fill,
    hip: u64,
    x: []align(4096) u8,
    h: []align(4096) u8,
    pre: []align(4096) u8,
    /// Random words: what a (part, layer, epoch) holds is a run of them from its own place on.
    ref: []align(4096) u8,
    saved: @TypeOf(gpu.launch.before),

    const slack = 1 << 20;

    fn run(f: gpu.abi.Function, gx: c_uint, _: c_uint, _: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: gpu.abi.Stream, a: gpu.abi.Params, _: gpu.abi.Params) callconv(.c) gpu.abi.Result {
        return @intCast(tf_cpu_launch(@ptrCast(f), gx, bx, a.?));
    }

    fn init(r: *Rig, rank: u32, wait_ns: u64) !void {
        const a = t.allocator;
        r.saved = gpu.launch.before;
        gpu.launch.before = null;
        r.driver.api.hipModuleLaunchKernel = run;
        r.s = .{ .d = &r.driver, .handle = @ptrFromInt(0x1000) };
        const fun = struct {
            fn at(d: *gpu.Driver, name: [*:0]const u8) gpu.Function {
                return .{ .d = d, .handle = @ptrCast(@constCast(name)) };
            }
        }.at;
        r.k = .{ .take = fun(&r.driver, "tf_ds_card_fill_take"), .give = fun(&r.driver, "tf_ds_card_fill_give"), .back = fun(&r.driver, "tf_ds_card_fill_back") };
        r.mem = try .map(rank);
        r.hip = @intFromPtr(r.mem.s.mem.ptr);
        r.mem.init(rank, wait_ns);
        r.x = try a.alignedAlloc(u8, .fromByteUnits(4096), x_rows * slab.x_row);
        r.h = try a.alignedAlloc(u8, .fromByteUnits(4096), (slab.back_rows + 1) * slab.h_row);
        r.pre = try a.alignedAlloc(u8, .fromByteUnits(4096), (slab.back_rows + 1) * slab.pre_row);
        r.ref = try a.alignedAlloc(u8, .fromByteUnits(4096), slab.part_rows * slab.own_row + slack);
        var rng: std.Random.DefaultPrng = .init(41);
        rng.random().bytes(r.ref);
    }

    fn deinit(r: *Rig) void {
        for ([_][]align(4096) u8{ r.x, r.h, r.pre, r.ref }) |b| t.allocator.free(b);
        r.mem.unmap();
        gpu.launch.before = r.saved;
    }

    /// n bytes for a region's part at a layer in an epoch; 16-byte steps, as own is read in such words.
    fn want(r: *const Rig, what: slab.Region, part: usize, layer: usize, epoch: u32, n: usize) []align(16) const u8 {
        const key = std.hash.int((@as(u64, epoch) << 32) | (@as(u64, @backingInt(what)) << 16) | (part << 8) | layer);
        return @alignCast(r.ref[key % (slack / 16) * 16 ..][0..n]);
    }

    fn clear(r: *Rig) void {
        for ([_][]align(4096) u8{ r.x, r.h, r.pre }) |b| @memset(b, canary);
    }
};

fn eql(a: []const u8, b: []const u8) !void {
    try t.expectEqual(a.len, b.len);
    if (memcmp(a.ptr, b.ptr, a.len) != 0) {
        const i = std.mem.indexOfDiff(u8, a, b).?;
        std.debug.print("byte {d} of {d} differs: {x} for {x}\n", .{ i, a.len, b[i], a[i] });
        return error.WrongBytes;
    }
}

fn untouched(b: []const u8) !void {
    if (b.len == 0) return;
    if (b[0] != canary or memcmp(b.ptr, b.ptr + 1, b.len - 1) != 0) return error.Overwritten;
}

fn ownOf(rank: u32) slab.Region {
    return if (rank == 0) .own0 else .own1;
}

/// A chunk whose last part has n rows behind one of 1,024 (more shapes than describe makes; the layout allows them).
fn wide(n: usize, epoch: u32) slab.Chunk {
    return .{ .epoch = epoch, .rows = @intCast(1024 + n), .parts = 2, .slot = 0, .base = 0, .start = 0, .replay = 1 << 20, .back_first = @intCast(1024 + n), .back_count = 0, .cut = .{ 0, 1024, @intCast(1024 + n), @intCast(1024 + n) } };
}

test "take and give, every row count from 512 to 1,024 (rank 1: every 32nd): the part's bytes where they belong and no other" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    for ([_]u32{ 0, 1 }) |rank| {
        var r: Rig = undefined;
        try r.init(rank, 5_000_000_000);
        defer r.deinit();
        const s = r.mem.s;
        const own = ownOf(rank);
        const region = s.span(.{ .off = if (rank == 0) slab.own0_off else slab.own1_off, .len = slab.max_rows * slab.own_row });
        for (512..1025) |n| {
            if (rank == 1 and n % 32 != 0) continue; // (own1's place is all that differs)
            const c = wide(n, @intCast(n));
            const l = n % slab.layers;
            r.mem.publish(c);
            const xw = r.want(.xf, 1, l, c.epoch, n * slab.x_row);
            @memcpy(r.mem.bytesAt(&c, .xf, 1, l), xw);
            s.raise(slab.flagAt(.xf, 1, l), c.epoch);
            @memset(r.x[n * slab.x_row ..][0..slab.x_row], canary);
            try igpu.take(&r.k, r.s, r.hip, &c, 1, l, @intFromPtr(r.x.ptr));
            try eql(xw, r.x[0..xw.len]);
            try untouched(r.x[n * slab.x_row ..][0..slab.x_row]);

            const at = slab.spanOf(&c, own, 1, l);
            const before = region[1023 * slab.own_row ..][0..slab.own_row];
            const after = region[(1024 + n) * slab.own_row ..][0..if (n == 1024) 0 else slab.own_row];
            @memset(before, canary);
            @memset(after, canary);
            const ow = r.want(own, 1, l, c.epoch, n * slab.own_row);
            try t.expect(!s.isUp(slab.flagAt(own, 1, l), c.epoch));
            try igpu.give(&r.k, r.s, r.hip, &c, rank, 1, l, @intFromPtr(ow.ptr));
            try eql(ow, s.span(at));
            try untouched(before);
            try untouched(after);
            // its flag alone, of all of them
            for (std.enums.values(slab.Region)) |w| for (0..if (w == .back) 1 else slab.max_parts) |p| for (0..w.count()) |i| {
                const ours = (w == own or w == .xf) and p == 1 and i == l;
                try t.expectEqual(ours, s.isUp(slab.flagAt(w, p, i), c.epoch));
            };
            try t.expect(tf_cpu_blocks() == 0 and !s.failed());
        }
    }
}

test "back, every row count from 1 to 128" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var r: Rig = undefined;
    try r.init(1, 5_000_000_000);
    defer r.deinit();
    for (1..slab.back_rows + 1) |n| {
        var c = try slab.describe(0, 0, 4096, 1500, 4096 + 1500 - n);
        c.epoch = @intCast(n);
        try t.expectEqual(n, c.back_count);
        r.mem.publish(c);
        r.clear();
        const hw = r.want(.back, 0, 0, c.epoch, n * slab.h_row);
        const pw = r.want(.back, 1, 0, c.epoch, n * slab.pre_row);
        @memcpy(r.mem.bytesAt(&c, .back, 0, 0), hw);
        @memcpy(r.mem.s.span(slab.backPre(&c)), pw);
        r.mem.s.raise(slab.flagAt(.back, 0, 0), c.epoch);
        try igpu.back(&r.k, r.s, r.hip, &c, @intFromPtr(r.h.ptr), @intFromPtr(r.pre.ptr));
        try eql(hw, r.h[0..hw.len]);
        try eql(pw, r.pre[0..pw.len]);
        try untouched(r.h[hw.len..]);
        try untouched(r.pre[pw.len..]);
    }
}

/// The card (rank 1: the link) for one chunk: a part's x only once its partial of the layer before is right.
const Player = struct {
    r: *Rig,
    c: slab.Chunk,
    rank: u32,
    err: ?anyerror = null,

    fn main(p: *Player) void {
        p.play() catch |e| {
            p.err = e;
            p.r.mem.s.fail(.host, .{ .why = .data, .at = .none, .group = 0, .step = 0 });
        };
    }

    fn checkOwn(p: *Player, part: usize, l: usize) !void {
        const s = p.r.mem.s;
        const own = ownOf(p.rank);
        const flag = slab.flagAt(own, part, l);
        const t0 = nowNs();
        while (!s.isUp(flag, p.c.epoch)) {
            if (s.failed() or nowNs() - t0 > 20_000_000_000) return error.NoPartial;
            std.atomic.spinLoopHint();
        }
        const got = p.r.mem.bytesAt(&p.c, own, part, l);
        try eql(p.r.want(own, part, l, p.c.epoch, got.len), got);
        @memset(got, canary);
    }

    fn land(to: []u8, from: []const u8, late: bool) void {
        const cut = to.len - 4096;
        @memcpy(to[0..cut], from[0..cut]);
        if (late) sleepMs(2);
        @memcpy(to[cut..], from[cut..]);
    }

    fn play(p: *Player) !void {
        const s = p.r.mem.s;
        const c = &p.c;
        for (0..slab.layers + 1) |l| for (0..c.parts) |part| {
            if (l > 0) try p.checkOwn(part, l - 1);
            const to = p.r.mem.bytesAt(c, .xf, part, l);
            land(to, p.r.want(.xf, part, l, c.epoch, to.len), (l + part) % 5 == 0);
            s.raise(slab.flagAt(.xf, part, l), c.epoch);
        };
        if (c.back_count == 0) return;
        const h = p.r.mem.bytesAt(c, .back, 0, 0);
        const pre = s.span(slab.backPre(c));
        @memcpy(pre, p.r.want(.back, 1, 0, c.epoch, pre.len));
        land(h, p.r.want(.back, 0, 0, c.epoch, h.len), true);
        s.raise(slab.flagAt(.back, 0, 0), c.epoch);
    }
};

/// One whole chunk in fill_api's order 6, what every launch leaves checked.
fn chunk(r: *Rig, rank: u32, epoch: u32, rows: usize, back_rows: usize) !void {
    var c = try slab.describe(1, 0, 2048, rows, 2048 + rows - back_rows);
    c.epoch = epoch;
    r.mem.publish(c);
    var p: Player = .{ .r = r, .c = c, .rank = rank };
    const th = try std.Thread.spawn(.{}, Player.main, .{&p});
    const own = ownOf(rank);
    const ran: anyerror!void = ran: {
        for (0..slab.layers + 1) |l| for (0..c.parts) |part| step(r, &c, rank, own, part, l) catch |e| break :ran e;
        if (back_rows > 0) handBack(r, &c) catch |e| break :ran e;
    };
    ran catch r.mem.s.fail(.host, .{ .why = .data, .at = .none, .group = 0, .step = 0 });
    th.join();
    if (p.err) |e| return e;
    try ran;
    try t.expect(!r.mem.s.failed());
}

fn handBack(r: *Rig, c: *const slab.Chunk) !void {
    const n = c.back_count;
    r.clear();
    try igpu.back(&r.k, r.s, r.hip, c, @intFromPtr(r.h.ptr), @intFromPtr(r.pre.ptr));
    try eql(r.want(.back, 0, 0, c.epoch, n * slab.h_row), r.h[0 .. n * slab.h_row]);
    try eql(r.want(.back, 1, 0, c.epoch, n * slab.pre_row), r.pre[0 .. n * slab.pre_row]);
}

fn step(r: *Rig, c: *const slab.Chunk, rank: u32, own: slab.Region, part: usize, l: usize) !void {
    const n = c.part(part).n;
    try igpu.take(&r.k, r.s, r.hip, c, part, l, @intFromPtr(r.x.ptr));
    try eql(r.want(.xf, part, l, c.epoch, n * slab.x_row), r.x[0 .. n * slab.x_row]);
    if (l < slab.layers) try igpu.give(&r.k, r.s, r.hip, c, rank, part, l, @intFromPtr(r.want(own, part, l, c.epoch, n * slab.own_row).ptr));
}

test "whole chunks: 20 layers and the hand-back through the same places, both ranks, chunk after chunk" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    for ([_]u32{ 0, 1 }) |rank| {
        var r: Rig = undefined;
        try r.init(rank, 20_000_000_000);
        defer r.deinit();
        for ([_]usize{ 1027, 1536, 2048 }, [_]usize{ 77, 0, 128 }, 1..) |rows, b, e| if (rank == 0 or e < 3) try chunk(&r, rank, @intCast(e), rows, b);
    }
}

test "the epoch's wrap and the flags' rewrite: nothing of the chunk before passes" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var r: Rig = undefined;
    try r.init(0, 20_000_000_000);
    defer r.deinit();
    for ([_]u32{ 0xffffffff, (1 << 30) - 1 }) |first| {
        r.mem.init(0, 20_000_000_000);
        r.mem.setFlags(first -% 1);
        for (0..2) |i| try chunk(&r, 0, first +% @as(u32, @intCast(i)), 1024, 1);
    }
}

fn line(r: *const Rig) ?decode_slab.Fault {
    return r.mem.s.fault(.igpu);
}

test "a flag that never comes: the wait ends at its limit, says what it lacked, and no data moves from then on" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var r: Rig = undefined;
    const limit = 60_000_000;
    try r.init(1, limit);
    defer r.deinit();
    for ([_]bool{ false, true }) |of_back| for ([_]u32{ 7, 0 }) |epoch| {
        r.mem.init(1, limit);
        r.mem.setFlags(epoch -% 1); // everything of the chunk before is up, and its bytes are there
        r.clear();
        var c = try slab.describe(0, 0, 0, 2048, 2000);
        c.epoch = epoch;
        r.mem.publish(c);
        const t0 = nowNs();
        if (of_back) try igpu.back(&r.k, r.s, r.hip, &c, @intFromPtr(r.h.ptr), @intFromPtr(r.pre.ptr)) else try igpu.take(&r.k, r.s, r.hip, &c, 2, 13, @intFromPtr(r.x.ptr));
        const took = nowNs() - t0;
        try t.expect(took >= limit and took < 40 * @as(u64, limit));
        const want: decode_slab.Fault = if (of_back) .{ .why = .timeout, .at = slab.Region.back.at(), .group = 0, .step = slab.layers } else .{ .why = .timeout, .at = slab.Region.xf.at(), .group = 2, .step = 13 };
        try t.expectEqual(want, line(&r).?);
        try t.expectEqual(epoch, r.mem.s.at(decode_slab.FaultLine, slab.fault_off + @sizeOf(decode_slab.FaultLine)).epoch);
        try nothingMoves(&r, &c);
        try t.expectEqual(want, line(&r).?); // the first fault stays
    };
}

/// With a fault set: every kernel at once, its flag up or not, no byte, no flag, no blocks left in the count.
fn nothingMoves(r: *Rig, c: *const slab.Chunk) !void {
    const s = r.mem.s;
    const to = r.mem.bytesAt(c, .own1, 0, 13);
    @memset(to, canary);
    s.raise(slab.flagAt(.xf, 0, 13), c.epoch);
    s.raise(slab.flagAt(.back, 0, 0), c.epoch);
    const t0 = nowNs();
    try igpu.take(&r.k, r.s, r.hip, c, 0, 13, @intFromPtr(r.x.ptr));
    try igpu.give(&r.k, r.s, r.hip, c, 1, 0, 13, @intFromPtr(r.want(.own1, 0, 13, c.epoch, to.len).ptr));
    try igpu.back(&r.k, r.s, r.hip, c, @intFromPtr(r.h.ptr), @intFromPtr(r.pre.ptr));
    try t.expect(nowNs() - t0 < 5_000_000_000);
    for ([_][]const u8{ r.x, r.h, r.pre, to }) |b| try untouched(b);
    try t.expect(!s.isUp(slab.flagAt(.own1, 0, 13), c.epoch) and tf_cpu_blocks() == 0);
}

test "another writer's fault ends a wait long before its limit; set before, it stops every kernel" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var r: Rig = undefined;
    try r.init(1, 30_000_000_000);
    defer r.deinit();
    const c = c: {
        var c = try slab.describe(0, 0, 0, 1536, 1500);
        c.epoch = 3;
        break :c c;
    };
    for ([_]decode_slab.By{ .host, .card, .link }) |by| {
        r.mem.init(1, 30_000_000_000);
        r.clear();
        r.mem.publish(c);
        const th = try std.Thread.spawn(.{}, struct {
            fn main(s: decode_slab.Slab, b: decode_slab.By) void {
                sleepMs(30);
                s.fail(b, .{ .why = .peer, .at = .none, .group = 0, .step = 0 });
            }
        }.main, .{ r.mem.s, by });
        const t0 = nowNs();
        try igpu.take(&r.k, r.s, r.hip, &c, 1, 4, @intFromPtr(r.x.ptr));
        th.join();
        try t.expect(nowNs() - t0 < 5_000_000_000);
        try t.expectEqual(decode_slab.Fault{ .why = .stopped, .at = slab.Region.xf.at(), .group = 1, .step = 4 }, line(&r).?);
        try nothingMoves(&r, &c);

        r.mem.init(1, 30_000_000_000);
        r.mem.publish(c);
        r.mem.s.fail(by, .{ .why = .driver, .at = .none, .group = 0, .step = 0 });
        try nothingMoves(&r, &c);
        try t.expectEqual(null, line(&r)); // the flags they needed were up
    }
}

test "what a chunk does not have is refused, a driver's error comes back" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    _ = &igpu.load; // (compiled here; the parameters meet the code object's when a kit is opened)
    var r: Rig = undefined;
    try r.init(0, 1_000_000);
    defer r.deinit();
    const c = try slab.describe(0, 0, 0, 1024, 1 << 20);
    try t.expectError(error.BadPart, igpu.take(&r.k, r.s, r.hip, &c, 2, 0, 0));
    try t.expectError(error.BadPart, igpu.take(&r.k, r.s, r.hip, &c, 0, 21, 0));
    try t.expectError(error.BadPart, igpu.give(&r.k, r.s, r.hip, &c, 0, 0, 20, 0));
    try t.expectError(error.BadPart, igpu.give(&r.k, r.s, r.hip, &c, 2, 0, 0, 0));
    try t.expectError(error.BadPart, igpu.back(&r.k, r.s, r.hip, &c, 0, 0));
    const fail = struct {
        fn before(_: gpu.Function, _: gpu.Config, _: *const gpu.Args) gpu.Error!void {
            return error.Invalid;
        }
    }.before;
    gpu.launch.before = fail;
    try t.expectError(error.Invalid, igpu.take(&r.k, r.s, r.hip, &c, 0, 20, 0));
}
