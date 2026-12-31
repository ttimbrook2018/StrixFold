//! Stand-ins for a prompt chunk's GPUs and hosts around link_core.zig, as link_play.zig has them for rounds.

// CPU threads raise the flags in the order the kernels do, and check every byte the link brought.

const std = @import("std");
const slab = @import("slab.zig");
const fill = @import("fill_slab.zig");
const core = @import("link_core.zig");
const now = core.monotonicNs;
const Fill = fill.Fill;
const Chunk = fill.Chunk;

pub const End = struct { mem: Fill, link: *core.Core };

pub const How = struct {
    check: bool = true,
    /// one flag in four comes up to this much later
    late_ns: u64 = 0,
    /// this rank's begin comes so much later
    begin_ns: u64 = 0,
    /// this flag never comes: the message `mute_i` of this rank's own list
    mute_i: ?usize = null,
    seed: u64 = 1,
    limit_ns: u64 = 30 * std.time.ns_per_s,
};

fn word(epoch: u32, m: *const slab.Message, part: usize, i: usize) u64 {
    const seed = (@as(u64, epoch) << 32 | @as(u32, @bitCast(m.site))) *% 0x9E3779B97F4A7C15 +% part;
    return (seed ^ seed >> 29) +% i *% 0xD6E8FEB86659FD93;
}

fn words(mem: Fill, p: slab.Span) []u64 {
    return @alignCast(std.mem.bytesAsSlice(u64, mem.s.span(p)));
}

fn write(mem: Fill, epoch: u32, m: *const slab.Message) void {
    for (m.parts[0..m.n], 0..) |p, k| for (words(mem, p), 0..) |*x, i| {
        x.* = word(epoch, m, k, i);
    };
}

fn holds(mem: Fill, epoch: u32, m: *const slab.Message) bool {
    for (m.parts[0..m.n], 0..) |p, k| {
        var bad: u64 = 0;
        for (words(mem, p), 0..) |x, i| bad |= x ^ word(epoch, m, k, i);
        if (bad != 0) return false;
    }
    return true;
}

/// One stream of kernels, or a host's thread, on a rank.
const Player = struct {
    e: End,
    x: *const Chunk,
    how: *const How,
    rank: u32,
    prng: std.Random.DefaultPrng,
    result: anyerror!void = {},

    fn list(p: *const Player, rank: u32, i: usize) ?slab.Message {
        return if (rank == 0) fill.toRank1(p.x, i) else fill.toRank0(p.x, i);
    }

    /// This rank's message i: its bytes, then its flag.
    fn give(p: *Player, i: usize) void {
        const m = p.list(p.rank, i).?;
        const r = p.prng.random();
        if (p.how.late_ns > 0 and r.uintLessThan(u32, 4) == 0) core.sleepNs(r.uintLessThan(u64, p.how.late_ns));
        if (p.how.check) write(p.e.mem, p.x.epoch, &m);
        if (p.how.mute_i != i) p.e.mem.s.raise(m.flag, p.x.epoch);
    }

    /// The other rank's message i: its flag, then its bytes.
    fn take(p: *Player, i: usize) !void {
        const m = p.list(1 - p.rank, i).?;
        const t0 = now();
        var turns: u32 = 0;
        while (!p.e.mem.s.isUp(m.flag, p.x.epoch)) {
            turns +%= 1;
            if (turns % 1024 == 0 and (p.e.mem.s.failed() or now() - t0 > p.how.limit_ns)) return error.Broken;
            std.atomic.spinLoopHint();
        }
        if (p.how.check and !holds(p.e.mem, p.x.epoch, &m)) return error.WrongBytes;
    }

    /// Where a message is in rank 1's list.
    fn find(x: *const Chunk, kind: fill.Kind, part: usize, layer: usize) usize {
        var i: usize = 0;
        while (fill.toRank0(x, i)) |m| : (i += 1) {
            if (@backingInt(m.site.kind) == @backingInt(kind) and m.site.group == part and m.site.step == layer) return i;
        }
        unreachable;
    }

    /// Rank 0's card: a part's x once both partials of the layer before are read; back last.
    fn card(p: *Player) !void {
        const n: usize = p.x.parts;
        for (0..fill.layers + 1) |l| for (0..n) |part| {
            if (l > 0) try p.take(find(p.x, .own1, part, l - 1));
            if (p.x.engram != 0 and std.mem.indexOfScalar(usize, &fill.engram_at, l) != null) try p.take(find(p.x, .engram, part, l));
            p.give(l * n + part);
        };
        if (p.x.back_count > 0) p.give((fill.layers + 1) * n);
    }

    /// Rank 1's iGPU: take and give, layer by layer; layer 20's take; back.
    fn igpu(p: *Player) !void {
        const n: usize = p.x.parts;
        for (0..fill.layers + 1) |l| for (0..n) |part| {
            try p.take(l * n + part);
            if (l < fill.layers) p.give(find(p.x, .own1, part, l));
        };
        if (p.x.back_count > 0) try p.take((fill.layers + 1) * n);
    }

    /// Rank 1's host: Engram's rows, the later layer's first when the seed is odd.
    fn host(p: *Player) !void {
        if (p.x.engram == 0) return;
        for (0..fill.engram_layers) |j| for (0..p.x.parts) |part|
            p.give(find(p.x, .engram, part, fill.engram_at[if (p.how.seed % 2 == 1) fill.engram_layers - 1 - j else j]));
    }

    fn run(p: *Player, comptime f: fn (*Player) anyerror!void) void {
        p.result = f(p);
        if (p.result == error.WrongBytes) p.e.mem.s.fail(.host, .{ .why = .data });
    }
};

const canary: u64 = 0x5AFE_C0DE_5AFE_C0DE;

/// The first bytes past the chunk's rows of what comes to this rank: the link must leave them alone.
fn past(rank: u32, x: *const Chunk) [2]slab.Span {
    const n: usize = x.rows;
    const spare: usize = @min(8, fill.max_rows - n);
    const back_spare: usize = @min(1, fill.back_rows - x.back_count);
    const own: slab.Span = .{ .off = fill.own1_off + n * fill.own_row, .len = spare * fill.own_row };
    const xf: slab.Span = .{ .off = fill.xf_off + n * fill.x_row, .len = spare * fill.x_row };
    const back: slab.Span = .{ .off = fill.back_h_off + x.back_count * fill.h_row, .len = back_spare * fill.h_row };
    return if (rank == 0) .{ own, .{ .off = own.off, .len = 0 } } else .{ xf, back };
}

/// A whole chunk on this rank, as Join.run will run it. The link's own error comes before the players'.
pub fn chunk(rank: u32, e: End, x: *const Chunk, how: How) !void {
    if (how.check) for (past(rank, x)) |p| @memset(words(e.mem, p), canary);
    e.mem.publish(x.*);
    if (how.begin_ns > 0) core.sleepNs(how.begin_ns);
    try e.link.beginChunk(x);
    var gpu: Player = .{ .e = e, .x = x, .how = &how, .rank = rank, .prng = .init(how.seed) };
    var host = gpu;
    host.prng = .init(how.seed +% 99);
    const th: ?std.Thread = if (rank == 1) try std.Thread.spawn(.{}, struct {
        fn f(p: *Player) void {
            p.run(Player.host);
        }
    }.f, .{&host}) else null;
    if (rank == 0) gpu.run(Player.card) else gpu.run(Player.igpu);
    const done = e.link.finishChunk();
    if (th) |t| t.join();
    if (gpu.result == error.WrongBytes) return error.WrongBytes;
    try done;
    try gpu.result;
    if (how.check) for (past(rank, x)) |p| for (words(e.mem, p)) |w| if (w != canary) return error.WroteTooFar;
}

/// Every flag of this rank up at once, so that both cables carry both ways without a pause: the link's rate.

/// No byte is checked (all layers share their places). Returns the time from begin to finish.
pub fn flood(rank: u32, e: End, x: *const Chunk) !u64 {
    e.mem.publish(x.*);
    var i: usize = 0;
    while (if (rank == 0) fill.toRank1(x, i) else fill.toRank0(x, i)) |m| : (i += 1) e.mem.s.raise(m.flag, x.epoch);
    const t0 = now();
    try e.link.beginChunk(x);
    try e.link.finishChunk();
    return now() - t0;
}

pub fn shape(epoch: u32, rows: usize, back: usize) Chunk {
    var x = fill.describe(0, 0, 4096, rows, 4096 + rows - back) catch unreachable;
    x.epoch = epoch;
    return x;
}

/// Bytes of a rank's messages before message i, headers included; on cable k of `cables`.
pub fn sent(x: *const Chunk, rank: u32, k: usize, cables: usize, i: usize) u64 {
    var n: u64 = 0;
    for (0..i) |j| {
        const m = (if (rank == 0) fill.toRank1(x, j) else fill.toRank0(x, j)) orelse break;
        const h = core.half(m.len(), cables, k);
        n += @sizeOf(slab.Wire) + h.hi - h.lo;
    }
    return n;
}
