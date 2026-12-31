//! Stand-ins for the GPUs around link_core.zig: a CPU thread a rank raises the kernels' flags and checks every byte.
const std = @import("std");
const slab = @import("slab.zig");
const core = @import("link_core.zig");
const now = core.monotonicNs;

/// When a message's flag went up, shared by two ranks in one process (loopback): one-way times.
pub const Clock = struct {
    x: [slab.max_groups][slab.layers]std.atomic.Value(u64) = @splat(@splat(.init(0))),
    part: [slab.max_groups][slab.layers]std.atomic.Value(u64) = @splat(@splat(.init(0))),
    /// x's one-way times: rank 1 adds them, rank 0 takes them between rounds
    x_took: std.array_list.Managed(u64),
};

pub const Times = struct {
    const List = std.array_list.Managed(u64);
    /// rank 0: x's flag up to part 1's flag up, layers 1 to 39
    trip: List,
    /// the same of layer 0; rank 1: begin() to layer 0's x
    first: List,
    /// one way (Clock)
    part: List,
    wake: List,

    pub fn init(a: std.mem.Allocator) Times {
        return .{ .trip = .init(a), .first = .init(a), .part = .init(a), .wake = .init(a) };
    }
    pub fn clear(t: *Times) void {
        inline for (.{ &t.trip, &t.first, &t.part, &t.wake }) |l| l.clearRetainingCapacity();
    }
};

pub const How = struct {
    check: bool = true,
    /// rank 0 waits this long after a part before the group's next x (the card's and the iGPU's work)
    gap_ns: u64 = 0,
    /// and this long after begin() before layer 0's (the embedding and layer 0's attention)
    first_ns: u64 = 0,
    clock: ?*Clock = null,
    times: ?*Times = null,
    limit_ns: u64 = 10 * std.time.ns_per_s,
};

/// One rank's end.
pub const End = struct { mem: slab.Slab, link: *core.Core };

fn word(epoch: u32, m: *const slab.Message, part: usize, i: usize) u64 {
    const seed = (@as(u64, epoch) << 32 | @as(u32, @bitCast(m.site))) *% 0x9E3779B97F4A7C15 +% part;
    return (seed ^ seed >> 29) +% i *% 0xD6E8FEB86659FD93;
}

fn fill(mem: slab.Slab, epoch: u32, m: *const slab.Message) void {
    for (m.parts[0..m.n], 0..) |p, k| {
        const w: []u64 = @alignCast(std.mem.bytesAsSlice(u64, mem.span(p)));
        for (w, 0..) |*x, i| x.* = word(epoch, m, k, i);
    }
}

fn holds(mem: slab.Slab, epoch: u32, m: *const slab.Message) bool {
    for (m.parts[0..m.n], 0..) |p, k| {
        const w: []const u64 = @alignCast(std.mem.bytesAsSlice(u64, mem.span(p)));
        var bad: u64 = 0;
        for (w, 0..) |x, i| bad |= x ^ word(epoch, m, k, i);
        if (bad != 0) return false;
    }
    return true;
}

fn broken(e: End, t0: u64, limit: u64) bool {
    return e.mem.failed() or now() - t0 > limit;
}

/// The card and rank 0's iGPU: both groups' x of layer 0; a group's next x once its part 1 is there; then the taps.
fn card(e: End, d: *const slab.Desc, how: How) !void {
    const n: usize = d.groups;
    const t0 = now();
    var at: [slab.max_groups]usize = @splat(0); // the layer whose x is next or whose part is awaited
    var up: [slab.max_groups]u64 = undefined;
    var due: [slab.max_groups]?u64 = @splat(t0 + how.first_ns);
    var left = n * slab.layers;
    var turns: u32 = 0;
    while (left > 0) {
        for (0..n) |g| {
            const i = at[g] * n + g;
            if (due[g]) |t| {
                if (now() < t) continue;
                due[g] = null;
                const m = slab.toRank1(d, i).?;
                if (how.check) fill(e.mem, d.epoch, &m);
                up[g] = now();
                if (how.clock) |k| k.x[g][at[g]].store(up[g], .release);
                e.mem.raise(m.flag, d.epoch);
            }
            if (at[g] == slab.layers or !e.mem.isUp(slab.flagAt(.r1, g, at[g]), d.epoch)) continue;
            const t = now();
            if (how.times) |s| {
                try (if (at[g] == 0) &s.first else &s.trip).append(t - up[g]);
                if (how.clock) |k| try s.part.append(t - k.part[g][at[g]].load(.acquire));
            }
            if (how.check and !holds(e.mem, d.epoch, &slab.part1(d, g, at[g]))) return error.WrongBytes;
            left -= 1;
            at[g] += 1;
            if (at[g] < slab.layers) due[g] = t + how.gap_ns;
        }
        turns +%= 1;
        if (turns % 1024 == 0 and broken(e, t0, how.limit_ns)) return error.Broken;
        if (e.link.o.share) std.Thread.yield() catch {} else std.atomic.spinLoopHint();
    }
    var r: usize = 0;
    while (slab.toRank0(d, r)) |m| : (r += 1) if (m.site.kind == .engram) {
        if (!e.mem.isUp(m.flag, d.epoch) or (how.check and !holds(e.mem, d.epoch, &m))) return error.WrongBytes;
    };
    if (d.taps != 0) for (0..n) |g| {
        const m = slab.toRank1(d, n * slab.layers + g).?;
        if (how.check) fill(e.mem, d.epoch, &m);
        e.mem.raise(m.flag, d.epoch);
    };
}

/// Rank 1's iGPU: a part for every x, in its stream's order; and its host: the Engram rows.
fn experts(e: End, d: *const slab.Desc, how: How) !void {
    var turns: u32 = 0;
    var i: usize = 0;
    const t0 = now();
    while (slab.toRank0(d, i)) |m| {
        const g = m.site.group;
        const l = m.site.step;
        if (m.site.kind == .engram) {
            if (how.check) fill(e.mem, d.epoch, &m);
            e.mem.raise(m.flag, d.epoch);
            i += 1;
            continue;
        }
        if (e.mem.isUp(slab.flagAt(.pub_x, g, l), d.epoch)) {
            const t = now();
            if (how.times) |s| {
                if (l == 0) try s.first.append(t - t0);
                if (how.clock) |k| try k.x_took.append(t - k.x[g][l].load(.acquire));
            }
            if (how.check and !holds(e.mem, d.epoch, &slab.toRank1(d, l * d.groups + g).?)) return error.WrongBytes;
            if (how.check) fill(e.mem, d.epoch, &m);
            if (how.clock) |k| k.part[g][l].store(now(), .release);
            e.mem.raise(m.flag, d.epoch);
            i += 1;
            continue;
        }
        turns +%= 1;
        if (turns % 1024 == 0 and broken(e, t0, how.limit_ns)) return error.Broken;
        if (e.link.o.share) std.Thread.yield() catch {} else std.atomic.spinLoopHint();
    }
}

/// A whole round on this rank, as forward.zig will run it.
pub fn round(rank: u32, e: End, d: *const slab.Desc, how: How) !void {
    e.mem.publish(d.*);
    try e.link.begin(d);
    const played = if (rank == 0) card(e, d, how) else experts(e, d, how);
    if (played == error.WrongBytes) e.mem.fail(.host, .{ .why = .data });
    const done = e.link.finish();
    if (played == error.WrongBytes) return played;
    try done;
    try played;
    if (how.times) |s| try s.wake.appendSlice(e.link.woke_ns[0 .. 2 * e.link.cables]);
    if (rank == 1 and how.check and d.taps != 0) for (0..d.groups) |g| {
        if (!holds(e.mem, d.epoch, &slab.toRank1(d, d.groups * slab.layers + g).?)) return error.WrongBytes;
    };
}

/// Rank 1 starts when rank 0 does, as after a verify frame.
pub fn meet(rank: u32, e: End) !void {
    var word_: u64 = 1;
    const site: slab.Site = .{ .kind = .state };
    if (rank == 0) try e.link.push(site, std.mem.asBytes(&word_)) else try e.link.pull(site, std.mem.asBytes(&word_));
}

pub fn desc(epoch: u32, rows: usize, taps: bool) slab.Desc {
    const s = slab.split(rows);
    return .{ .epoch = epoch, .rows = @intCast(rows), .groups = s.groups, .start = s.start, .count = s.count, .head = 0, .taps = @intFromBool(taps), .streams = 1, .bucket = 0 };
}

/// `n` rounds of random shapes from round `epoch` on, every byte checked; before one in eight, a state's transfer.
pub fn soak(rank: u32, end: End, epoch: u32, n: usize, seed: u64) !void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    end.mem.setFlags(epoch -% 1);
    end.mem.raise(slab.desc_off, epoch -% 1);
    for (0..n) |k| {
        if (r.uintLessThan(u32, 8) == 0) {
            const sizes = [_]usize{ 32, slab.image_bytes, 1 + r.uintLessThan(usize, slab.state_step) };
            for (sizes, 0..) |len, j| {
                const site: slab.Site = .{ .kind = .state, .group = @intCast(j) };
                const m: slab.Message = .{ .site = site, .flag = 0, .parts = .{ .{ .off = slab.state_off, .len = len & ~@as(usize, 7) }, undefined, undefined }, .n = 1 };
                const e = end.mem.desc().epoch;
                const bytes = end.mem.span(.{ .off = slab.state_off, .len = len });
                if (rank == 0) {
                    fill(end.mem, e, &m);
                    @memset(bytes[m.len()..], 0xA5);
                    try end.link.push(site, bytes);
                } else {
                    @memset(bytes, 0);
                    try end.link.pull(site, bytes);
                    if (!holds(end.mem, e, &m) or !std.mem.allEqual(u8, bytes[m.len()..], 0xA5)) return error.WrongBytes;
                }
            }
        }
        try round(rank, end, &desc(epoch +% @as(u32, @intCast(k)), 1 + r.uintLessThan(usize, slab.max_rows), r.uintLessThan(u32, 4) != 0), .{});
    }
}
