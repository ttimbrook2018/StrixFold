//! The card link's prompt chunks: fill_slab's messages on link_core.zig's sockets and threads, between the rounds.

// The halves and the order are a round's. Faults go to the chunks' own slab.

// No deadlock: a receiver waits for no flag, a sender only for one whose writer needs nothing behind it (PROMPT.md).

// A message (up to 21 MB) overfills a socket and stops until the peer reads: `early` ones get the longer limit.

const std = @import("std");
const slab = @import("slab.zig");
const fill_slab = @import("fill_slab.zig");
const Core = @import("link_core.zig").Core;

/// Messages of a round or a chunk at most, either way.
pub const max_messages = @max(slab.max_groups * (slab.max_steps + 1) + slab.engram_layers, fill_slab.max_parts * (fill_slab.layers + 1 + fill_slab.engram_layers) + 1);

/// What the link's threads run.
pub const Work = union(enum) {
    round: slab.Desc,
    chunk: fill_slab.Chunk,

    pub fn epoch(w: *const Work) u32 {
        return switch (w.*) {
            inline else => |*x| x.epoch,
        };
    }

    /// The i-th message of rank 0's list, or of rank 1's.
    pub fn message(w: *const Work, from: u32, i: usize) ?slab.Message {
        return switch (w.*) {
            .round => |*d| if (from == 0) slab.toRank1(d, i) else slab.toRank0(d, i),
            .chunk => |*x| if (from == 0) fill_slab.toRank1(x, i) else fill_slab.toRank0(x, i),
        };
    }
};

/// A chunk's message that may go out before the peer has begun the chunk: nothing of the peer's comes before it.
pub fn early(site: slab.Site) bool {
    return switch (@backingInt(site.kind)) {
        @backingInt(fill_slab.Kind.xf) => site.step == 0,
        @backingInt(fill_slab.Kind.engram) => site.step == fill_slab.engram_at[0],
        else => false,
    };
}

/// A fault's `at` for a message.
pub fn atOf(site: slab.Site) slab.At {
    return switch (site.kind) {
        .x => .pub_x,
        .part1 => .r1,
        .taps => .taps,
        .state => .state,
        .engram => .engram,
        else => switch (@backingInt(site.kind)) {
            @backingInt(fill_slab.Kind.xf) => fill_slab.Region.xf.at(),
            @backingInt(fill_slab.Kind.own1) => fill_slab.Region.own1.at(),
            @backingInt(fill_slab.Kind.back) => fill_slab.Region.back.at(),
            @backingInt(fill_slab.Kind.engram) => fill_slab.Region.eg1.at(),
            else => .none,
        },
    };
}

/// What the ranks tell each other in attach: the chunks' slab, which the hellos leave out.
pub const Hello = extern struct {
    magic: u32 = fill_slab.magic,
    version: u32 = fill_slab.version,
    rank: u32,
    pad0: u32 = 0,
    wait_ns: u64,
    layout: u64,
};

/// Every message's bytes and flag, for both numbers of parts at their shortest and longest.
fn layoutHash() u64 {
    var h = std.hash.Wyhash.init(fill_slab.version);
    for ([_]usize{ fill_slab.min_rows, fill_slab.three_parts - 1, fill_slab.three_parts, fill_slab.max_rows }) |rows| {
        const x = fill_slab.describe(0, 0, 0, rows, rows - fill_slab.back_rows) catch unreachable;
        for ([_]*const fn (*const fill_slab.Chunk, usize) ?slab.Message{ fill_slab.toRank1, fill_slab.toRank0 }) |list| {
            var i: usize = 0;
            while (list(&x, i)) |m| : (i += 1) {
                h.update(std.mem.asBytes(&[_]u64{ @as(u32, @bitCast(m.site)), m.flag }));
                for (m.parts[0..m.n]) |p| h.update(std.mem.asBytes(&[_]u64{ p.off, p.len }));
            }
        }
    }
    return h.final();
}

/// Core.attach's exchange over cable 1. After an error the connection is down.
pub fn agree(l: *Core, wait_ns: u64, end_ns: u64) !void {
    errdefer l.hangUp();
    const mine: Hello = .{ .rank = l.o.rank, .wait_ns = wait_ns, .layout = layoutHash() };
    var theirs: Hello = undefined;
    try l.exchange(0, std.mem.asBytes(&mine), std.mem.asBytes(&theirs), end_ns);
    var want = mine;
    want.rank = 1 - l.o.rank;
    if (std.meta.eql(theirs, want)) return;
    std.log.warn("dsv41: card link: the ranks' prompt chunks differ: here version {d}, wait {d} ms, layout {x}; rank {d} has magic {x}, version {d}, wait {d} ms, layout {x}", .{
        mine.version, mine.wait_ns / std.time.ns_per_ms, mine.layout, theirs.rank, theirs.magic, theirs.version, theirs.wait_ns / std.time.ns_per_ms, theirs.layout,
    });
    return error.Mismatch;
}
