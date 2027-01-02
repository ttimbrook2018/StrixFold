//! The host memory (one slab a rank) that the iGPU, the card and the link's threads share: layout and rules, std only.
const std = @import("std");

// EPOCH: a flag holds the last round that raised it, over u32's wrap; a waiter goes on at reached(flag, epoch).

// ORDER: a writer stores data, fences to the system, stores the flag; a reader loads the flag, fences, then loads.

// PCIe: only plain loads and stores cross it, so every word has one writer, and each kind of writer its own fault line.

// REUSE: a group's buffers serve all layers: the card publishes layer l + 1 only after l's sum, after all reads.

// FAULTS: a wait ends after Head.wait_ns or at any fault line; its waiter marks its own line and touches no data.

pub const magic: u32 = 0x42534344;
pub const version: u32 = 1;
pub const page = 4096;

/// A round's rows at most: the scheduler may fill all of them.
pub const max_rows = 16;
pub const max_groups = 2;
pub const max_group_rows = 8;
pub const layers = 40;
/// The most steps a round runs: stock 40, the loop schedule 52 (prelude 24 + core 12 x2 + coda 4).
pub const max_steps = 52;
pub const hidden = 5120;
/// Routed experts a row, as exl3_experts.decode takes them with slots = 6. The shared expert runs on the card.
pub const slots = 6;
pub const taps = 3;
pub const engram_layers = 2;
pub const engram_k = 6144;
pub const vocab = 129280;
pub const cand_stride = 528;
pub const head_dim = 512;

pub const x_row = hidden * 2;
pub const pick_row = slots * 4;
pub const part_row = hidden * 4;
pub const taps_row = taps * hidden * 2;
pub const engram_row = engram_k * 2;
pub const logits_row = vocab * 4;

fn up(n: usize, to: usize) usize {
    return std.mem.alignForward(usize, n, to);
}

pub const head_off = 0;
pub const fault_off = head_off + page;
pub const desc_off = fault_off + page;
pub const flags_off = desc_off + page;
pub const flag_group = page;
pub const flag_step = 64;

pub const x_off = 0x10000; // x, pick, wts: rank 0 card, rank 1 the link -> the iGPU's take; rank 0's link sends them
pub const pick_off = x_off + max_group_rows * x_row;
pub const wts_off = pick_off + 256;
pub const x_step = up(wts_off - x_off + max_group_rows * pick_row, page);
pub const part_step = up(max_group_rows * part_row, page);
pub const part0_off = up(x_off + max_groups * x_step, 0x10000); // unused by a round
pub const part1_off = part0_off + max_groups * part_step; // rank 1: iGPU -> link; rank 0: link -> iGPU
pub const sum_off = part1_off + max_groups * part_step; // rank 0: iGPU -> card
pub const emb_off = sum_off + max_groups * part_step; // rank 0: host -> card, before the card's first launch
pub const engram_off = emb_off + up(max_rows * x_row, page); // rank 1: host -> link; rank 0: link -> card, any time in the round
pub const engram_step = up(max_rows * engram_row, page);
pub const taps_off = engram_off + engram_layers * engram_step; // rank 0: card -> iGPU, link; rank 1: link -> iGPU
pub const tok_off = taps_off + up(max_rows * taps_row, page); // tok, cand, logits: rank 0, card -> iGPU, host
pub const cand_off = tok_off + page;
pub const logits_off = up(cand_off + max_rows * cand_stride, 0x10000);
pub const state_off = up(logits_off + max_rows * logits_row, 0x10000); // a stream's state between HIP, card and link, between rounds
pub const state_step = 16 << 20;
pub const state_bufs = 2;
pub const bytes = state_off + state_bufs * state_step;

/// The flag words' kinds, in the slab's order (two pages each, a page a group); the value + 1 is a fault's `at`.
pub const Flag = enum(u8) {
    pub_x,
    ret,
    r1,
    taps,
    head,
    engram,

    pub fn off(f: Flag) usize {
        return flags_off + @as(usize, @backingInt(f)) * max_groups * flag_group;
    }

    /// Words a group of this kind: the layers, the Engram layers (all in group 0's page), or one.
    pub fn count(f: Flag) usize {
        return switch (f) {
            .pub_x, .ret, .r1 => max_steps,
            .taps, .head => 1,
            .engram => engram_layers,
        };
    }
};

pub fn flagAt(f: Flag, group: usize, index: usize) usize {
    std.debug.assert(group < max_groups and index < f.count());
    return f.off() + group * flag_group + index * flag_step;
}

pub fn reached(flag: u32, want: u32) bool {
    return @as(i32, @bitCast(flag -% want)) >= 0;
}

pub const By = enum(u32) { host = 1, igpu = 2, card = 3, link = 4 };
pub const Why = enum(u8) {
    timeout = 1,
    /// a driver call or a launch failed
    driver = 2,
    /// the peer closed the link
    peer = 3,
    /// a message's header is not the one this rank expects
    mismatch = 4,
    /// a kernel refused its data (the index's err word)
    data = 5,
    /// this side is closing
    closed = 6,
    /// another writer's fault ended this wait; `at` is the flag it had not got. Never the first fault of a pair
    stopped = 7,
    _,
};
pub const At = enum(u8) { none = 0, pub_x = 1, ret = 2, r1 = 3, taps = 4, head = 5, engram = 6, state = 7, _ };

/// A fault word's fields: which wait or call gave up. Never 0 as a word, since `why` is not.
pub const Fault = packed struct(u32) {
    why: Why,
    at: At = .none,
    group: u8 = 0,
    /// The step of the round (or fill) protocol that gave up; 0..51 for a round.
    step: u8 = 0,
};

pub const Head = extern struct { magic: u32, version: u32, bytes: u64, wait_ns: u64, rank: u32, pad0: u32 = 0 };
pub const FaultLine = extern struct { why: u32, epoch: u32, pad: [14]u32 };

/// A round's row groups: A = the first ceil(R / 2) rows, B = the rest. A window cut in two has its later rows in B.
pub const Split = struct { groups: u32, start: [max_groups]u32, count: [max_groups]u32 };

pub fn split(rows: usize) Split {
    std.debug.assert(rows >= 1 and rows <= max_rows);
    const r: u32 = @intCast(rows);
    const a = (r + 1) / 2;
    return .{ .groups = if (r == 1) 1 else 2, .start = .{ 0, a }, .count = .{ a, r - a } };
}

/// round.HeadMode's values the card runs (its check modes are refused at start).
pub const HeadOut = enum(u32) { full = 0, argmax = 1, candidates = 3 };

/// A round for all who run it. Both ranks fill it from the same rows, so the two are equal byte for byte.
pub const Desc = extern struct {
    epoch: u32 = 0,
    rows: u32,
    groups: u32,
    start: [max_groups]u32,
    count: [max_groups]u32,
    head: u32,
    want: u32 = 0,
    taps: u32 = 1,
    engram: u32 = engram_layers,
    streams: u32,
    bucket: u32,
    /// The schedule length: layers (40, stock) or max_steps (52, loop).
    steps: u32 = layers,
    /// 0: the stock schedule; 1: the loop schedule (core twice).
    loop: u32 = 0,
    pad0: [1]u32 = @splat(0),
    id: [max_rows]i64 = @splat(0),
    pos: [max_rows]i64 = @splat(0),
    slot: [max_rows]i64 = @splat(0),
    base: [max_rows]i64 = @splat(0),
    end: [max_rows]i64 = @splat(0),

    pub fn group(d: *const Desc, g: usize) Range {
        return .{ .start = d.start[g], .n = d.count[g] };
    }

    /// Whether each slot's rows lie together, their positions increasing: the kernels' spans count on both.
    pub fn ordered(d: *const Desc) bool {
        for (1..@max(d.rows, 1)) |i| {
            if (d.slot[i] == d.slot[i - 1]) {
                if (d.pos[i] <= d.pos[i - 1]) return false;
            } else if (std.mem.indexOfScalar(i64, d.slot[0..i], d.slot[i]) != null) return false;
        }
        return true;
    }
};
pub const Range = struct { start: usize, n: usize };

/// Bytes of the slab: a message's part or a region.
pub const Span = struct { off: usize, len: usize };

pub const Kind = enum(u8) { x = 1, part1 = 2, taps = 3, state = 4, engram = 5, _ };
/// What a link message carries, in its header as a u32.
pub const Site = packed struct(u32) { kind: Kind, group: u8 = 0, step: u8 = 0, pad: u8 = 0 };
/// Before every message on the wire, little-endian. epoch: the round's; for state, the last round's.
pub const Wire = extern struct { magic: u32 = magic, site: u32, epoch: u32, len: u32 };

/// One message of a round: sent once `flag` is up; the receiver stores the parts at the same offsets, then raises it.
pub const Message = struct {
    site: Site,
    flag: usize,
    parts: [3]Span,
    n: usize,

    pub fn len(m: *const Message) usize {
        var t: usize = 0;
        for (m.parts[0..m.n]) |p| t += p.len;
        return t;
    }
};

/// Rank 0's i-th message of a round: x of A0, B0, A1, .. B51, then the taps of A and of B; null: no more.
pub fn toRank1(d: *const Desc, i: usize) ?Message {
    const n = d.steps * d.groups;
    if (i >= n) {
        const g = i - n;
        if (d.taps == 0 or g >= d.groups) return null;
        const part: Span = .{ .off = taps_off + d.start[g] * taps_row, .len = d.count[g] * taps_row };
        return .{ .site = .{ .kind = .taps, .group = @intCast(g) }, .flag = flagAt(.taps, g, 0), .parts = .{ part, undefined, undefined }, .n = 1 };
    }
    const g = i % d.groups;
    const l = i / d.groups;
    const r: usize = d.count[g];
    const o = g * x_step;
    return .{
        .site = .{ .kind = .x, .group = @intCast(g), .step = @intCast(l) },
        .flag = flagAt(.pub_x, g, l),
        .parts = .{ .{ .off = x_off + o, .len = r * x_row }, .{ .off = pick_off + o, .len = r * pick_row }, .{ .off = wts_off + o, .len = r * pick_row } },
        .n = 3,
    };
}

/// The Engram layers of the model, in the slab's order.
pub const engram_at = [engram_layers]usize{ 1, 14 };

/// Rank 1's i-th message of a round: its partials A0, B0, A1, .. B51, each Engram layer's rows ahead of their need.
pub fn toRank0(d: *const Desc, i: usize) ?Message {
    var k = i;
    if (d.engram != 0) for (engram_at, 0..) |l, j| {
        const at = if (j == 0) 0 else j + (l - 1) * d.groups;
        if (i == at) return engramRows(d, j);
        if (i > at) k -= 1;
    };
    if (k >= d.steps * d.groups) return null;
    return part1(d, k % d.groups, k / d.groups);
}

fn engramRows(d: *const Desc, j: usize) Message {
    const part: Span = .{ .off = engram_off + j * engram_step, .len = d.rows * engram_row };
    return .{ .site = .{ .kind = .engram, .step = @intCast(engram_at[j]) }, .flag = flagAt(.engram, 0, j), .parts = .{ part, undefined, undefined }, .n = 1 };
}

/// Rank 1's partials of a group at a step.
pub fn part1(d: *const Desc, g: usize, l: usize) Message {
    const part: Span = .{ .off = part1_off + g * part_step, .len = d.count[g] * part_row };
    return .{ .site = .{ .kind = .part1, .group = @intCast(g), .step = @intCast(l) }, .flag = flagAt(.r1, g, l), .parts = .{ part, undefined, undefined }, .n = 1 };
}

// ---- the state's bytes in a staging buffer ----

pub const ring_rows = 144;
pub const raw_rows = 64;
/// A slot image in Model.snapCopy's order: 40 rings, then raw kv and raw score of layers 2, 8 and 14.
pub const ring_bytes = ring_rows * head_dim * 2;
pub const raw_bytes = raw_rows * head_dim * 4;
/// The loop schedule's pass-1 rings: the core layers (24..35), each a window ring, per slot.
/// (M5: the slot image carries them, after the 40 rings; a stock image has none.)
pub const pass_layers = 12;
pub const pass_ring_bytes = ring_bytes;
/// A slot image in Model.snapCopy's order: 40 rings, then raw kv and raw score of layers 2, 8 and 14.
pub const image_bytes = layers * ring_bytes + 3 * 2 * raw_bytes;
/// The same with the loop resident's pass-1 rings after the 40: a loop slot's image.
pub const image_bytes_pass = image_bytes + pass_layers * ring_bytes;
/// A slot image's bytes with `pass` pass-1 rings (0: the stock layout; slab.pass_layers: the loop's).
pub fn imageBytes(pass: usize) usize {
    std.debug.assert(pass == 0 or pass == pass_layers);
    return image_bytes + pass * ring_bytes;
}
/// The loop schedule's core start (the pass-1 rings and the turn key off it).
pub const pass_core0 = 24;
/// The loop schedule's step -> layer map: steps 0..35 run layer = step (pass 0); 36..47 run
/// layer = step - 12 (the core 24..35 again, pass 1); 48..51 run layer = step - 12 (coda 36..39).
pub fn stepLayer(si: usize, loop: bool) usize {
    return if (loop and si >= 36) si - 12 else si;
}
/// The loop schedule's pass: 1 for the core's second pass (steps 36..47), else 0.
pub fn stepPass(si: usize, loop: bool) u8 {
    return if (loop and si >= 36 and si < 48) 1 else 0;
}
/// The layers with a compressed pool (config kv_source_layer_ids) and their ratios.
pub const pool_layers = [_]u8{ 2, 8, 14, 20 };
pub const pool_ratio = [_]u8{ 2, 2, 2, 1 };
/// A pool row: codes, scales, index keys, index scales (Model.copyExtent's order).
pub const plane_row = [_]u16{ head_dim / 2, head_dim / 16, 64, 4 };
/// Positions a staging buffer of pool rows holds at most (890 B a position).
pub const piece_positions = 8192;

/// A plane's rows in a staging buffer: plane `plane` of pool layer `pool` (indexes above), rows first .. first + n - 1.
pub const PoolSpan = struct { pool: u8, plane: u8, first: usize, n: usize, off: usize, len: usize };
pub const pool_spans = pool_layers.len * plane_row.len;

/// The pool rows of positions [from, to) of the extent at `base` (both even), as both ranks copy them; no open pair.
pub fn poolSpans(base: usize, from: usize, to: usize, out: *[pool_spans]PoolSpan) error{BadPiece}!usize {
    if (base % 2 != 0 or from % 2 != 0 or to < from or to - from > piece_positions) return error.BadPiece;
    var at: usize = 0;
    var k: usize = 0;
    for (pool_ratio, 0..) |ratio, i| for (plane_row, 0..) |row, j| {
        const n = to / ratio - from / ratio;
        out[k] = .{ .pool = @intCast(i), .plane = @intCast(j), .first = (base + from) / ratio, .n = n, .off = at, .len = n * row };
        at += n * row;
        k += 1;
    };
    return at;
}

// ---- the host's side ----

pub const Slab = struct {
    mem: []align(page) u8,

    /// Zeroed anonymous pages, populated. Registering them (HIP, then CUDA) is their owner's work, before any kernel.
    pub fn map() !Slab {
        var how: std.posix.MAP = .{ .TYPE = .PRIVATE, .ANONYMOUS = true };
        if (@hasField(std.posix.MAP, "POPULATE")) how.POPULATE = true; // (Linux's, where the drivers are)
        return .{ .mem = try std.posix.mmap(null, bytes, .{ .READ = true, .WRITE = true }, how, -1, 0) };
    }

    /// After both drivers unregistered it.
    pub fn unmap(s: *Slab) void {
        std.posix.munmap(@alignCast(s.mem));
        s.* = undefined;
    }

    /// Flags, faults and descriptor back to "before round 1". Nothing may be running.
    pub fn init(s: Slab, rank: u32, wait_ns: u64) void {
        @memset(s.mem[0..x_off], 0);
        s.at(Head, head_off).* = .{ .magic = magic, .version = version, .bytes = bytes, .wait_ns = wait_ns, .rank = rank };
    }

    pub fn at(s: Slab, comptime T: type, off: usize) *T {
        return @ptrCast(@alignCast(s.mem.ptr + off));
    }

    pub fn span(s: Slab, p: Span) []u8 {
        return s.mem[p.off..][0..p.len];
    }

    pub fn desc(s: Slab) *const Desc {
        return s.at(Desc, desc_off);
    }

    /// The host's flag store: everything written before it is seen by who sees the flag.
    pub fn raise(s: Slab, flag: usize, epoch: u32) void {
        @atomicStore(u32, s.at(u32, flag), epoch, .release);
    }

    pub fn isUp(s: Slab, flag: usize, epoch: u32) bool {
        return reached(@atomicLoad(u32, s.at(u32, flag), .acquire), epoch);
    }

    /// Host thread: the round's descriptor. Only when nothing of the round before runs. d.epoch: the last round's + 1.
    pub fn publish(s: Slab, d: Desc) void {
        if (d.epoch % (1 << 30) == 0) s.setFlags(d.epoch -% 1);
        const to = s.at(Desc, desc_off);
        var x = d;
        x.epoch = to.epoch; // (the new epoch only with the release store)
        to.* = x;
        s.raise(desc_off, d.epoch);
    }

    /// Every flag at `epoch`, by the host, while nothing runs (publish; a test that starts near the wrap).
    pub fn setFlags(s: Slab, epoch: u32) void {
        for (std.enums.values(Flag)) |f| for (0..max_groups) |g| for (0..f.count()) |i| s.raise(flagAt(f, g, i), epoch);
    }

    /// The host's or a link thread's fault, in that writer's line; a writer's first one stays (a compare-and-swap).
    pub fn fail(s: Slab, by: By, f: Fault) void {
        const line = s.at(FaultLine, fault_off + (@as(usize, @backingInt(by)) - 1) * @sizeOf(FaultLine));
        if (@atomicLoad(u32, &line.why, .acquire) != 0) return;
        @atomicStore(u32, &line.epoch, s.desc().epoch, .monotonic);
        _ = @cmpxchgStrong(u32, &line.why, 0, @bitCast(f), .release, .monotonic);
    }

    /// Whether any writer gave up: the poll of every host wait.
    pub fn failed(s: Slab) bool {
        for (std.enums.values(By)) |b| if (s.fault(b) != null) return true;
        return false;
    }

    /// Writer `by`'s fault. Several can be set: a waiter that times out because another failed sets its own too.
    pub fn fault(s: Slab, by: By) ?Fault {
        const line = s.at(FaultLine, fault_off + (@as(usize, @backingInt(by)) - 1) * @sizeOf(FaultLine));
        const w = @atomicLoad(u32, &line.why, .acquire);
        return if (w == 0) null else @bitCast(w);
    }
};
