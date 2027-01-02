//! Prompt chunks with the card in the engine: what Model holds (Model.card_fill) and what model.zig and lanes.zig call.

// fill_api.zig has the ORDER of a chunk. This program runs it, the same on both ranks but for the card, on rank 0.

// WHICH: rank 0 decides (eligible), the frame's kind tells rank 1, which checks the same numbers again.

// 1,024 to 2,048 rows from an even position, at most 128 for the decoder, no picture, no cut-in. Others: fillChunk.

// THREADS: the engine's thread makes every driver and link call. Feed copies the host's rows as they are read.

// WAITS: a take that waits holds the whole iGPU, so what it waits for may not need that GPU or lie behind the take.

// The card's xf needs lend (over before publish), Feed's and the link's rows (CPU), and gives queued earlier.

// What the iGPUs still owe each other from the chunk before is earlier on the same streams: the takes come after it.

// The decoder's gathers and mirror are behind the last take, and mirror ends with the stream idle.

// AT THE END the card and link are idle and HIP's state is whole. Only layers 20 to 39 may still run.

// A FAULT ends every wait of the chunk. The host carries it to the rounds' slab, waits within the limits, and fails.

// An Engram read that does not end is left behind, and then nothing is freed.

const std = @import("std");
const gpu = @import("gpu");
const api = @import("fill_api.zig");
const base_api = @import("api.zig");
const state = @import("fill_state.zig");
const rounds = @import("forward.zig");
const prompt = @import("../prompt.zig");
const engram_prefetch = @import("../engram_prefetch.zig");
const model = @import("../model.zig");
const igpu = @import("fill_igpu.zig");
const slab = api.slab;
const Chunk = api.Chunk;
const Model = model.Model;

pub const Join = struct {
    side: api.Side,
    pinned: gpu.HostBuffer = undefined, // the slab, registered with HIP
    feed: Feed = .{},

    /// In Model.open after card_rounds.Join.open, on both ranks at once: rank 1 waits for rank 0's word.
    pub fn open(m: *Model, o: *const model.Options) !*Join {
        if (gpu.backend != .hip) return error.NoCard;
        const rd = m.card orelse return error.NoCard;
        const eh = if (m.eh) |*x| x else return refused("it needs the Engram tables on both ranks", .{});
        for (m.cfg.engram_layers.slice()) |li| if ((eh.hi - eh.lo) * (eh.tables.layers.get(li) orelse return error.MissingEngramTable).row_w != slab.eg_k) return error.EngramShape;
        if (m.ch.cap < slab.part_rows) return refused("a part has {d} rows, the prompt's buffers {d}", .{ slab.part_rows, m.ch.cap });
        if (m.cfg.layers != 2 * slab.layers) return refused("the model has {d} layers", .{m.cfg.layers});
        const gpa = m.gpa;
        const j = try gpa.create(Join);
        errdefer gpa.destroy(j);
        var mem = try api.Fill.map(o.rank);
        errdefer mem.unmap();
        const wait_ns = rd.side.mem.at(slab_head, slab.head_off).wait_ns;
        mem.init(o.rank, wait_ns);
        j.* = .{ .side = undefined, .pinned = gpu.HostBuffer.register(m.ctx.d, mem.s.mem) catch |err| {
            std.log.warn("dsv41: CARD_PREFILL=1: HIP does not register {d} MiB of host memory ({s}): is the memlock limit unlimited?", .{ mem.s.mem.len >> 20, @errorName(err) });
            return err;
        } };
        errdefer j.pinned.free();
        j.side = .{ .base = &rd.side, .mem = mem, .hip = try j.pinned.device(), .kernels = try igpu.load(m.kit), .link = undefined, .card = null };
        const control = m.fan.links[0] orelse return error.NoControlLink;
        var word = card_open;
        if (o.rank == 0) {
            j.side.card = try (o.open_fill_card orelse return error.NoCard)(gpa, m.io, rd.side.card orelse return error.NoCard, mem);
            errdefer j.side.card.?.close();
            try control.send(&word);
        } else {
            try rounds.peerFrame(control, &word, "rank 0's prompt kernels on the card", rounds.openWaitS(wait_ns));
            if (!std.mem.eql(u8, &word, &card_open)) return error.Mismatch;
        }
        errdefer if (j.side.card) |k| k.close();
        j.side.link = try (o.open_fill_link orelse return error.NoCard)(rd.side.link, mem);
        std.log.info("dsv41: CARD_PREFILL=1: rank {d}: layers 0 to {d} of prompt chunks of {d} rows and more run on the card, {d} MiB of host memory, waits end after {d} s", .{ o.rank, slab.layers - 1, slab.min_rows, mem.s.mem.len >> 20, wait_ns / std.time.ns_per_s });
        return j;
    }

    /// In Model.close before m.card's, the stream idle.
    pub fn close(j: *Join) void {
        const gpa = j.side.base.gpa;
        if (j.side.card) |k| k.close();
        j.pinned.free();
        j.side.mem.unmap();
        gpa.destroy(j);
    }

    /// Rank 0, for each chunk (Lanes.chunkBegin): whether it goes to the card.

    /// plain: the prompt has no image rows and the pass is no cut-in.
    pub fn eligible(_: *const Join, start: usize, n: usize, replay: usize, plain: bool) bool {
        return slab.fits(start, n, replay, plain);
    }

    /// In Model.fillChunk's place, with its arguments and its result: the whole chunk, layers 20 to 39 on HIP included.

    /// pre_read orders the iGPUs' own Engram gathers, of which a card chunk has none.
    pub fn run(j: *Join, m: *Model, seq: []const i32, start: usize, n: usize, replay: usize, pre_read: bool) !bool {
        return j.runLoop(m, seq, start, n, replay, pre_read, false);
    }

    pub fn runLoop(j: *Join, m: *Model, seq: []const i32, start: usize, n: usize, replay: usize, _: bool, loop_on: bool) !bool {
        return j.runWithLoop(Hip, m, seq, start, n, replay, loop_on);
    }

    /// H: the iGPU's steps and the state's moves (Hip; a test's recorder).
    pub fn runWith(j: *Join, comptime H: type, m: *Model, seq: []const i32, start: usize, n: usize, replay: usize) !bool {
        return j.runWithLoop(H, m, seq, start, n, replay, false);
    }

    pub fn runWithLoop(j: *Join, comptime H: type, m: *Model, seq: []const i32, start: usize, n: usize, replay: usize, loop_on: bool) !bool {
        const s = &j.side;
        // what can be refused, the same on both ranks; nothing has changed yet
        const base = m.caches.cap - m.view.cap; // (Caches.view)
        if (seq.len != start + n or m.ch.spans.len != 0 or start + n > m.view.cap) return error.BadChunk;
        for (seq[start..]) |id| if (id < 0 or id >= slab_base.vocab) return error.BadChunk;
        const eh = if (m.eh) |*x| x else return error.NoEngramTables;
        var c = try slab.describe(m.fill_slot, base, start, n, replay);
        if (s.mem.s.failed() or s.base.mem.failed()) return lost(s, error.CollectiveFailed);

        try m.coll.configureProducerPoll(n);
        H.lend(j, m, base, start) catch |err| {
            j.endReads(m);
            return err;
        };
        s.epoch +%= 1;
        c.epoch = s.epoch;
        s.mem.publish(c);
        return j.published(H, m, eh, seq, &c, loop_on) catch |err| return j.giveUp(m, err);
    }

    fn published(j: *Join, comptime H: type, m: *Model, eh: *prompt.EngramHost, seq: []const i32, c: *const Chunk, loop_on: bool) !bool {
        const s = &j.side;
        var sh: prompt.Shared = .{};
        try s.link.begin(c);
        if (s.card) |k| try k.begin(c);
        try j.feed.start(s, m, eh, seq, c);

        // the iGPU's stream: every wait in it ends by the card, the link's threads and the feed
        const ch = &m.ch;
        ch.pending = false;
        for (0..slab.layers) |l| for (0..c.parts) |p| {
            part(ch, c, p);
            try H.take(j, m, c, p, l);
            try H.moe(m, l);
            try H.give(j, m, c, p, l);
        };
        for (0..c.parts) |p| {
            part(ch, c, p);
            try H.take(j, m, c, p, slab.layers);
            try H.keyStore(m, &sh);
        }
        const decoder = c.back_count > 0;
        if (decoder) {
            // the chunk is now its rows from `replay` on, as prompt.replayCut leaves it
            ch.start = @intCast(c.start + c.back_first);
            ch.n = c.back_count;
            try H.back(j, m, c);
            // layer 20's attention needs nothing of the mirror (pool 20 and ring 20 only): it runs beside it
            try H.attention(m, &sh, slab.layers, @intCast(c.replay));
        }

        // the card and link done and checked, then HIP's state: after a failed wait the card's rows may be torn
        try s.link.finish();
        if (s.card) |k| {
            try k.finish();
            try k.check();
        }
        try j.feed.join(j.limit());
        if (s.mem.s.failed()) return error.CollectiveFailed;
        try H.mirror(j, m, @intCast(c.base), @intCast(c.start), @intCast(c.start + c.rows));
        if (s.mem.s.failed()) return error.CollectiveFailed; // (the iGPU's own line: its kernels are done now)
        j.feed.next(m, eh, seq, c);
        if (!decoder) return false;
        if (loop_on and m.loop_resident != null and @hasDecl(H, "loopTail")) {
            try H.loopTail(m, &sh, @intCast(c.replay));
        } else {
            for (slab.layers..2 * slab.layers) |l| {
                if (l > slab.layers) try H.attention(m, &sh, l, @intCast(c.replay));
                try H.ffn(m, l);
            }
        }
        try H.head(m);
        return true;
    }

    fn part(ch: *prompt.Chunk, c: *const Chunk, p: usize) void {
        const r = c.part(p);
        ch.start = @intCast(c.start + r.first);
        ch.n = r.n;
    }

    /// Both ranks, before a pause's rounds: nothing of a chunk runs any more on the card, the link or the stream.

    /// run leaves nothing on the card or the link. Rank 0 synchronizes its stream next, rank 1's rounds queue on it.
    pub fn settle(j: *Join, _: *Model) !void {
        std.debug.assert(j.feed.thread == null);
        if (j.side.mem.s.failed()) return error.CollectiveFailed;
    }

    /// Model.fillBegin (a new prompt, a resumed pass) and whatever else writes a slot's encoder rows on HIP.
    pub fn forget(j: *Join, slot: usize) void {
        state.forget(&j.side, slot);
    }

    /// Of every wait, a chunk's rows of an Engram layer too: up to 200 MB in blocks of 4 KiB, so 20 MB/s at 10 s.
    fn limit(j: *const Join) u64 {
        return j.side.mem.s.at(slab_head, slab.head_off).wait_ns;
    }

    /// A published chunk that cannot go on: the host's fault, in both slabs first, ends every wait.

    /// An Engram read that does not end is left behind after the limit: nothing is freed, nothing waits for it.
    fn giveUp(j: *Join, m: *Model, err: anyerror) error{CollectiveFailed} {
        const s = &j.side;
        s.mem.s.fail(.host, .{ .why = rounds.why(err) });
        _ = slab.carry(s.mem.s, s.base.mem);
        if (s.card) |k| k.finish() catch {};
        s.link.finish() catch {};
        j.endReads(m);
        gpu.synchronizeFor(m.stream, 2 * j.limit()) catch {
            s.base.hung = true; // (what still runs may use the slabs and the chunk's buffers)
        };
        return lost(s, err);
    }

    /// The threads that read Engram rows, for this chunk and later ones, end within two limits or are left behind.
    fn endReads(j: *Join, m: *Model) void {
        const s = &j.side;
        var whose: []const u8 = "its own";
        ended: {
            j.feed.join(j.limit()) catch {};
            if (j.feed.thread != null) break :ended;
            whose = "a later chunk's";
            const until = nowNs(m.io) + j.limit();
            if (m.eprefetch) |r| if (r.thread) |th| {
                r.askStop();
                engram_prefetch.joinWithin(th, until -| nowNs(m.io)) catch break :ended;
                r.thread = null;
            };
            if (m.ahead) |th| engram_prefetch.joinWithin(th, until -| nowNs(m.io)) catch break :ended;
            m.ahead = null;
            return;
        }
        s.base.hung = true;
        std.log.warn("dsv41: rank {d}: prompt chunk {d}: an Engram read, {s}, did not end within {d} s: its thread is left behind", .{ s.base.rank, s.epoch, whose, j.limit() / std.time.ns_per_s });
    }
};

const slab_base = base_api.slab;
const slab_head = slab_base.Head;

fn nowNs(io: std.Io) u64 {
    return @intCast(std.Io.Timestamp.now(io, .awake).nanoseconds);
}

/// Rank 0's frame to rank 1 once the card has its prompt kernels.
const card_open = "card fill".*;

fn refused(comptime fmt: []const u8, args: anytype) error{BadSetting} {
    std.log.warn("dsv41: CARD_PREFILL=1: " ++ fmt, args);
    return error.BadSetting;
}

/// The line of a failed chunk: who gave up, what it waited for, part and layer. The rounds' slab is told too.
fn lost(s: *api.Side, err: anyerror) error{CollectiveFailed} {
    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    for (std.enums.values(slab_base.By)) |b| if (s.mem.s.fault(b)) |f|
        w.print("; the {s} gave up ({s}) at {s}, part {d}, step {d}", .{ @tagName(b), std.enums.tagName(slab_base.Why, f.why) orelse "?", slab.atName(f.at), f.group, f.step }) catch {};
    std.log.warn("dsv41: rank {d}: prompt chunk {d} on the card failed: {s}{s}", .{ s.base.rank, s.epoch, @errorName(err), w.buffered() });
    s.mem.s.fail(.host, .{ .why = rounds.why(err) });
    _ = slab.carry(s.mem.s, s.base.mem);
    s.base.link.abort(); // (as after a round: the link's threads may be asleep by now)
    return error.CollectiveFailed;
}

/// The engine's own steps of a chunk, on m.ch: queued on the stream, none waits.
const Hip = struct {
    fn lend(j: *Join, m: *Model, base: usize, upto: usize) !void {
        return state.lend(&j.side, &m.eng, &m.caches, m.rings, m.fill_slot, base, upto);
    }
    fn mirror(j: *Join, m: *Model, base: usize, from: usize, to: usize) !void {
        return state.mirror(&j.side, &m.eng, &m.caches, m.rings, m.fill_slot, base, from, to);
    }
    fn take(j: *Join, m: *Model, c: *const Chunk, p: usize, l: usize) !void {
        return igpu.take(&j.side.kernels, m.stream, j.side.hip, c, p, l, m.ch.x);
    }
    fn moe(m: *Model, l: usize) !void {
        return prompt.moe(&m.eng, &m.ch, l);
    }
    fn give(j: *Join, m: *Model, c: *const Chunk, p: usize, l: usize) !void {
        return igpu.give(&j.side.kernels, m.stream, j.side.hip, c, j.side.base.rank, p, l, m.ch.moeOut(&m.eng));
    }
    fn keyStore(m: *Model, sh: *prompt.Shared) !void {
        return prompt.cutKeyStore(&m.eng, &m.ch, &m.view, sh, slab.layers);
    }
    /// The decoder's rows into the chunk, and their positions.
    fn back(j: *Join, m: *Model, c: *const Chunk) !void {
        const ch = &m.ch;
        try igpu.back(&j.side.kernels, m.stream, j.side.hip, c, ch.h, ch.pre);
        for (m.host_pos[0..ch.n], ch.start..) |*p, at| p.* = @intCast(at);
        ch.pos = ch.pos0;
        try prompt.upload(&m.eng, ch.pos, m.host_pos.ptr, ch.n * 8);
    }
    /// Layer l up to its attention's partial, as Model.fillWhole runs it.
    fn attention(m: *Model, sh: *prompt.Shared, l: usize, floor: usize) !void {
        const e = &m.eng;
        const ch = &m.ch;
        try prompt.attnMixes(e, ch, l);
        if (m.dr != null) if (std.mem.indexOfScalar(u16, m.cfg.dspark_taps.slice(), @intCast(l))) |k| try prompt.tap(e, ch, k); // (after the mixes, U52)
        return prompt.attention(e, ch, &m.view, sh, l, m.ring_view[l], floor, l == slab.layers);
    }
    fn ffn(m: *Model, l: usize) !void {
        const e = &m.eng;
        const ch = &m.ch;
        try prompt.gather(e, ch, ch.attnOut(e), ch.ga, .at(.prompt_attn, l));
        try prompt.ffnMixes(e, ch, l);
        try prompt.moe(e, ch, l);
        try prompt.gather(e, ch, ch.moeOut(e), ch.gm, .at(.prompt_moe, l));
        prompt.endLayer(ch);
    }
    fn loopTail(m: *Model, sh: *prompt.Shared, floor: usize) !void {
        return m.fillLoopTail(sh, floor);
    }
    fn head(m: *Model) !void {
        const e = &m.eng;
        const ch = &m.ch;
        try prompt.head(e, ch);
        if (m.dr) |*dr| {
            const dw = m.cfg.hidden;
            for (0..m.cfg.dspark_taps.slice().len) |k| try e.ops.copyRows(e.s, prompt.tapRows(e, ch, k), dw * 2, dr.at + k * dw * 2, dr.taps_w * 2, dw * 2, ch.n);
            try dr.absorb(e, ch, &m.dpool.?, m.fill_slot, dr.at, ch.n, ch.start);
        }
    }
};

/// The host's rows of a chunk into the slab: rank 0 the embedding and its Engram columns, rank 1 its own columns.

/// The Engram rows come from the engine's read-ahead, as fillChunk's do.
const Feed = struct {
    thread: ?std.Thread = null, // after a join that gave up: left behind
    c: Chunk = undefined,
    err: ?anyerror = null,
    ring: ?*engram_prefetch.Ring = null, // the rows come from it (null: from eh.ahead_rows)
    ahead: ?std.Thread = null, // the read-ahead the chunk before started

    /// Without a thread the chunk fails, m.ahead as it was: a read on the engine's thread could hold it for ever.
    fn start(f: *Feed, s: *api.Side, m: *Model, eh: *prompt.EngramHost, seq: []const i32, c: *const Chunk) !void {
        f.* = .{ .ahead = m.ahead, .c = c.* };
        f.thread = std.Thread.spawn(.{}, run, .{ f, s, m, eh, seq }) catch |err| {
            std.log.warn("dsv41: rank {d}: prompt chunk {d}: no thread for its Engram reads ({t})", .{ s.base.rank, c.epoch, err });
            return err;
        };
        m.ahead = null;
        m.ahead_planned = false;
        m.pre_engram = null; // (a HIP chunk's projection of these rows, in buffers this chunk uses)
    }

    /// Up to limit_ns, then error.Timeout.
    fn join(f: *Feed, limit_ns: u64) !void {
        if (f.thread) |th| try engram_prefetch.joinWithin(th, limit_ns);
        f.thread = null;
        if (f.err) |err| return err;
    }

    /// Where the rows come from: the ring if it reads this pass, else the job the chunk before started, else read now.

    /// eh's rows count for nothing without such a job: another prompt's of the same range look alike.
    fn source(f: *Feed, m: *Model, eh: *prompt.EngramHost, seq: []const i32) void {
        const at: usize = @intCast(f.c.start);
        const n: usize = f.c.rows;
        const job = f.ahead != null;
        if (m.eprefetch) |r| {
            f.wait();
            if (m.fill_seq.len >= seq.len and m.fill_seq.ptr == seq.ptr) {
                if (r.ensureStarted(eh, m.eng.c, prompt.engramPrefetchRead, m.fill_seq, at, n)) {
                    if (r.hasSubchunk(at, n)) f.ring = r;
                } else |_| {}
            }
            if (f.ring != null) return;
            r.stop(); // (its thread reads through the same buffers)
        }
        if (job and eh.ahead_start == at and eh.ahead_n == n) return;
        f.wait();
        ready(eh, at, n);
    }

    fn wait(f: *Feed) void {
        if (f.ahead) |th| th.join();
        f.ahead = null;
    }

    /// The chunk after this one read ahead, once this one's rows are out of the buffers. The ring goes on by itself.
    fn next(f: *Feed, m: *Model, eh: *prompt.EngramHost, seq: []const i32, c: *const Chunk) void {
        const end = seq.len;
        if (m.fill_seq.len <= end or m.fill_seq.ptr != seq.ptr) return;
        m.ahead_planned = true;
        if (f.ring != null) return;
        const n = @min(c.rows, m.fill_seq.len - end);
        ready(eh, end, n);
        m.ahead = std.Thread.spawn(.{}, prompt.engramReadAheadAll, .{ eh, m.eng.c, m.fill_seq[0 .. end + n], end, n }) catch null;
    }

    fn ready(eh: *prompt.EngramHost, start_: usize, n: usize) void {
        eh.ahead_start = start_;
        eh.ahead_n = n;
        eh.ahead_ready = .{ false, false };
        eh.ahead_err = null;
    }

    fn run(f: *Feed, s: *api.Side, m: *Model, eh: *prompt.EngramHost, seq: []const i32) void {
        var layer: usize = 0;
        f.rows(s, m, eh, seq, &f.c, &layer) catch |err| {
            f.err = err;
            const own: slab.Region = if (s.base.rank == 0) .eg0 else .eg1;
            s.mem.s.fail(.host, .{ .why = .data, .at = own.at(), .step = @intCast(slab.engram_at[layer]) });
        };
    }

    fn rows(f: *Feed, s: *api.Side, m: *Model, eh: *prompt.EngramHost, seq: []const i32, c: *const Chunk, layer: *usize) !void {
        const at: usize = @intCast(c.start);
        const n: usize = c.rows;
        defer f.wait();
        if (s.base.rank == 0) for (0..c.parts) |p| {
            const r = c.part(p);
            const to = s.mem.bytesAt(c, .emb, p, 0);
            for (seq[at + r.first ..][0..r.n], 0..) |id, i| @memcpy(to[i * slab.x_row ..][0..slab.x_row], std.mem.sliceAsBytes(s.base.embed[@as(usize, @intCast(id)) * slab.hidden ..][0..slab.hidden]));
            s.mem.s.raise(slab.flagAt(.emb, p, 0), c.epoch);
        };
        const own: slab.Region = if (s.base.rank == 0) .eg0 else .eg1;
        f.source(m, eh, seq);
        for (0..slab.engram_layers) |j| {
            layer.* = j;
            const from: []const u16 = if (f.ring) |r| try r.waitLayer(at, n, j) else blk: {
                f.wait();
                if (eh.ahead_err) |err| return err;
                if (!eh.ahead_ready[j]) prompt.engramReadAhead(eh, m.eng.c, seq, at, n, j);
                if (eh.ahead_err) |err| return err;
                break :blk eh.ahead_rows[j];
            };
            if (from.len < n * slab.eg_k) return error.EngramShape;
            for (0..c.parts) |p| {
                if (s.mem.s.failed()) return; // (another writer gave up: its line says why)
                const r = c.part(p);
                @memcpy(s.mem.bytesAt(c, own, p, j), std.mem.sliceAsBytes(from[r.first * slab.eg_k ..][0 .. r.n * slab.eg_k]));
                s.mem.s.raise(slab.flagAt(own, p, j), c.epoch);
            }
            if (f.ring) |r| r.consumeLayer(at + n, j);
        }
    }
};
