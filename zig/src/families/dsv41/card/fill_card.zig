//! The card's side of prompt chunks (fill_api.Card), over the rounds' card: its context, weights, state and thread.

// fill_queue.zig has a chunk's launches and their order, fill_work.zig the kernels and the scratch.

const std = @import("std");
const cuda = @import("cuda");
const api = @import("api.zig");
const fill_api = @import("fill_api.zig");
const cardz = @import("card.zig");
const coll = @import("../coll.zig");
pub const fg = @import("fill_glue.zig");
const glue = @import("glue.zig");
const sched = @import("sched.zig");
const Registered = @import("host_map.zig").Registered;
const extra = @import("fill_driver.zig");
const work = @import("fill_work.zig");
pub const Queue = @import("fill_queue.zig").Queue;
pub const Kernel = work.Kernel;
pub const Kernels = work.Kernels;
pub const Images = work.Images;
pub const Rows = work.Rows;
pub const Buffers = work.Buffers;
pub const Region = work.Region;
pub const scoreRows = work.scoreRows;
pub const ahead = work.ahead;
pub const fs = @import("fill_slab.zig");
const slab = @import("slab.zig");
const Chunk = fs.Chunk;
const Fill = fs.Fill;
const Io = std.Io;

/// What a test changes.
pub const Setup = struct { images: *const Images, selftest: bool = true, start_ns: u64 = cardz.start_ns };

/// Card memory for the modules' code and the driver's own, beyond the buffers.
const code_bytes = 64 << 20;
const mib = 1 << 20;

pub const Impl = struct {
    gpa: std.mem.Allocator,
    io: Io,
    c: *cardz.Impl,
    mem: Fill,
    reg: Registered,
    modules: std.EnumArray(Kernel.Mod, cuda.Module),
    buffers: cuda.DeviceBuffer,
    status: cuda.DeviceBuffer,
    pinned: cuda.HostBuffer,
    q: Queue,
    last: Chunk = undefined, // the last chunk queued
    ran: bool = false,

    fn of(ptr: *anyopaque) *Impl {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn card(f: *Impl) fill_api.Card {
        return .{ .ptr = f, .vtable = &.{ .begin = begin, .finish = finish, .check = check, .image = image, .pool = poolRows, .close = close } };
    }

    fn giveUp(f: *Impl, why: slab.Why) void {
        const w = f.q.where;
        f.mem.s.fail(.host, .{ .why = why, .group = @intCast(w.part), .step = @intCast(w.layer) });
    }

    fn begin(ptr: *anyopaque, x: *const Chunk) anyerror!void {
        const f = of(ptr);
        f.c.idle(f.mem.s, "the launches before a prompt chunk");
        if (f.c.broken or f.mem.s.failed() or f.c.mem.failed()) return error.CollectiveFailed; // (no launch after a fault)
        if (!f.q.accepts(x, f.c.context, f.c.pool, f.c.streams)) {
            std.log.err("dsv41: card chunk {d}: {d} rows in {d} parts from position {d}, slot {d}: not a chunk the card takes", .{ x.epoch, x.rows, x.parts, x.start, x.slot });
            f.q.where = .{};
            f.giveUp(.data);
            return error.BadChunk;
        }
        f.ran = true;
        f.last = x.*;
        f.c.start(.{ .ptr = f, .run = launchAll });
    }

    /// The card's launch thread.
    fn launchAll(ptr: *anyopaque) anyerror!void {
        const f = of(ptr);
        f.q.where = .{ .step = "the context" };
        f.c.enter() catch |err| {
            f.giveUp(.driver);
            return err;
        };
        defer f.c.leave();
        f.q.queue(&f.last) catch |err| {
            const w = f.q.where;
            std.log.err("dsv41: card chunk {d}: {s} of layer {d}, part {d}: {s} ({t})", .{ f.last.epoch, w.step, w.layer, w.part, if (err == error.CardRefused) "its arguments are outside the kernel's limits, not launched" else "the driver refused it", err });
            f.giveUp(.driver);
            return err;
        };
    }

    fn finish(ptr: *anyopaque) anyerror!void {
        const f = of(ptr);
        f.c.watch.arm(f.mem.s, "a prompt chunk", "its launches");
        defer f.c.watch.disarm();
        f.c.queued();
        f.c.watch.next("the context");
        // an error here is check's to report: the caller still has the link to finish
        f.c.enter() catch return f.dead();
        defer f.c.leave();
        for (&f.q.streams.values, std.enums.values(Queue.Stream)) |s, k| {
            f.c.watch.next(@tagName(k));
            s.synchronize() catch f.dead();
        }
    }

    fn dead(f: *Impl) void {
        if (!f.c.broken) f.q.where = .{};
        f.c.broken = true;
        f.giveUp(.driver);
    }

    fn check(ptr: *anyopaque) coll.Error!void {
        const f = of(ptr);
        if (f.ran and !f.c.broken and !f.mem.s.failed() and f.q.err.* != 0) {
            std.log.err("dsv41: card chunk {d}: the index kernel refused a part's query (err {d})", .{ f.last.epoch, f.q.err.* });
            f.q.where = .{};
            f.giveUp(.data);
        }
        if (f.mem.s.failed()) {
            for (std.enums.values(slab.By)) |b| if (f.mem.s.fault(b)) |x|
                std.log.warn("dsv41: card chunk {d}: the {t} gave up: {s}, waiting for {s}, part {d}, step {d}", .{ f.mem.chunk().epoch, b, std.enums.tagName(slab.Why, x.why) orelse "?", fs.atName(x.at), x.group, x.step });
            f.c.broken = true; // (a fault is final, and the kernels' word for it is set)
        }
        if (f.c.broken) return error.CollectiveFailed;
    }

    fn image(ptr: *anyopaque, dir: api.Card.Dir, slot: usize, buf: usize) anyerror!void {
        const f = of(ptr);
        if (slot >= f.c.streams or buf >= slab.state_bufs) return error.BadSlot;
        const st = &f.c.s.st;
        var a: glue.SpansArgs = .{};
        var at = f.c.reg.ptr + slab.state_off + buf * slab.state_step;
        for (st.ring[0..fs.layers]) |r| {
            a.put(dir == .to_card, r + slot * slab.ring_bytes, at, slab.ring_bytes);
            at += slab.ring_bytes;
        }
        for (st.raws) |r| {
            a.put(dir == .to_card, r + slot * slab.raw_bytes, at, slab.raw_bytes);
            at += slab.raw_bytes;
        }
        try f.c.copy(a);
    }

    fn poolRows(ptr: *anyopaque, dir: api.Card.Dir, base: usize, from: usize, to: usize, buf: usize) anyerror!void {
        const f = of(ptr);
        if (base + to > f.c.pool or buf >= slab.state_bufs) return error.BadPiece;
        var a = try glue.spansPool(f.c.reg.ptr, buf, dir == .to_card, base, from, to, &f.c.s.st.planes);
        a.n = fs.encoder_spans; // (pool 20's rows are the last ones)
        try f.c.copy(a);
    }

    fn close(ptr: *anyopaque) void {
        const f = of(ptr);
        const w = &f.c.watch; // (f goes before the call ends)
        w.arm(f.mem.s, "the prompt chunks' close", "the last launches");
        defer w.disarm();
        f.c.queued();
        w.next("the context");
        f.c.enter() catch {};
        for (&f.q.streams.values, std.enums.values(Queue.Stream)) |s, k| {
            w.next(@tagName(k));
            if (f.c.d.api.cuStreamSynchronize(s.handle) != 0) f.c.stray = true;
        }
        w.next("the streams' end");
        f.free();
        f.c.leave();
        f.gpa.destroy(f);
    }

    fn free(f: *Impl) void {
        for (&f.q.marks.values) |*e| e.deinit();
        for (own_streams) |s| f.q.streams.getPtr(s).deinit();
        f.c.watch.next("the card's memory");
        if (!f.c.stray) f.pinned.free();
        f.status.free();
        f.buffers.free();
        f.c.watch.next("the slab");
        if (!f.c.stray) f.reg.deinit();
        f.c.watch.next("the kernels' code");
        for (&f.modules.values) |*m| m.unload();
    }
};
/// The streams beside the decode rounds' two.
const own_streams = [_]Queue.Stream{ .polls, .down };

fn need(comptime fmt: []const u8, args: anytype, err: anyerror) anyerror {
    std.log.err("dsv41: CARD_PREFILL=1 needs " ++ fmt, args);
    return err;
}

/// fill_api.OpenCard, with the kernels built into this binary.
pub fn open(gpa: std.mem.Allocator, io: Io, card: api.Card, mem: Fill) anyerror!fill_api.Card {
    const kernels = @import("card_kernels");
    var images: Images = undefined;
    inline for (comptime std.enums.values(Kernel.Mod)) |m| images.set(m, &@field(kernels, @tagName(m)));
    return (try openImpl(gpa, io, @ptrCast(@alignCast(card.ptr)), mem, &.{ .images = &images })).card();
}
comptime {
    if (@as(?fill_api.OpenCard, open) == null) unreachable; // its type is the interface's
}

pub fn openImpl(gpa: std.mem.Allocator, io: Io, c: *cardz.Impl, mem: Fill, setup: *const Setup) !*Impl {
    const head = mem.s.at(slab.Head, fs.head_off).*;
    if (head.magic != fs.magic or head.wait_ns == 0 or head.rank != 0) return need("rank 0's initialised slab with a wait limit", .{}, error.CardConflict);
    c.watch.armFor(setup.start_ns + c.watch.limit_ns, mem.s, "the prompt chunks' start", "");
    defer c.watch.disarm();
    c.queued();
    if (c.broken) return error.CollectiveFailed;
    const f = try gpa.create(Impl);
    errdefer gpa.destroy(f);
    const d = &c.d;
    try c.enter();
    defer c.leave();
    f.* = .{ .gpa = gpa, .io = io, .c = c, .mem = mem, .reg = undefined, .modules = undefined, .buffers = undefined, .status = undefined, .pinned = undefined, .q = undefined };
    const q = &f.q;
    q.* = .{ .k = undefined, .base = &c.s, .b = undefined, .streams = undefined, .marks = undefined, .mem = mem, .slab_at = undefined, .wait_ns = head.wait_ns, .state = undefined, .write = undefined, .out = undefined, .err = undefined, .engram = c.s.engram };

    q.write = extra.Write.find(d) catch |err| return need("a driver with cuStreamWriteValue32", .{}, err);

    // memory: what the decode rounds' scores have no use for between rounds, the rest allocated
    const score = sched.Group.sizes(c.s.keys, c.s.engram).score;
    var spare: [slab.max_groups]Region = undefined;
    for (&spare, &c.s.grp) |*r, *g| r.* = .{ .at = g.score, .len = score };
    const len = q.b.place(q.engram, 0, &spare);
    const room = try c.ctx.memInfo();
    if (room.free < len + code_bytes) return need("{d} MiB free on the card beside the decode rounds' memory, it has {d} (of {d})", .{ (len + code_bytes) / mib, room.free / mib, room.total / mib }, error.CardTooSmall);

    var loaded: usize = 0;
    errdefer for (f.modules.values[0..loaded]) |*m| m.unload();
    for (&f.modules.values, setup.images.values, 0..) |*m, bytes, i| {
        m.* = cuda.Module.load(d, bytes) catch |err| return need("the {t} kernels' code for this card", .{@as(Kernel.Mod, @fromBackingInt(@intCast(i)))}, err);
        loaded += 1;
    }
    for (std.enums.values(Kernel)) |k| {
        var name: [64]u8 = undefined;
        q.k.set(k, f.modules.get(k.module()).function(try std.fmt.bufPrintSentinel(&name, "tf_ds_card_{t}", .{k}, 0)) catch |err| return need("a kernel {t}", .{k}, err));
    }
    f.reg = Registered.init(d, mem.s.mem) catch |err| return need("the fill slab's {d} MiB registered with CUDA", .{mem.s.mem.len / mib}, err);
    errdefer if (!c.stray) f.reg.deinit();
    f.buffers = try .alloc(d, len);
    errdefer f.buffers.free();
    _ = q.b.place(q.engram, f.buffers.ptr, &spare);
    f.status = try .alloc(d, @sizeOf(fg.State));
    errdefer f.status.free();
    f.pinned = try .alloc(d, @sizeOf(Rows) + 16);
    errdefer if (!c.stray) f.pinned.free();
    @memset(f.pinned.bytes, 0);
    q.out = @ptrCast(@alignCast(f.pinned.bytes.ptr));
    q.err = @ptrCast(@alignCast(f.pinned.bytes.ptr + @sizeOf(Rows)));
    q.slab_at = f.reg.ptr;
    q.state = f.status.ptr;
    try f.status.fill8(0, null);
    try c.ctx.synchronize();

    q.streams.set(.compute, c.s.streams[0]);
    q.streams.set(.up, c.s.streams[1]);
    var streams: usize = 0;
    errdefer for (own_streams[0..streams]) |s| q.streams.getPtr(s).deinit();
    for (own_streams) |s| {
        q.streams.set(s, if (s == .polls) try extra.firstStream(d) else try .init(d, true));
        streams += 1;
    }
    var events: usize = 0;
    errdefer for (q.marks.values[0..events]) |*e| e.deinit();
    for (&q.marks.values) |*e| {
        e.* = try .init(d, false);
        events += 1;
    }
    std.log.info("dsv41: card: prompt chunks: {d} MiB of scratch; {d} MiB free before, {d} after", .{ len / mib, room.free / mib, (try c.ctx.memInfo()).free / mib });
    if (setup.selftest) {
        // on a failure nothing may run any more when the buffers go: every kernel's wait is bounded
        errdefer {
            c.queued();
            c.enter() catch {};
            c.ctx.synchronize() catch {
                c.stray = true;
            };
        }
        selfTest(f) catch |err| return need("the start's chunk to come back the same from two cuts", .{}, err);
        try c.enter();
        try c.zeroStore();
        try f.status.fill8(0, null);
        try c.ctx.synchronize();
        mem.init(0, head.wait_ns);
        f.ran = false;
    }
    return f;
}

/// Two chunks of the same made-up rows from an empty state, in three parts and in two, partials made from x.

/// Short enough for lists of every key, long enough for scores.

/// x of the last layers, the rows handed back and the state must have the same bits.
fn selfTest(f: *Impl) !void {
    const n = fs.three_parts;
    if (n > f.c.context or n > f.c.pool) return;
    const m = f.mem;
    const t0 = Io.Timestamp.now(f.io, .awake);
    var a = try fs.describe(0, 0, 0, n, n - fs.back_rows);
    if (!f.q.engram) a.engram = 0;
    a.epoch = m.chunk().epoch;
    var rng: std.Random.DefaultPrng = .init(43);
    const r = rng.random();
    for (std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(m.s.span(.{ .off = fs.emb_off, .len = n * fs.x_row }))))) |*x| x.* = small(r, 0.1);
    if (a.engram != 0) for ([_]usize{ fs.eg0_off, fs.eg1_off }) |off| for (0..fs.engram_layers) |j| {
        for (std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(m.s.span(.{ .off = off + j * fs.eg_step, .len = n * fs.eg_row }))))) |*x| x.* = small(r, 2);
    };
    var seen: [2][32]u8 = undefined;
    for (&seen, [_][4]u32{ a.cut, .{ 0, n / 2, n, n } }, [_]u32{ 3, 2 }) |*to, cut, parts| {
        try f.c.enter();
        try f.c.zeroStore();
        a.epoch += 1;
        a.cut = cut;
        a.parts = parts;
        m.publish(a);
        const card = f.card();
        try card.begin(&a);
        for (0..parts) |p| {
            m.s.raise(fs.flagAt(.emb, p, 0), a.epoch);
            if (a.engram != 0) for ([_]fs.Region{ .eg0, .eg1 }) |g| for (0..fs.engram_layers) |j| m.s.raise(fs.flagAt(g, p, j), a.epoch);
        }
        var hash: std.crypto.hash.sha2.Sha256 = .init(.{});
        for (0..fs.layers + 1) |l| for (0..parts) |p| {
            const wait = Io.Timestamp.now(f.io, .awake);
            while (!m.s.isUp(fs.flagAt(.xf, p, l), a.epoch)) {
                if (m.s.failed() or wait.durationTo(Io.Timestamp.now(f.io, .awake)).nanoseconds > f.q.wait_ns) {
                    m.s.fail(.host, .{ .why = .timeout, .at = fs.Region.xf.at(), .group = @intCast(p), .step = @intCast(l) });
                    card.finish() catch {};
                    try card.check();
                    return error.FlagLate;
                }
                std.atomic.spinLoopHint();
            }
            const x = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(m.bytesAt(&a, .xf, p, l))));
            for (x) |v| if (v & 0x7f80 == 0x7f80) {
                m.s.fail(.host, .{ .why = .data, .group = @intCast(p), .step = @intCast(l) });
                card.finish() catch {};
                return error.CardChunkNotFinite;
            };
            if (l + 1 >= fs.layers) hash.update(std.mem.sliceAsBytes(x));
            if (l == fs.layers) continue;
            const own = [2][]f32{ floats(m.bytesAt(&a, .own0, p, l)), floats(m.bytesAt(&a, .own1, p, l)) };
            for (x, own[0], own[1]) |v, *y, *z| {
                const w: f32 = @bitCast(@as(u32, v) << 16);
                y.* = 0.3 * w;
                z.* = 0.2 * w;
            }
            m.s.raise(fs.flagAt(.own0, p, l), a.epoch);
            m.s.raise(fs.flagAt(.own1, p, l), a.epoch);
        };
        try card.finish();
        try card.check();
        if (!m.s.isUp(fs.flagAt(.back, 0, 0), a.epoch)) return error.FlagLate;
        const h = m.s.span(fs.spanOf(&a, .back, 0, 0));
        for (std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(h)))) |v| if (v & 0x7f80 == 0x7f80) return error.CardChunkNotFinite;
        hash.update(h);
        hash.update(m.s.span(fs.backPre(&a)));
        try card.image(.from_card, 0, 0);
        hash.update(f.c.mem.span(.{ .off = slab.state_off, .len = fs.encoder_image_bytes }));
        try card.pool(.from_card, 0, 0, n, 0);
        var list: [slab.pool_spans]slab.PoolSpan = undefined;
        hash.update(f.c.mem.span(.{ .off = slab.state_off, .len = try fs.encoderPoolSpans(0, 0, n, &list) }));
        hash.final(to);
    }
    if (!std.mem.eql(u8, &seen[0], &seen[1])) return error.CardChunkDiffers;
    std.log.info("dsv41: card: the start's chunk of {d} rows, in three parts and in two: the same bits, {d} ms", .{ n, @divTrunc(t0.durationTo(Io.Timestamp.now(f.io, .awake)).nanoseconds, 1_000_000) });
}

fn floats(b: []u8) []f32 {
    return @alignCast(std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(b))));
}

fn small(r: std.Random, scale: f32) u16 {
    return @intCast(@as(u32, @bitCast(scale * (r.float(f32) - 0.5))) >> 16);
}
