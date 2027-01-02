//! The card of api.zig over CUDA: context, memory, start checks, calls between rounds. sched.zig has the launches.
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const api = @import("api.zig");
pub const cache = @import("cache.zig");
const slab = @import("slab.zig");
const coll = @import("../coll.zig");
pub const glue = @import("glue.zig");
pub const sched = @import("sched.zig");
const loop_adapter_host = @import("../loop_adapter_host.zig");
const loop_resident = @import("../loop_resident.zig");
const checks = @import("card_check.zig");
const Registered = @import("host_map.zig").Registered;
const Sched = sched.Sched;
const Watch = @import("watch.zig").Watch;
const Io = std.Io;

/// The kernels' code, a cubin or fatbin each (8-byte aligned).
pub const Images = std.EnumArray(sched.Kernel.Mod, []const u8);

/// What a test changes.
pub const Setup = struct {
    images: *const Images, // open: the build's own
    /// false: the state and the epochs untouched by the start's rounds.
    selftest: bool = true,
    start_ns: u64 = start_ns,
};

/// Card memory for the modules' code, the kernels' stacks and the driver's own pools, beyond the buffers.
const code_bytes = 256 << 20;

const stream_names = [slab.max_groups][]const u8{ "the first group's stream", "the second group's stream" };
/// The limit on a whole start, beside a call's: the weights come from a disk, and a driver may compile the kernels.
pub const start_ns = api.card_start_s * std.time.ns_per_s;

/// Launches the card's thread makes in a round's place. The job takes the context itself and writes its own fault.
pub const Job = struct { ptr: *anyopaque, run: *const fn (ptr: *anyopaque) anyerror!void };

pub const Impl = struct {
    gpa: std.mem.Allocator,
    d: cuda.Driver,
    ctx: cuda.Context,
    mem: api.Slab,
    reg: Registered,
    modules: std.EnumArray(sched.Kernel.Mod, cuda.Module),
    adapt_buf: ?cuda.DeviceBuffer = null,
    pass: bool = false, // the slot image carries the loop resident's pass-1 rings (CardOptions.pass_rings)
    weights: cuda.DeviceBuffer,
    rope: cuda.DeviceBuffer,
    store: cuda.DeviceBuffer, // rings, raw stores, pools
    scratch: cuda.DeviceBuffer,
    status: cuda.DeviceBuffer,
    pinned: cuda.HostBuffer,
    s: Sched,
    streams: usize,
    pool: usize,
    context: usize,
    last: api.Desc = undefined, // the last round queued
    ran: bool = false,
    /// A driver call failed in a round: nothing more is asked of the card.
    broken: bool = false,
    /// A stream's end is not known: host memory that its work may write stays registered until the context ends.
    stray: bool = false,
    /// The thread that queues the rounds. While `busy` is up it owns `s`, `broken` and the streams; `turn` wakes it.
    thread: ?std.Thread = null,
    turn: std.atomic.Value(u32) = .init(0),
    busy: std.atomic.Value(u32) = .init(0),
    /// What the thread runs instead of a round's launches; set by start.
    job: ?Job = null,
    ending: bool = false,
    watch: Watch = .{},

    pub fn loop(c: *Impl) void {
        var seen: u32 = 0;
        while (true) {
            while (c.turn.load(.acquire) == seen) futexWait(&c.turn, seen);
            seen +%= 1;
            if (c.ending) return;
            c.launch() catch {
                c.broken = true;
                if (c.job == null) c.give_up(.driver); // (a job's failure is told by the job)
            };
            c.busy.store(0, .release);
            futexWake(&c.busy);
        }
    }

    fn launch(c: *Impl) !void {
        if (c.job) |j| return j.run(j.ptr);
        try c.enter();
        defer c.leave();
        c.s.queue(&c.last) catch |err| {
            const w = c.s.where;
            std.log.err("dsv41: card round {d}: {s} of layer {d}, group {d}: {s} ({t})", .{ c.last.epoch, @tagName(w.kernel), w.layer, w.group, if (err == error.CardRefused) "its arguments are outside the kernel's limits, not launched" else "the driver refused it", err });
            return err;
        };
    }

    /// Wakes the thread for a round (null) or a job. Only after idle.
    pub fn start(c: *Impl, job: ?Job) void {
        c.job = job;
        c.busy.store(1, .monotonic);
        _ = c.turn.fetchAdd(1, .release);
        futexWake(&c.turn);
    }

    /// Until the round or job is queued. The launches wait for nothing.
    pub fn queued(c: *Impl) void {
        var turns: usize = 0;
        while (c.busy.load(.acquire) != 0) : (turns += 1) {
            if (turns > 2000) futexWait(&c.busy, 1) else std.atomic.spinLoopHint();
        }
    }

    /// queued() before new work: the call before it has waited for the launches already, unless it failed.
    pub fn idle(c: *Impl, mem: api.Slab, what: []const u8) void {
        c.watch.arm(mem, what, "");
        defer c.watch.disarm();
        c.queued();
    }

    pub fn enter(c: *Impl) !void {
        try c.ctx.makeCurrent();
    }

    pub fn leave(c: *Impl) void {
        _ = c.d.api.cuCtxSetCurrent(null);
    }

    fn of(ptr: *anyopaque) *Impl {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn card(c: *Impl) api.Card {
        return .{ .ptr = c, .vtable = &.{ .queueRound = queueRound, .finish = finish, .check = check, .logits = logits, .image = image, .pool = poolRows, .close = close } };
    }

    /// The round cannot end: a fault on the host's line (the card's is its kernels'), so every other waiter returns.
    fn give_up(c: *Impl, why: slab.Why) void {
        const w = c.s.where;
        c.mem.fail(.host, .{ .why = why, .group = @intCast(w.group), .step = @intCast(w.layer) });
    }

    fn queueRound(ptr: *anyopaque, d: *const api.Desc) anyerror!void {
        const c = of(ptr);
        c.idle(c.mem, "the launches before a decode round");
        if (c.broken or c.mem.failed()) return error.CollectiveFailed; // (no launch after a fault, whoever's)
        if (!c.s.accepts(d, c.context, c.pool, c.streams)) {
            std.log.err("dsv41: card round {d}: {d} rows in {d} groups, bucket {d}, head {d}: not a round the card takes", .{ d.epoch, d.rows, d.groups, d.bucket, d.head });
            c.s.where = .{};
            c.give_up(.data);
            return error.BadRound;
        }
        c.ran = true;
        c.last = d.*;
        c.start(null);
    }

    fn finish(ptr: *anyopaque) anyerror!void {
        const c = of(ptr);
        c.watch.arm(c.mem, "a decode round", "its launches");
        defer c.watch.disarm();
        c.queued();
        c.watch.next("the context");
        // an error here is check's to report: the caller still has the link to finish
        c.enter() catch return c.dead();
        defer c.leave();
        for (c.s.streams, stream_names) |x, name| {
            c.watch.next(name);
            x.synchronize() catch c.dead();
        }
    }

    fn dead(c: *Impl) void {
        if (!c.broken) c.s.where = .{};
        c.broken = true;
        c.give_up(.driver);
    }

    fn check(ptr: *anyopaque) coll.Error!void {
        const c = of(ptr);
        if (c.ran and !c.broken) for (0..c.last.groups) |k| {
            const err = c.s.back[k].err;
            const odd = c.s.back[k].odd;
            if (err != 0) std.log.err("dsv41: card round {d}: the index kernel refused group {d}'s arguments (err {d})", .{ c.last.epoch, k, err });
            if (odd != 0) {
                const first = (1 << 31) - odd;
                std.log.err("dsv41: card round {d}: row {d} (position {d}): logit {d} is a NaN or infinite, the first of its group: no token is taken from this round", .{ c.last.epoch, c.last.start[k] + (first >> 17), c.last.pos[c.last.start[k] + (first >> 17)], first & 0x1ffff });
            }
            if (err == 0 and odd == 0) continue;
            c.s.where = .{ .group = k, .layer = if (odd != 0) slab.layers - 1 else 0 };
            c.give_up(.data);
            c.broken = true;
        };
        try api.checkSlab(c.mem);
        if (c.broken) return error.CollectiveFailed;
    }

    fn logits(ptr: *anyopaque, rows: usize) anyerror!void {
        const c = of(ptr);
        if (!c.ran or c.broken or rows != c.last.rows) return error.BadRound;
        c.watch.arm(c.mem, "a round's logits", "");
        defer c.watch.disarm();
        try c.enter();
        defer c.leave();
        for (0..c.last.groups) |k| {
            const r = c.last.group(k);
            const to = c.mem.span(.{ .off = slab.logits_off + r.start * slab.logits_row, .len = r.n * slab.logits_row });
            try c.d.check(c.d.api.cuMemcpyDtoH_v2(to.ptr, c.s.grp[k].logits, to.len), "cuMemcpyDtoH");
        }
    }

    fn image(ptr: *anyopaque, dir: api.Card.Dir, slot: usize, buf: usize) anyerror!void {
        const c = of(ptr);
        if (slot >= c.streams or buf >= slab.state_bufs) return error.BadSlot;
        const pass: []const u64 = if (c.pass) c.s.st.pass_ring[0..] else &.{};
        try c.copy(glue.spansImage(c.reg.ptr, buf, dir == .to_card, slot, &c.s.st.ring, pass, &c.s.st.raws));
    }

    fn poolRows(ptr: *anyopaque, dir: api.Card.Dir, base: usize, from: usize, to: usize, buf: usize) anyerror!void {
        const c = of(ptr);
        if (base + to > c.pool or buf >= slab.state_bufs) return error.BadPiece;
        try c.copy(try glue.spansPool(c.reg.ptr, buf, dir == .to_card, base, from, to, &c.s.st.planes));
    }

    pub fn copy(c: *Impl, a: glue.SpansArgs) !void {
        if (c.broken) return error.CollectiveFailed;
        c.watch.arm(c.mem, "a state's copy", "");
        defer c.watch.disarm();
        try c.enter();
        defer c.leave();
        errdefer c.broken = true;
        try c.s.spans(a);
        try c.s.streams[0].synchronize();
    }

    fn close(ptr: *anyopaque) void {
        const c = of(ptr);
        c.watch.arm(c.mem, "the card's close", "the last launches");
        c.stop();
        c.watch.next("the context");
        c.enter() catch {};
        for (c.s.streams, stream_names) |x, name| {
            c.watch.next(name);
            if (c.d.api.cuStreamSynchronize(x.handle) != 0) c.stray = true;
        }
        c.watch.next("the streams' end");
        c.s.deinitGraphs();
        for (&c.s.stored) |*e| e.deinit();
        for (&c.s.streams) |*x| x.deinit();
        c.watch.next("the card's memory");
        if (c.adapt_buf) |*b| b.free();
        for ([_]*cuda.DeviceBuffer{ &c.status, &c.scratch, &c.store, &c.rope, &c.weights }) |b| b.free();
        c.watch.next("the slab");
        c.dropHost();
        c.watch.next("the kernels' code");
        for (&c.modules.values) |*m| m.unload();
        c.watch.next("the context's end");
        c.ctx.deinit();
        c.leave();
        c.d.close();
        c.watch.stop();
        c.gpa.destroy(c);
    }

    pub fn dropHost(c: *Impl) void {
        if (c.stray) return;
        c.pinned.free();
        c.reg.deinit();
    }

    fn stop(c: *Impl) void {
        c.queued();
        c.ending = true;
        _ = c.turn.fetchAdd(1, .release);
        futexWake(&c.turn);
        if (c.thread) |t| t.join();
        c.thread = null;
    }

    /// Waits for the memset: cuMemsetD8 returns early, and a non-blocking stream could write before it erases.
    pub fn zeroStore(c: *Impl) !void {
        try c.store.fill8(0, null);
        try c.ctx.synchronize();
    }

    /// Rings, raw stores, pools and the kernels' status as a new card has them.
    pub fn clear(c: *Impl) !void {
        try c.zeroStore();
        try c.status.fill8(0, null);
        try c.ctx.synchronize();
        @memset(c.pinned.bytes, 0);
        c.ran = false;
    }
};

fn cardGraphsEnv() bool {
    if (std.c.getenv("TF_DS_CARD_GRAPHS")) |v| return std.mem.span(v).len > 0 and std.mem.span(v)[0] != '0';
    if (std.c.getenv("TF_DS_GRAPHS")) |v| return std.mem.span(v).len > 0 and std.mem.span(v)[0] != '0';
    return false;
}

fn need(comptime fmt: []const u8, args: anytype, err: anyerror) anyerror {
    std.log.err("dsv41: the card needs " ++ fmt, args);
    return err;
}

fn futexWait(v: *const std.atomic.Value(u32), old: u32) void {
    _ = std.os.linux.futex_4arg(v, .{ .cmd = .WAIT, .private = true }, old, null);
}

fn futexWake(v: *const std.atomic.Value(u32)) void {
    _ = std.os.linux.futex_3arg(v, .{ .cmd = .WAKE, .private = true }, std.math.maxInt(i32));
}

const mib = 1 << 20;

/// api.OpenCard, with the kernels built into this binary.
pub fn open(gpa: std.mem.Allocator, io: Io, mem: api.Slab, o: *const api.CardOptions) anyerror!api.Card {
    const kernels = @import("card_kernels");
    var images: Images = undefined;
    inline for (comptime std.enums.values(sched.Kernel.Mod)) |m| images.set(m, &@field(kernels, @tagName(m)));
    return (try openImpl(gpa, io, mem, o, &.{ .images = &images })).card();
}
comptime {
    if (@as(?api.OpenCard, open) == null) unreachable; // its type is the interface's
}

/// A [k, r] f32 -> the transposed [r, k] f32 uploaded to the card (the adapter's A operands).
fn putAF32T(buf: *cuda.DeviceBuffer, dst: u64, a: []const f32, k: usize, r: usize, tmp: []f32) !void {
    loop_resident.transposeF32(a, k, r, tmp[0 .. r * k]);
    try buf.upload(dst - buf.ptr, std.mem.sliceAsBytes(tmp[0 .. r * k]));
}

pub fn openImpl(gpa: std.mem.Allocator, io: Io, mem: api.Slab, o: *const api.CardOptions, setup: *const Setup) !*Impl {
    const t0 = Io.Timestamp.now(io, .awake);
    // settings
    if (std.c.getenv("TF_DS_EDIT")) |v| if (v[0] != 0) return need("the plain weights: TF_DS_EDIT is set, and the card's file has no edits", .{}, error.CardConflict);
    if (o.streams < 1 or o.streams > api.max_streams) return need("1 to {d} streams, not {d}", .{ api.max_streams, o.streams }, error.CardConflict);
    if (o.context < 1 or o.context > glue.index_n_max or o.pool < 2 or o.pool % 2 != 0) return need("a context of at most {d} positions and an even pool, not {d} and {d}", .{ glue.index_n_max, o.context, o.pool }, error.CardConflict);
    if (o.key.len != 40) return need("both rank caches' keys (40 characters), not \"{s}\"", .{o.key}, error.CardConflict);
    const head = mem.at(slab.Head, slab.head_off).*;
    if (head.magic != slab.magic or head.wait_ns == 0) return need("an initialised slab with a wait limit", .{}, error.CardConflict);

    const c = try gpa.create(Impl);
    errdefer gpa.destroy(c);
    c.* = .{ .gpa = gpa, .d = undefined, .ctx = undefined, .mem = mem, .reg = undefined, .modules = undefined, .weights = undefined, .rope = undefined, .store = undefined, .scratch = undefined, .status = undefined, .pinned = undefined, .s = undefined, .streams = o.streams, .pool = o.pool, .context = o.context };
    try c.watch.start(io, head.wait_ns);
    errdefer c.watch.stop();
    c.watch.armFor(setup.start_ns + c.watch.limit_ns, mem, "the card's start", ""); // (its checks' own calls count as part of it)
    defer c.watch.disarm();
    c.d = cuda.Driver.openPath(o.lib) catch |err| return need("NVIDIA's driver: {s} does not open", .{o.lib}, err);
    errdefer c.d.close();
    const d = &c.d;

    // the device
    if (try d.deviceCount() < 1) return need("an NVIDIA card: the driver sees none", .{}, error.NoCard);
    const cap = try d.capability(0);
    if ((cap < 86 or cap >= 90) and cap != 120) return need("a card of compute capability 8.6 to 8.9 or 12.0 (its kernels' code), not {d}.{d}", .{ cap / 10, cap % 10 }, error.WrongCard);
    c.ctx = try cuda.Context.init(d, 0);
    errdefer c.ctx.deinit();
    defer c.leave();

    // the weights' file, before anything is allocated for it
    var why: cache.Why = .{};
    var file = cache.File.open(gpa, io, o.weights, .{ .keys = .{ o.key[0..20].*, o.key[20..40].* } }, &why) catch |err| return need("the weight file {s}: {s}", .{ o.weights, why.text() }, err);
    defer file.close(io);
    for ([_]?u64{ o.print, o.print1 }, 0..) |print, rank| if (print) |p| if (p != file.header.prints[rank])
        return need("a weight file made from the ranks' caches: {s} was made from other bytes than rank {d}'s (its fingerprint differs), write it again", .{ o.weights, rank }, error.CardFileOtherSource);

    // memory
    const keys = @max(o.context, 1024);
    const rope_rows = o.context + slab.max_rows + 1;
    const rope_len = std.mem.alignForward(usize, rope_rows * 32 * 4, 256);
    const sizes = sched.Group.sizes(keys, o.engram);
    var plan: Plan = .{};
    const store_len = plan.store(o.streams, o.pool);
    var scratch_len: usize = 0;
    inline for (@typeInfo(sched.Group).@"struct".field_names) |f| scratch_len += (@sizeOf(@FieldType(sched.Group, f)) / 8) * std.mem.alignForward(usize, @field(sizes, f), 256);
    scratch_len *= slab.max_groups;
    const buffers = file.data().len + 4 * rope_len + store_len + scratch_len + @sizeOf(sched.Status);
    const room = try c.ctx.memInfo();
    if (room.free < buffers + code_bytes) return need("{d} MiB free on the card, it has {d} (of {d})", .{ (buffers + code_bytes) / mib, room.free / mib, room.total / mib }, error.CardTooSmall);

    // every module, before any launch: a load behind a waiting kernel hangs
    var loaded: usize = 0;
    errdefer for (c.modules.values[0..loaded]) |*m| m.unload();
    for (&c.modules.values, setup.images.values, 0..) |*m, bytes, i| {
        m.* = cuda.Module.load(d, bytes) catch |err| return need("the {s} kernels' code for this card", .{@tagName(@as(sched.Kernel.Mod, @fromBackingInt(@intCast(i))))}, err);
        loaded += 1;
    }
    for (std.enums.values(sched.Kernel)) |k| {
        var name: [64]u8 = undefined;
        const f = c.modules.get(k.module()).function(try std.fmt.bufPrintSentinel(&name, "tf_ds_card_{s}", .{@tagName(k)}, 0)) catch |err| return need("a kernel {s}", .{@tagName(k)}, err);
        if (k.dynamicShared()) try f.allowDynamicShared(glue.denseSmem(sched.rows_max));
        c.s.k.set(k, f);
    }

    c.weights = try .alloc(d, file.data().len);
    errdefer c.weights.free();
    for (file.tensors) |*t| {
        file.check(t, &why) catch |err| return need("a sound weight file: {s}: {s}", .{ o.weights, why.text() }, err);
        try c.weights.upload(@intCast(t.offset), file.bytesOf(t));
    }
    // read back once: a wrong bit on the way would stay for the process's life, in every reply
    const back_from = Io.Timestamp.now(io, .awake);
    var back: cuda.HostBuffer = try .alloc(d, 16 * mib);
    defer back.free();
    for (file.tensors) |*t| try sameOnCard(&c.weights, @intCast(t.offset), file.bytesOf(t), back.bytes, t.name);
    const back_s = seconds(io, back_from);
    c.s.w = readWeights(&file, c.weights.ptr, o.engram) catch |err| return need("a weight file with every tensor of a round", .{}, err);

    c.rope = try .alloc(d, 4 * rope_len);
    errdefer c.rope.free();
    try loadTables(gpa, io, o.tables, &c.rope, rope_rows, rope_len, back.bytes);
    c.store = try .alloc(d, store_len);
    errdefer c.store.free();
    c.scratch = try .alloc(d, scratch_len);
    errdefer c.scratch.free();
    try c.scratch.fill8(0, null);
    c.status = try .alloc(d, @sizeOf(sched.Status));
    errdefer c.status.free();
    c.pinned = try .alloc(d, slab.max_groups * (@sizeOf(sched.Glue) + @sizeOf(sched.Own)));
    errdefer if (!c.stray) c.pinned.free();
    // the R5-A adapter (the loop schedule's r5a mode): the entry, the per-layer LoRA and the
    // scratch on the card, uploaded from the adapter's files (the fp32 decode path).
    if (o.adapter) |dir| {
        const dims = loop_adapter_host.Dims{};
        var h = try loop_adapter_host.HostAdapter.open(gpa, io, dir, dims);
        defer h.close(io);
        const r = dims.lora_rank;
        const inter = dims.inter;
        var need_bytes: usize = 0;
        const ent_gs = need_bytes; need_bytes += dims.hc * dims.dim * 4;
        const ent_gm = need_bytes; need_bytes += dims.hc * dims.dim * 4;
        const ent_a = need_bytes; need_bytes += 2 * dims.dim * dims.entry_rank * 4;
        const ent_b = need_bytes; need_bytes += dims.entry_rank * dims.dim * 4;
        const lay0 = need_bytes;
        const lay_bytes = 2 * r * dims.dim * 4 + 2 * r * dims.dim * 4 +
            r * dims.q_rank * 4 + r * dims.head_dim * 4 + r * dims.q_rank * 4 +
            r * dims.heads * dims.head_dim * 4 + dims.o_groups * r * dims.groupIn() * 4 +
            dims.o_groups * r * dims.o_rank * 4 + r * 8192 * 4 + r * dims.dim * 4 +
            r * inter * 4 + r * inter * 4 + r * inter * 4 + r * dims.dim * 4;
        need_bytes += lay_bytes * slab.layers;
        const scr0 = need_bytes;
        const scr_group = @as(usize, slab.max_rows) * dims.dim * 2 + @as(usize, slab.max_rows) * dims.hc * dims.entry_rank * 4 +
            @as(usize, slab.max_rows) * dims.hc * 4 * 4 + @max(dims.o_groups, 2) * @as(usize, slab.max_rows) * r * 4;
        need_bytes += scr_group * slab.max_groups;
        const router_n = h.routerLayerCount();
        const router_w_bytes = dims.experts * dims.dim * 2;
        const router_b_bytes = dims.experts * 4;
        const router_w_aligned = std.mem.alignForward(usize, router_w_bytes, 256);
        const router_b_aligned = std.mem.alignForward(usize, router_b_bytes, 256);
        const router_stride = router_w_aligned + router_b_aligned;
        const router0 = std.mem.alignForward(usize, need_bytes, 256);
        if (router_n > 0) need_bytes = router0 + router_n * router_stride;
        var buf: cuda.DeviceBuffer = try .alloc(d, need_bytes);
        errdefer buf.free();
        try buf.upload(ent_gs, h.entry[0]);
        try buf.upload(ent_gm, h.entry[1]);
        try buf.upload(ent_a, h.entry[2]);
        try buf.upload(ent_b, h.entry[3]);
        var adapt: sched.Adapt = .{
            .entry = .{ .gs = buf.ptr + ent_gs, .gm = buf.ptr + ent_gm, .a = buf.ptr + ent_a, .b = buf.ptr + ent_b },
            .out = .{ buf.ptr + scr0, buf.ptr + scr0 + scr_group },
            .mid = .{ buf.ptr + scr0 + slab.max_rows * dims.dim * 2, buf.ptr + scr0 + scr_group + slab.max_rows * dims.dim * 2 },
            .stat = .{ buf.ptr + scr0 + slab.max_rows * dims.dim * 2 + slab.max_rows * dims.hc * dims.entry_rank * 4, buf.ptr + scr0 + scr_group + slab.max_rows * dims.dim * 2 + slab.max_rows * dims.hc * dims.entry_rank * 4 },
            .t = .{ buf.ptr + scr0 + slab.max_rows * dims.dim * 2 + slab.max_rows * dims.hc * dims.entry_rank * 4 + slab.max_rows * dims.hc * 4 * 4, buf.ptr + scr0 + scr_group + slab.max_rows * dims.dim * 2 + slab.max_rows * dims.hc * dims.entry_rank * 4 + slab.max_rows * dims.hc * 4 * 4 },
        };
        const pairbuf = try gpa.alloc(f32, dims.dim * 2 * r);
        defer gpa.free(pairbuf);
        const tbuf = try gpa.alloc(f32, @max(2 * r * dims.dim, r * @max(dims.groupIn(), inter / 2)));
        defer gpa.free(tbuf);
        const rw_out = try gpa.alloc(u8, if (router_n > 0) router_w_bytes else 0);
        defer gpa.free(rw_out);
        const rb_out = try gpa.alloc(u8, if (router_n > 0) router_b_bytes else 0);
        defer gpa.free(rb_out);
        var router_idx: usize = 0;
        var li: usize = 0;
        while (li < slab.layers) : (li += 1) {
            if (h.layers[li] == null) continue; // the adapter's layers only (core + coda)
            const at = buf.ptr + lay0 + lay_bytes * li;
            var slices: [loop_adapter_host.sites.len]loop_adapter_host.Slice = undefined;
            var ns: usize = 0;
            defer for (slices[0..ns]) |*x| x.free(gpa);
            for (loop_adapter_host.sites, 0..) |site, i| {
                slices[i] = try h.slice(gpa, li, site, 0, 1);
                ns += 1;
            }
            const S = struct {
                fn of(all: *const [loop_adapter_host.sites.len]loop_adapter_host.Slice, site: loop_adapter_host.Site) *const loop_adapter_host.Slice {
                    return &all[@backingInt(site)];
                }
            };
            const wqa = S.of(&slices, .wq_a);
            const wkv = S.of(&slices, .wkv);
            const wqb = S.of(&slices, .wq_b);
            const wo = S.of(&slices, .wo_a);
            const wob = S.of(&slices, .wo_b);
            const w1 = S.of(&slices, .w1);
            const w3 = S.of(&slices, .w3);
            const w2 = S.of(&slices, .w2);
            var off: usize = 0;
            const in_a = at + off; off += 2 * r * dims.dim * 4;
            const sh_a = at + off; off += 2 * r * dims.dim * 4;
            const wq_a_b = at + off; off += r * dims.q_rank * 4;
            const wkv_b = at + off; off += r * dims.head_dim * 4;
            const wq_b_a = at + off; off += r * dims.q_rank * 4;
            const wq_b_b = at + off; off += r * dims.heads * dims.head_dim * 4;
            const wo_a_a = at + off; off += dims.o_groups * r * dims.groupIn() * 4;
            const wo_a_b = at + off; off += dims.o_groups * r * dims.o_rank * 4;
            const wo_b_a = at + off; off += r * 8192 * 4;
            const wo_b_b = at + off; off += r * dims.dim * 4;
            const w1_b = at + off; off += r * inter * 4;
            const w3_b = at + off; off += r * inter * 4;
            const w2_a = at + off; off += r * inter * 4;
            const w2_b = at + off; off += r * dims.dim * 4;
            loop_resident.packPair(wqa.a, wkv.a, pairbuf, dims.dim, r);
            try putAF32T(&buf, in_a, pairbuf, dims.dim, 2 * r, tbuf);
            loop_resident.packPair(w1.a, w3.a, pairbuf, dims.dim, r);
            try putAF32T(&buf, sh_a, pairbuf, dims.dim, 2 * r, tbuf);
            try buf.upload(wq_a_b - buf.ptr, std.mem.sliceAsBytes(wqa.b));
            try buf.upload(wkv_b - buf.ptr, std.mem.sliceAsBytes(wkv.b));
            try putAF32T(&buf, wq_b_a, wqb.a, wqb.k, r, tbuf);
            try buf.upload(wq_b_b - buf.ptr, std.mem.sliceAsBytes(wqb.b));
            for (0..wo.groups) |g| try putAF32T(&buf, wo_a_a + g * r * wo.k * 4, wo.a[g * wo.k * r ..][0 .. wo.k * r], wo.k, r, tbuf);
            try buf.upload(wo_a_b - buf.ptr, std.mem.sliceAsBytes(wo.b));
            try putAF32T(&buf, wo_b_a, wob.a, wob.k, r, tbuf);
            try buf.upload(wo_b_b - buf.ptr, std.mem.sliceAsBytes(wob.b));
            try buf.upload(w1_b - buf.ptr, std.mem.sliceAsBytes(w1.b));
            try buf.upload(w3_b - buf.ptr, std.mem.sliceAsBytes(w3.b));
            try putAF32T(&buf, w2_a, w2.a, w2.k, r, tbuf);
            try buf.upload(w2_b - buf.ptr, std.mem.sliceAsBytes(w2.b));
            var gate_ptr: u64 = 0;
            var bias_ptr: u64 = 0;
            if (h.routers[li]) |hr| {
                const gw_t = file.tensor(li, .gate_w) orelse return error.MissingTensor;
                const gb_t = file.tensor(li, .gate_b) orelse return error.MissingTensor;
                loop_adapter_host.foldRouter(file.bytesOf(gw_t), file.bytesOf(gb_t), hr, rw_out, rb_out);
                const rbase = router0 + router_idx * router_stride;
                try buf.upload(rbase, rw_out);
                try buf.upload(rbase + router_w_aligned, rb_out);
                gate_ptr = buf.ptr + rbase;
                bias_ptr = buf.ptr + rbase + router_w_aligned;
                router_idx += 1;
            }
            adapt.layers[li] = .{
                .in_a = in_a, .sh_a = sh_a, .wq_a_b = wq_a_b, .wkv_b = wkv_b,
                .wq_b_a = wq_b_a, .wq_b_b = wq_b_b, .wo_a_a = wo_a_a, .wo_a_b = wo_a_b,
                .wo_b_a = wo_b_a, .wo_b_b = wo_b_b, .w1_b = w1_b, .w3_b = w3_b,
                .w2_a = w2_a, .w2_b = w2_b, .gate = gate_ptr, .bias = bias_ptr,
            };
        }
        if (router_idx > 0) {
            std.log.info("dsv41: card loop pass-1 router pre-folded {d} layer(s) ({d} MiB)", .{ router_idx, (router_idx * router_stride) / mib });
        }
        c.s.adapt = adapt;
        c.adapt_buf = buf;
    }
    try c.clear();

    c.reg = Registered.init(d, mem.mem) catch |err| return need("the slab's {d} MiB registered with CUDA", .{mem.mem.len / mib}, err);
    errdefer if (!c.stray) c.reg.deinit();

    var streams: usize = 0;
    errdefer for (c.s.streams[0..streams]) |*x| x.deinit();
    for (&c.s.streams) |*x| {
        x.* = try .init(d, true);
        streams += 1;
    }
    var events: usize = 0;
    errdefer for (c.s.stored[0..events]) |*e| e.deinit();
    for (&c.s.stored) |*e| {
        e.* = try .init(d, false);
        events += 1;
    }
    var at = c.scratch.ptr;
    for (&c.s.grp) |*g| inline for (@typeInfo(sched.Group).@"struct".field_names) |f| {
        const n = std.mem.alignForward(usize, @field(sizes, f), 256);
        const to = &@field(g, f);
        if (@TypeOf(to.*) == u64) {
            to.* = at;
            at += n;
        } else for (to) |*x| {
            x.* = at;
            at += n;
        }
    };
    const r = c.rope.ptr;
    c.s.st = plan.state(c.store.ptr);
    c.s.st.cos = .{ r, r + 2 * rope_len };
    c.s.st.sin = .{ r + rope_len, r + 3 * rope_len };
    c.s.slab_at = c.reg.ptr;
    c.s.wait_ns = head.wait_ns;
    c.s.status = c.status.ptr;
    c.s.out = @ptrCast(@alignCast(c.pinned.bytes.ptr));
    c.s.back = @ptrCast(@alignCast(c.pinned.bytes.ptr + slab.max_groups * @sizeOf(sched.Glue)));
    c.s.sms = @intCast(try c.ctx.attribute(.multiprocessor_count));
    c.s.keys = keys;
    c.s.engram = o.engram;
    c.pass = o.pass_rings;
    c.s.cd_omega = o.cd_omega;
    c.s.launches = 0;
    c.s.broken = .no;
    c.s.last = @splat(0);
    c.s.where = .{};
    c.s.graphs = @splat(null);
    c.s.graph_next = 0;
    c.s.graph_hits = 0;
    c.s.graph_captures = 0;
    c.s.graph_fork = try .init(d, false);
    errdefer if (c.s.graph_fork) |*e| { e.deinit(); c.s.graph_fork = null; };
    c.s.graph_join = try .init(d, false);
    errdefer if (c.s.graph_join) |*e| { e.deinit(); c.s.graph_join = null; };
    c.s.graphs_on = cardGraphsEnv();
    errdefer c.s.deinitGraphs();

    var name: [64]u8 = undefined;
    std.log.info("dsv41: card {s}: {d} MiB of weights, {d} of pools and rings, {d} of RoPE tables, {d} of scratch; {d} MiB free before, {d} after", .{ try c.ctx.name(&name), c.weights.len / mib, c.store.len / mib, c.rope.len / mib, c.scratch.len / mib, room.free / mib, (try c.ctx.memInfo()).free / mib });
    c.thread = try std.Thread.spawn(.{}, Impl.loop, .{c});
    errdefer c.stop();
    if (setup.selftest) {
        // on a failure nothing may run any more when the buffers go: every kernel's wait is bounded
        errdefer {
            c.enter() catch {};
            c.ctx.synchronize() catch {
                c.stray = true;
            };
        }
        checks.roundTrips(c, io) catch |err| return need("{d} flag round trips within the wait limit", .{checks.round_trips}, err);
        checks.replay(c) catch |err| return need("the start's rounds to agree and to be finite", .{}, err);
        try c.enter();
        c.s.clearGraphs();
        c.s.graph_hits = 0;
        c.s.graph_captures = 0;
        try c.clear();
        mem.init(head.rank, head.wait_ns);
    }
    std.log.info("dsv41: card open after {d:.1} s, {d:.1} of them for the weights read back (CUDA graphs: {s})", .{ seconds(io, t0), back_s, if (c.s.graphs_on) "on" else "off" });
    return c;
}

/// The places of rings, raw stores and pools in one allocation.
const Plan = struct {
    ring: [slab.layers]usize = undefined,
    pass_ring: [slab.pass_layers]usize = undefined,
    anchor: [slab.max_groups]usize = undefined,
    anchor_pre: [slab.max_groups]usize = undefined,
    raws: [6]usize = undefined,
    planes: [4][4]usize = undefined,

    fn store(p: *Plan, streams: usize, pool: usize) usize {
        var at: usize = 0;
        const take = struct {
            fn f(n: *usize, len: usize) usize {
                const was = n.*;
                n.* = std.mem.alignForward(usize, was + len, 256);
                return was;
            }
        }.f;
        for (&p.ring) |*x| x.* = take(&at, streams * slab.ring_bytes);
        for (&p.pass_ring) |*x| x.* = take(&at, streams * slab.pass_ring_bytes);
        for (&p.anchor) |*x| x.* = take(&at, slab.max_rows * 4 * slab.hidden * 2);
        for (&p.anchor_pre) |*x| x.* = take(&at, slab.max_rows * 4 * 4);
        for (&p.raws) |*x| x.* = take(&at, streams * slab.raw_bytes);
        for (&p.planes, slab.pool_ratio) |*l, ratio| for (l, slab.plane_row) |*x, row| {
            x.* = take(&at, pool / ratio * row);
        };
        return at;
    }

    fn state(p: *const Plan, base: u64) sched.State {
        var s: sched.State = undefined;
        for (&s.ring, p.ring) |*x, at| x.* = base + at;
        for (&s.pass_ring, p.pass_ring) |*x, at| x.* = base + at;
        for (&s.anchor, p.anchor) |*x, at| x.* = base + at;
        for (&s.anchor_pre, p.anchor_pre) |*x, at| x.* = base + at;
        for (&s.raws, p.raws) |*x, at| x.* = base + at;
        for (&s.planes, p.planes) |*l, from| for (l, from) |*x, at| {
            x.* = base + at;
        };
        return s;
    }
};

/// std.mem.eql, whose code for zen 5 is ten times slower (1 GB/s): the start reads 5 GB back.
pub fn same(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    const block = 4096;
    var i: usize = 0;
    while (a.len - i >= block) : (i += block) {
        var x: u64 = 0;
        for (std.mem.bytesAsSlice(u64, a[i..][0..block]), std.mem.bytesAsSlice(u64, b[i..][0..block])) |p, q| x |= p ^ q;
        if (x != 0) return false;
    }
    return std.mem.eql(u8, a[i..], b[i..]);
}

/// The bytes at `at` of a buffer, read back in pieces of `room`, are `want`.
fn sameOnCard(b: *cuda.DeviceBuffer, at: usize, want: []const u8, room: []u8, name: []const u8) !void {
    var i: usize = 0;
    while (i < want.len) {
        const n = @min(room.len, want.len - i);
        try b.download(at + i, room[0..n]);
        if (!same(room[0..n], want[i..][0..n])) return need("memory that keeps its bits: {s} read back from the card is not what was sent (its bytes {d} to {d})", .{ name, i, i + n }, error.CardUploadDiffers);
        i += n;
    }
}

fn seconds(io: Io, from: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(from.durationTo(Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
}

fn loadTables(gpa: std.mem.Allocator, io: Io, dir: []const u8, to: *cuda.DeviceBuffer, rows: usize, step: usize, back: []u8) !void {
    const part = try gpa.alloc(u8, rows * 32 * 4);
    defer gpa.free(part);
    for ([_][]const u8{ "rope-plain-cos.f32", "rope-plain-sin.f32", "rope-compressed-cos.f32", "rope-compressed-sin.f32" }, 0..) |name, i| {
        const path = try std.fs.path.join(gpa, &.{ dir, name });
        defer gpa.free(path);
        var f = Io.Dir.cwd().openFile(io, path, .{}) catch |err| return need("the RoPE table {s}", .{path}, err);
        defer f.close(io);
        if (try f.readPositionalAll(io, part, 0) != part.len) return need("{d} rows in the RoPE table {s}", .{ rows, path }, error.ShortRopeTable);
        try to.upload(i * step, part);
        try sameOnCard(to, i * step, part, back, name);
    }
}

fn readWeights(f: *const cache.File, base: u64, engram: bool) !sched.Weights {
    const R = struct {
        f: *const cache.File,
        base: u64,

        fn t(x: @This(), l: ?usize, role: cache.Role) !u64 {
            return x.base + (x.f.tensor(l, role) orelse return error.MissingTensor).offset;
        }
        fn lin(x: @This(), l: ?usize, p: cache.Proj) !glue.Lin {
            const v = x.f.linear(l, p) orelse return error.MissingTensor;
            return .{ .T = x.base + v.T, .suh = x.base + v.suh, .svh = x.base + v.svh, .K = @intCast(v.K), .N = @intCast(v.N), .K2 = @intCast(v.K2) };
        }
    };
    const x: R = .{ .f = f, .base = base };
    var w: sched.Weights = .{ .head = try x.lin(null, .head), .norm = try x.t(null, .norm) };
    for (&w.layers, 0..) |*y, l| {
        inline for (.{
            .{ "an", .attn_norm }, .{ "fn_a", .hc_attn_fn },  .{ "sc_a", .hc_attn_scale }, .{ "ba_a", .hc_attn_base },
            .{ "fnw", .ffn_norm }, .{ "fn_f", .hc_ffn_fn },   .{ "sc_f", .hc_ffn_scale },  .{ "ba_f", .hc_ffn_base },
            .{ "qn", .q_norm },    .{ "kvn", .kv_norm },      .{ "sink", .sink },          .{ "gate", .gate_w },
            .{ "bias", .gate_b },  .{ "woa_suh", .wo_a_suh },
        }) |p| @field(y, p[0]) = try x.t(l, p[1]);
        inline for (.{
            .{ "wqa", .wq_a }, .{ "wkv", .wkv }, .{ "wqb", .wq_b }, .{ "wob", .wo_b }, .{ "w1", .shared_w1 }, .{ "w3", .shared_w3 }, .{ "w2", .shared_w2 },
        }) |p| @field(y, p[0]) = try x.lin(l, p[1]);
        for (&y.woa, 0..) |*v, g| v.* = try x.lin(l, .woA(g));
        if (std.mem.indexOfScalar(u8, &slab.pool_layers, @intCast(l))) |p| {
            y.cwkv = try x.lin(l, .comp_wkv);
            if (slab.pool_ratio[p] == 2) y.cgate = try x.lin(l, .comp_wgate);
            y.iwk = try x.lin(l, .idx_wk);
            y.cn = try x.t(l, .comp_norm);
            y.ikn = try x.t(l, .idx_k_norm);
        }
        if (f.linear(l, .idx_wq_b) != null) {
            y.iwqb = try x.lin(l, .idx_wq_b);
            y.wproj = try x.t(l, .idx_proj_h);
        }
        if (engram and (l == engram_at[0] or l == engram_at[1])) {
            y.eng = try x.lin(l, .engram_wkv);
            y.qk = try x.t(l, .engram_qk);
        }
    }
    return w;
}
const engram_at = sched.engram_at;
