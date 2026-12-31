//! What forward.zig's tests run on: a rank's Model with a fake card, link and HIP runtime, and real Engram reads.
const std = @import("std");
const gpu = @import("gpu");
const api = @import("api.zig");
const model = @import("../model.zig");
const forward = @import("forward.zig");
const engram = @import("../engram.zig");
const engram_io = @import("../engram_io.zig");
const engram_aio = @import("../engram_aio.zig");
const exl3_experts = @import("../exl3_experts.zig");
const prompt = @import("../prompt.zig");
const round = @import("../round.zig");
const config = @import("../config.zig");
const coll = @import("../coll.zig");
const lanes = @import("../lanes.zig");
const Stream = @import("lanes").Stream;
const slab = api.slab;
const Model = model.Model;
const t = std.testing;
const gpa = std.heap.c_allocator;

pub const Ev = enum { image, pool, begin, queue_round, launches, card_finish, link_finish, card_check, coll_check, card_logits, upload, sync, image_back, pool_back, push, pull, kept };

/// What happened, a run of equal events once, and the call to fail.
pub const Log = struct {
    pub var got: [64]Ev = undefined;
    pub var n: usize = 0;
    pub var launches: usize = 0;
    pub var aborts: usize = 0;
    pub var fail: ?Ev = null;
    pub var fail_launch: ?usize = null;

    pub fn note(e: Ev) error{Refused}!void {
        if (n == 0 or got[n - 1] != e) {
            got[n] = e;
            n += 1;
        }
        if (fail == e) return error.Refused;
    }
    pub fn reset() void {
        n = 0;
        launches = 0;
        aborts = 0;
        fail = null;
        fail_launch = null;
    }
    pub fn expect(want: []const Ev) !void {
        try t.expectEqualSlices(Ev, want, got[0..n]);
    }
};

const rows_a_table = 24 * 7;
const cap = 4 * slab.piece_positions;

pub const Rig = struct {
    f: exl3_experts.FakeDecode,
    log: @import("../tri.zig").Log,
    c: config.Config,
    w: @import("../weights.zig").Weights,
    layers: [slab.layers]@import("../weights.zig").Layer,
    cc: coll.Coll,
    rings: [slab.layers]u64,
    tmp: std.testing.TmpDir,
    tables: engram_io.Tables,
    pool: *engram_io.Pool,
    arena: std.heap.ArenaAllocator,
    embed: []u16,
    cand: [slab.max_rows * 2 * round.cand_stride]u8 align(64),
    ctx: gpu.Context,
    m: Model,
    j: forward.Join,

    /// Asked of the card in the middle of a round: what must and must not be there yet.
    pub var now: *Rig = undefined;

    pub fn init(r: *Rig, rank: u32) !void {
        now = r;
        Log.reset();
        r.arena = .init(gpa);
        const a = r.arena.allocator();
        var y: config.Why = .{};
        r.c = try config.parse(a, config.test_config, &y);
        r.f.init();
        gpu.launch.before = before;
        r.f.driver.api.hipMemcpyHtoDAsync = upload;
        r.f.driver.api.hipMemcpyDtoHAsync = download;
        r.f.driver.api.hipMemcpyDtoH = copyBack;
        r.f.driver.api.hipMemcpyDtoDAsync = across;
        r.f.driver.api.hipMalloc = malloc;
        r.f.driver.api.hipFree = free;
        r.f.driver.api.hipStreamQuery = idle;
        r.f.driver.api.hipStreamSynchronize = synchronize;
        r.log = .{ .gpa = gpa };
        r.m = undefined;
        const m = &r.m;
        m.loop = .{};
        m.loop_host = null;
        m.loop_resident = null;
        m.loop_k = null;
        r.f.engine(&m.eng, &r.c, &r.log);
        for (&r.layers, 0..) |*l, i| l.* = .{ .idx = @intCast(i), .ratio = 1, .experts = exl3_experts.FakeDecode.table };
        r.w.layers = &r.layers;
        m.eng.w = &r.w;
        m.eng.d = &r.f.driver;
        m.eng.world = 2;
        m.eng.experts_split = .{ .layers = 12 };
        r.f.comm.rank = rank;
        r.cc = .{ .ptr = r, .vtable = &.{ .all_gather = undefined, .abort = undefined, .close = undefined, .check = collCheck }, .rank = rank, .world = 2, .capturable = false };
        m.coll = r.cc;
        m.stream = m.eng.s;
        m.ch.xsd = exl3_experts.FakeDecode.scratch;
        // only the buffers a round with the card uses: every other one 0
        inline for (@typeInfo(round.Round).@"struct".field_names) |name| if (@FieldType(round.Round, name) == u64) {
            @field(m.rd, name) = 0;
        };
        inline for (.{ "x", "pick", "mw", "pm", "taps", "hcr", "logits" }, 1..) |name, i| @field(m.rd, name) = i << 24;
        m.amax = 0x9000000;
        m.io = t.io;
        m.head_argmax = .on;
        m.tile_select = .off;
        m.dense_fuse = .off;
        m.round_index = .off;
        m.prof = false;
        m.graphs = null;
        m.eh = null;
        m.dr = null;
        m.ev_head = null;
        m.vocab = slab.vocab;
        m.context_cap = cap;
        m.streams = 4;
        m.spans = .empty;
        r.ctx = .{ .d = &r.f.driver, .device = 0 };
        m.ctx = &r.ctx;
        m.logits = try a.alloc(f32, slab.max_rows * slab.vocab);
        r.cand = @splat(0);
        m.cand_buf = .{ .d = &r.f.driver, .bytes = &r.cand };
        r.rings = @splat(0x100000);
        m.rings = &r.rings;
        m.ring_view = try a.alloc(u64, slab.layers);
        m.caches = .{ .cap = cap, .slots = 4 };
        for (slab.pool_layers, slab.pool_ratio) |l, ratio| {
            m.caches.comp_codes[l] = 0x200000;
            m.caches.comp_scales[l] = 0x200000;
            m.caches.idx_codes[l] = 0x200000;
            m.caches.idx_scales[l] = 0x200000;
            if (ratio == 2) {
                m.caches.raw_kv[l] = 0x300000;
                m.caches.raw_score[l] = 0x300000;
            }
        }
        const fun = struct {
            fn at(d: *gpu.Driver, h: usize) gpu.Function {
                return .{ .d = d, .handle = @ptrFromInt(h) };
            }
        }.at;
        r.embed = try a.alloc(u16, 64 * slab.hidden);
        for (r.embed, 0..) |*v, i| v.* = @truncate(i *% 40503);
        const mem = try api.Slab.map();
        mem.init(rank, 500 * std.time.ns_per_ms);
        r.j = .{ .pinned = undefined, .side = .{
            .gpa = gpa,
            .rank = rank,
            .mem = mem,
            .hip = 0x40000000,
            .kernels = .{ .take = fun(&r.f.driver, 0x100), .give = fun(&r.f.driver, 0x200), .give1 = fun(&r.f.driver, 0x300), .tail = fun(&r.f.driver, 0x400) },
            .link = .{ .ptr = r, .vtable = &.{ .begin = begin, .finish = linkFinish, .push = push, .pull = pull, .abort = abort, .close = nothing } },
            .card = if (rank == 0) .{ .ptr = r, .vtable = &.{ .queueRound = queueRound, .finish = cardFinish, .check = cardCheck, .logits = cardLogits, .image = image, .pool = poolRows, .close = nothing } } else null,
            .embed = r.embed,
        } };
        m.card = &r.j;
        m.card_fill = null;
        try r.openEngram(a);
    }

    pub fn openEngram(r: *Rig, a: std.mem.Allocator) !void {
        r.tmp = t.tmpDir(.{ .iterate = true });
        const n = rows_a_table;
        const l = r.c.engram_layers.slice();
        const one = n * 264;
        const json = try std.fmt.allocPrint(a, "{{\"layers.{d}.engram.embed.weight\":{{\"dtype\":\"U8\",\"shape\":[{d},256],\"data_offsets\":[0,{d}]}},\"layers.{d}.engram.embed.scale\":{{\"dtype\":\"U8\",\"shape\":[{d},8],\"data_offsets\":[{d},{d}]}}," ++
            "\"layers.{d}.engram.embed.weight\":{{\"dtype\":\"U8\",\"shape\":[{d},256],\"data_offsets\":[{d},{d}]}},\"layers.{d}.engram.embed.scale\":{{\"dtype\":\"U8\",\"shape\":[{d},8],\"data_offsets\":[{d},{d}]}}}}", .{ l[0], n, n * 256, l[0], n, n * 256, one, l[1], n, one, one + n * 256, l[1], n, one + n * 256, 2 * one });
        const file = try a.alloc(u8, 8 + json.len + 2 * one);
        std.mem.writeInt(u64, file[0..8], json.len, .little);
        @memcpy(file[8..][0..json.len], json);
        for (file[8 + json.len ..], 0..) |*b, i| b.* = @intCast(100 + (i * 7 + i / 251) % 60);
        try r.tmp.dir.writeFile(t.io, .{ .sub_path = "e.safetensors", .data = file });
        r.tables = try engram_io.Tables.open(gpa, t.io, try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &r.tmp.sub_path }));
        r.pool = try engram_io.Pool.init(gpa, t.io, 2);
        const map = try a.alloc(i32, 64);
        for (map, 0..) |*x, i| x.* = @intCast(i);
        var h: engram.Hasher = .{ .layers = 2, .ngram = r.c.engram_ngram, .heads = r.c.engram_heads, .mult = @splat(@splat(0)), .map = map, .pad = 0 };
        for (0..2) |x| {
            for (0..h.ngram) |i| h.mult[x][i] = @intCast(2 * (i + 3 * x) + 1);
            for (0..h.cols()) |k| {
                h.primes[x][k] = 7;
                h.offsets[x][k] = @intCast(7 * k);
            }
        }
        r.j.eh = try prompt.EngramHost.init(a, &r.c, h, &r.tables, r.pool, 0, 1, 2 * slab.max_rows);
        r.j.aio = try engram_aio.Aio.init(gpa, t.io, 2048);
        r.j.eh.aio = r.j.aio;
    }

    pub fn deinit(r: *Rig) void {
        r.j.aio.?.deinit();
        r.pool.deinit(gpa);
        r.tables.close();
        r.tmp.cleanup();
        r.j.side.mem.unmap();
        r.log.deinit();
        r.f.deinit();
        r.arena.deinit();
    }

    // the fakes
    pub fn before(_: gpu.Function, _: gpu.Config, _: *const gpu.Args) gpu.Error!void {
        if (Log.fail_launch == Log.launches) return error.Invalid;
        Log.launches += 1;
        Log.note(.launches) catch return error.Invalid;
        std.debug.assert(!now.engramUp(0) and !now.engramUp(1)); // (never waited for before the iGPU has its work)
    }
    pub fn upload(_: ?*anyopaque, _: ?*anyopaque, _: usize, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
        if (now.j.live or Log.n > 0 and Log.got[Log.n - 1] == .card_logits) Log.note(.upload) catch {};
        return 0;
    }
    pub fn download(_: ?*anyopaque, _: ?*anyopaque, _: usize, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
        return 0;
    }
    pub fn copyBack(_: ?*anyopaque, _: ?*anyopaque, _: usize) callconv(.c) gpu.abi.Result {
        return 0;
    }
    pub fn idle(_: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
        return 0;
    }
    pub fn synchronize(_: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
        Log.note(.sync) catch return gpu.abi.error_not_ready; // (the one result Driver.check does not log)
        return 0;
    }
    pub fn engramUp(r: *Rig, l: usize) bool {
        return r.j.side.mem.isUp(slab.flagAt(.engram, 0, l), r.j.side.epoch);
    }
    pub fn published(r: *Rig) bool {
        return r.j.side.epoch != 0 and r.j.side.mem.desc().epoch == r.j.side.epoch;
    }
    pub fn begin(_: *anyopaque, d: *const slab.Desc) anyerror!void {
        std.debug.assert(now.published() and d.epoch == now.j.side.epoch);
        try Log.note(.begin);
    }
    pub fn queueRound(_: *anyopaque, d: *const slab.Desc) anyerror!void {
        std.debug.assert(now.published() and !now.engramUp(0));
        for (0..d.rows) |i| std.debug.assert(std.mem.eql(u8, now.j.side.mem.mem[slab.emb_off + i * slab.x_row ..][0..slab.x_row], std.mem.sliceAsBytes(now.embed[@as(usize, @intCast(d.id[i])) * slab.hidden ..][0..slab.hidden])));
        try Log.note(.queue_round);
    }
    pub fn cardFinish(_: *anyopaque) anyerror!void {
        try Log.note(.card_finish);
    }
    pub fn linkFinish(_: *anyopaque) coll.Error!void {
        Log.note(.link_finish) catch return error.PeerLost;
    }
    pub fn cardCheck(_: *anyopaque) coll.Error!void {
        Log.note(.card_check) catch return error.CollectiveFailed;
    }
    pub fn cardLogits(_: *anyopaque, rows: usize) anyerror!void {
        try Log.note(.card_logits);
        for (std.mem.bytesAsSlice(f32, now.j.side.mem.mem[slab.logits_off..][0 .. rows * slab.logits_row]), 0..) |*v, i| v.* = @floatFromInt(i % 1000);
    }
    pub fn image(_: *anyopaque, dir: api.Card.Dir, _: usize, _: usize) anyerror!void {
        try Log.note(if (dir == .to_card) .image else .image_back);
    }
    pub fn poolRows(_: *anyopaque, dir: api.Card.Dir, _: usize, _: usize, _: usize, _: usize) anyerror!void {
        try Log.note(if (dir == .to_card) .pool else .pool_back);
    }
    pub fn collCheck(_: *anyopaque) coll.Error!void {
        Log.note(.coll_check) catch return error.CollectiveFailed;
    }
    pub fn nothing(_: *anyopaque) void {}
    pub fn across(_: ?*anyopaque, _: ?*anyopaque, _: usize, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
        Log.note(.kept) catch return gpu.abi.error_not_ready;
        return 0;
    }
    pub fn malloc(p: *?*anyopaque, _: usize) callconv(.c) gpu.abi.Result {
        p.* = @ptrFromInt(0x50000000);
        return 0;
    }
    pub fn free(_: ?*anyopaque) callconv(.c) gpu.abi.Result {
        return 0;
    }

    // rank 0's messages on the card's link, as rank 1 finds them
    const Msg = struct { site: slab.Site, len: usize, head: [32]u8 };
    pub var wire: std.ArrayList(Msg) = .empty;
    /// The end of the control link where rank 1 reads: the frame must be in it before the first message.
    pub var control: std.c.fd_t = -1;

    pub fn push(_: *anyopaque, site: slab.Site, bytes: []const u8) coll.Error!void {
        var b: [1]u8 = undefined;
        std.debug.assert(std.c.recv(control, &b, 1, std.c.MSG.PEEK | std.c.MSG.DONTWAIT) == 1);
        Log.note(.push) catch return error.PeerLost;
        var m: Msg = .{ .site = site, .len = bytes.len, .head = @splat(0) };
        @memcpy(m.head[0..@min(32, bytes.len)], bytes[0..@min(32, bytes.len)]);
        wire.append(gpa, m) catch return error.CollectiveFailed;
    }
    fn abort(_: *anyopaque) void {
        Log.aborts += 1;
    }
    pub fn pull(_: *anyopaque, site: slab.Site, out: []u8) coll.Error!void {
        Log.note(.pull) catch return error.PeerLost;
        if (wire.items.len == 0) return error.Timeout;
        const m = wire.orderedRemove(0);
        if (m.site != site or m.len != out.len) return error.Mismatch;
        @memcpy(out[0..@min(32, out.len)], m.head[0..@min(32, out.len)]);
    }

    pub fn verify(r: *Rig, rows: round.Rows, head: round.HeadMode) !void {
        return r.m.verify(rows, &.{ false, false }, .none, head);
    }
};

/// Two streams: 2 rows of slot 3 at position 100, 3 rows of slot 0 at 40.
pub const Two = struct {
    pub var a: [102]i32 = undefined;
    pub var b: [43]i32 = undefined;
    pub var wins: [2]round.Window = undefined;
    pub fn rows() round.Rows {
        for (&a, 0..) |*x, i| x.* = @intCast(1 + i % 60);
        for (&b, 0..) |*x, i| x.* = @intCast(1 + (i * 5) % 60);
        wins = .{ .{ .row = 0, .n = 2, .seq = &a }, .{ .row = 2, .n = 3, .seq = &b } };
        const s = struct {
            var ids: [5]i64 = undefined;
        };
        s.ids = .{ a[100], a[101], b[40], b[41], b[42] };
        return .{ .ids = &s.ids, .pos = &.{ 100, 101, 40, 41, 42 }, .slots = &.{ 3, 3, 0, 0, 0 }, .bases = &.{ 8192, 8192, 0, 0, 0 }, .ends = &.{ 10240, 10240, 8192, 8192, 8192 }, .windows = &wins, .want = 24 };
    }
};

/// Both ranks after a first round, slot 3 a reply past its prompt of 100, the control link a socket pair.
pub const Chat = struct {
    r: [2]Rig,
    sv: [2]std.c.fd_t,
    ln: lanes.Lanes,
    s: Stream,

    pub fn init(x: *Chat) !void {
        try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &x.sv));
        Rig.control = x.sv[1];
        Rig.wire = .empty;
        for (&x.r, 0..) |*r, rank| {
            try r.init(@intCast(rank));
            try r.verify(Two.rows(), .argmax);
            const m = &r.m;
            m.cfg = r.c;
            m.world = 2;
            m.fan = .{};
            m.fan.links[0] = .{ .fd = x.sv[rank] };
            m.pool_cap = cap;
            m.snap_spare = null;
            m.snap_reuse = false;
            m.eprefetch = null;
            m.ahead = null;
            m.ahead_planned = false;
            m.fill_seq = &.{};
        }
        x.ln = .{ .gpa = gpa, .m = &x.r[0].m, .peer = x.r[0].m.fan.links[0] };
        x.s = try Stream.init(gpa, .{ .id = "chat", .prompt = &@as([100]u32, @splat(5)), .max_new = 1000 });
        try x.s.context.appendNTimes(gpa, 6, 400);
        try x.ln.streams.put(gpa, &x.s, .{ .slot = 3, .base = 8192, .end = 10240 });
        x.on(0);
    }

    pub fn deinit(x: *Chat) void {
        for (x.ln.snaps.items) |sn| {
            sn.buf.free();
            gpa.destroy(sn);
        }
        x.ln.snaps.deinit(gpa);
        x.ln.streams.deinit(gpa);
        x.ln.wire.deinit(gpa);
        x.s.deinit(gpa);
        Rig.wire.deinit(gpa);
        for ([_]usize{ 1, 0 }) |i| x.r[i].deinit();
        for (x.sv) |fd| _ = std.c.close(fd);
    }

    pub fn on(x: *Chat, rank: usize) void {
        Rig.now = &x.r[rank];
        Log.reset();
    }

    /// The reply reached cache_len, and the lane core keeps its state at `at`.
    pub fn save(x: *Chat, cache_len: usize, at: u32) !void {
        x.s.cache_len = cache_len;
        _ = try lanes.Lanes.snapSaveFn(&x.ln, &x.s, at);
    }

    /// Rank 1 takes what rank 0 sent so far, by its own loop, and stops.
    pub fn follow(x: *Chat) !void {
        var done: [9]u8 = undefined;
        done[0] = 9;
        std.mem.writeInt(u64, done[1..], x.ln.step, .little);
        try x.r[0].m.fan.links[0].?.send(&done);
        x.on(1);
        try lanes.follow(gpa, &x.r[1].m);
    }

    pub fn move(i: usize) api.state.Move {
        return std.mem.bytesToValue(api.state.Move, &Rig.wire.items[i].head);
    }
};
