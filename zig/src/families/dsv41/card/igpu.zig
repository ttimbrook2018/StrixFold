//! The iGPU's side of a card round, on either rank: its launches on the engine's stream (kernels in card.hip).
const std = @import("std");
const gpu = @import("gpu");
const prompt = @import("../prompt.zig");
const round = @import("../round.zig");
const exl3_experts = @import("../exl3_experts.zig");
const api = @import("api.zig");
const slab = @import("slab.zig");
const Kernels = api.igpu.Kernels;

// ONE STREAM: B's take starts after A's give, so both groups share one scratch and one x, pick, wts and out.

// WAITS: what ends a wait comes from the card or a link thread, never from work behind the round on this stream.

comptime {
    api.same(@This(), api.igpu);
}

/// The kernels' parameter lists, in card.hip's order.
pub const params = struct {
    pub const Take = extern struct { slab: u64, group: u32, step: u32, x: u64, pick: u64, wts: u64 };
    pub const Give = extern struct { slab: u64, group: u32, step: u32, own: u64 };
    pub const Tail = extern struct { slab: u64, group: u32, taps: u64, tok: u64, cand: u64, logits: u64 };
};

/// card.hip's kernels from the kit, their parameters checked against the code object's.
pub fn load(kit: *const gpu.Kit) !Kernels {
    return .{
        .take = (try gpu.Kernel("card.take", params.Take).bind(kit, &.{})).f,
        .give = (try gpu.Kernel("card.give", params.Give).bind(kit, &.{})).f,
        .give1 = (try gpu.Kernel("card.give1", params.Give).bind(kit, &.{})).f,
        .tail = (try gpu.Kernel("card.tail", params.Tail).bind(kit, &.{})).f,
    };
}

/// A block a row of the group.
fn launch(e: *const prompt.Engine, f: gpu.Function, rows: usize, p: anytype) !void {
    var a: gpu.Args = .{};
    inline for (@typeInfo(@TypeOf(p)).@"struct".field_names) |name| a.add(@field(p, name));
    try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, e.s, &a);
}

/// api.igpu.queue. An error leaves a round half queued: the caller raises the host's fault, which ends every wait.
pub fn queue(k: *const Kernels, hip: u64, e: *const prompt.Engine, rd: *round.Round, ch: *const prompt.Chunk, d: *const api.Desc) anyerror!void {
    const c = e.c;
    var xsd = ch.xsd;
    xsd.slots = slab.slots;
    xsd.split_rows = e.experts_split.layers;
    const loop = d.loop != 0;
    const steps: usize = if (loop) slab.max_steps else slab.layers;
    for (0..steps) |si| for (0..d.groups) |g| {
        const n = d.group(g).n;
        const lay = e.w.layers[slab.stepLayer(si, loop)];
        const at: struct { u32, u32 } = .{ @intCast(g), @intCast(si) };
        try launch(e, k.take, n, params.Take{ .slab = hip, .group = at[0], .step = at[1], .x = rd.x, .pick = rd.pick, .wts = rd.mw });
        try exl3_experts.decode(e.ex, e.s, lay.experts, xsd, rd.x, c.hidden, rd.pick, rd.mw, rd.pm, n, c.swiglu_limit);
        try launch(e, if (e.comm.rank == 0) k.give else k.give1, n, params.Give{ .slab = hip, .group = at[0], .step = at[1], .own = rd.pm });
    };
    for (0..d.groups) |g| try launch(e, k.tail, d.group(g).n, params.Tail{ .slab = hip, .group = @intCast(g), .taps = rd.taps, .tok = rd.amax, .cand = rd.hcr, .logits = rd.logits });
}

// ---- tests: the launch list on a fake HIP runtime (no GPU work) ----

const t = std.testing;

const Fake = struct {
    const Launch = struct { f: usize, grid: u32, block: u32, args: gpu.Args };
    var got: std.ArrayList(Launch) = .empty;
    /// The launch number that fails (null: none).
    var fail_at: ?usize = null;

    fn before(f: gpu.Function, cfg: gpu.Config, a: *const gpu.Args) gpu.Error!void {
        if (fail_at) |n| if (got.items.len == n) return error.Invalid;
        got.append(t.allocator, .{ .f = @intFromPtr(f.handle), .grid = @intCast(cfg.grid.x), .block = @intCast(cfg.block.x), .args = a.* }) catch @panic("test memory");
    }

    fn arg(l: *const Launch, comptime T: type, i: usize) T {
        std.debug.assert(l.args.sizes[i] == @sizeOf(T));
        return std.mem.bytesToValue(T, l.args.storage[l.args.offsets[i]..][0..@sizeOf(T)]);
    }

    fn params(l: *const Launch, comptime P: type) !P {
        var p: P = undefined;
        try t.expectEqual(@typeInfo(P).@"struct".field_names.len, l.args.count);
        inline for (@typeInfo(P).@"struct".field_names, 0..) |name, i| @field(p, name) = arg(l, @FieldType(P, name), i);
        return p;
    }
};

const Rig = struct {
    f: exl3_experts.FakeDecode,
    log: @import("../tri.zig").Log,
    c: @import("../config.zig").Config,
    e: prompt.Engine,
    layers: [slab.layers]@import("../weights.zig").Layer,
    w: @import("../weights.zig").Weights,
    ch: prompt.Chunk,
    rd: round.Round,
    k: Kernels,

    fn init(r: *Rig) void {
        r.f.init();
        gpu.launch.before = Fake.before;
        Fake.got = .empty;
        Fake.fail_at = null;
        r.log = .{ .gpa = t.allocator };
        r.c.hidden = slab.hidden;
        r.c.swiglu_limit = 10;
        r.f.engine(&r.e, &r.c, &r.log);
        r.e.experts_split = .{ .layers = 12 };
        for (&r.layers, 0..) |*l, i| {
            l.* = .{ .idx = @intCast(i), .ratio = 1, .experts = exl3_experts.FakeDecode.table };
            l.experts.suh_g = 0x7000 + i; // tells the layers' tables apart
        }
        r.w.layers = &r.layers;
        r.e.w = &r.w;
        r.ch.xsd = exl3_experts.FakeDecode.scratch;
        inline for (.{ "x", "pick", "mw", "pm", "taps", "amax", "hcr", "logits" }, 1..) |name, i| @field(r.rd, name) = i << 24;
        const fun = struct {
            fn at(d: *gpu.Driver, h: usize) gpu.Function {
                return .{ .d = d, .handle = @ptrFromInt(h) };
            }
        }.at;
        r.k = .{ .take = fun(&r.f.driver, 0x100), .give = fun(&r.f.driver, 0x200), .give1 = fun(&r.f.driver, 0x300), .tail = fun(&r.f.driver, 0x400) };
    }

    fn deinit(r: *Rig) void {
        Fake.got.deinit(t.allocator);
        r.log.deinit();
        r.f.deinit();
    }
};

fn descOf(rows: usize) api.Desc {
    const s = slab.split(rows);
    return .{ .epoch = 7, .rows = @intCast(rows), .groups = s.groups, .start = s.start, .count = s.count, .head = 1, .streams = 1, .bucket = 1024 };
}

test "a card round's launches at 1 to 16 rows on both ranks: order, grids and arguments" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    _ = &load; // (compiled here; the parameters meet the code object's when a kit is opened)
    var r: Rig = undefined;
    r.init();
    defer r.deinit();
    const base: u64 = 0xabc0000;
    for ([_]u32{ 0, 1 }) |rank| for (1..slab.max_rows + 1) |rows| {
        r.f.comm.rank = rank;
        Fake.got.clearRetainingCapacity();
        const d = descOf(rows);
        try queue(&r.k, base, &r.e, &r.rd, &r.ch, &d);
        const got = Fake.got.items;
        try t.expectEqual(if (rows == 1) @as(usize, 161) else 322, got.len);
        var i: usize = 0;
        for (0..slab.layers) |l| for (0..d.groups) |g| {
            const n = d.count[g];
            for (got[i..][0..4], [_]usize{ 0x100, 0x10, 0x40, if (rank == 0) 0x200 else 0x300 }) |x, f| try t.expectEqual(f, x.f);
            try t.expectEqual(params.Take{ .slab = base, .group = @intCast(g), .step = @intCast(l), .x = r.rd.x, .pick = r.rd.pick, .wts = r.rd.mw }, try Fake.params(&got[i], params.Take));
            try t.expectEqual(params.Give{ .slab = base, .group = @intCast(g), .step = @intCast(l), .own = r.rd.pm }, try Fake.params(&got[i + 3], params.Give));
            try t.expect(got[i].grid == n and got[i].block == 256 and got[i + 3].grid == n and got[i + 3].block == 256);
            // decode_prep: x, its stride, pick, this layer's table; slots 6 (argument 8) and the group's rows (10)
            const prep = &got[i + 1];
            try t.expect(Fake.arg(prep, u64, 0) == r.rd.x and Fake.arg(prep, c_int, 1) == slab.hidden and Fake.arg(prep, u64, 2) == r.rd.pick and Fake.arg(prep, u64, 3) == 0x7000 + l);
            try t.expect(Fake.arg(prep, c_int, 8) == slab.slots and Fake.arg(prep, c_int, 10) == n);
            try t.expect(Fake.arg(prep, u64, 15) == r.rd.mw and Fake.arg(prep, u64, 18) == r.rd.pm);
            i += 4;
        };
        for (0..d.groups) |g| {
            try t.expect(got[i].f == 0x400 and got[i].grid == d.count[g] and got[i].block == 256);
            try t.expectEqual(params.Tail{ .slab = base, .group = @intCast(g), .taps = r.rd.taps, .tok = r.rd.amax, .cand = r.rd.hcr, .logits = r.rd.logits }, try Fake.params(&got[i], params.Tail));
            i += 1;
        }
        try t.expectEqual(got.len, i);
    };
}

test "a launch that fails ends queue with its error" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var r: Rig = undefined;
    r.init();
    defer r.deinit();
    r.f.comm.rank = 0;
    const d = descOf(3);
    for ([_]usize{ 0, 1, 3, 321 }) |n| {
        Fake.got.clearRetainingCapacity();
        Fake.fail_at = n;
        try t.expectError(error.Invalid, queue(&r.k, 0x1000, &r.e, &r.rd, &r.ch, &d));
        try t.expectEqual(n, Fake.got.items.len);
    }
}
