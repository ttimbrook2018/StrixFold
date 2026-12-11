const std = @import("std");
const core = @import("core");
const host = @import("loop_adapter_host.zig");
const ref = host.reference;
const st = core.safetensors;
const Sha256 = std.crypto.hash.sha2.Sha256;
const testing = std.testing;

const toy: host.Dims = .{
    .dim = 32,
    .hc = 2,
    .heads = 4,
    .head_dim = 8,
    .q_rank = 16,
    .o_rank = 8,
    .o_groups = 2,
    .inter = 16,
    .layers = 6,
};

const Extra = enum { none, plain, routed, entry };
const Duplicate = enum { none, json, tensor };
const Config = enum { ok, missing, layers, targets, aliases, experts, duplicate, rank, groups, sha };
const BadSha = enum { none, entry, core, coda };

const Broken = struct {
    format: []const u8 = host.format,
    control: bool = false,
    passes: u32 = 3,
    entry_rank: u32 = 128,
    hidden: u32 = 32,
    hc: u32 = 2,
    lora_rank: u32 = 16,
    scale: f32 = 2.0,
    round: []const u8 = "trainer",
    core: [2]u32 = .{ 2, 4 },
    coda: []const u8 = "[4,5]",
    drop: ?host.Site = null,
    drop_entry: bool = false,
    wide: bool = false,
    a_wide: bool = false,
    bf16: bool = false,
    entry_shape: bool = false,
    entry_dtype: bool = false,
    bad_sha: BadSha = .none,
    manifest_aliases: bool = false,
    extra: Extra = .none,
    duplicate: Duplicate = .none,
    config: Config = .ok,
};

const Tensor = struct {
    name: []const u8,
    shape: []const usize,
    dtype: st.DType = .f32,
};

fn dtypeName(dtype: st.DType) []const u8 {
    return switch (dtype) {
        .f32 => "F32",
        .bf16 => "BF16",
        else => @tagName(dtype),
    };
}

fn appendHeaderTensor(
    header: *std.ArrayList(u8),
    a: std.mem.Allocator,
    first: *bool,
    name: []const u8,
    dtype: st.DType,
    shape: []const usize,
    begin: usize,
    end: usize,
) !void {
    if (!first.*) try header.append(a, ',');
    first.* = false;
    try header.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ name, dtypeName(dtype) });
    for (shape, 0..) |dim, i| try header.print(a, "{s}{d}", .{ if (i > 0) "," else "", dim });
    try header.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ begin, end });
}

fn appendBodyValue(body: *std.ArrayList(u8), a: std.mem.Allocator, dtype: st.DType, value: f32) !void {
    switch (dtype) {
        .f32 => {
            var bytes: [4]u8 = undefined;
            std.mem.writeInt(u32, &bytes, @bitCast(value), .little);
            try body.appendSlice(a, &bytes);
        },
        .bf16 => {
            var bytes: [2]u8 = undefined;
            std.mem.writeInt(u16, &bytes, ref.f32ToBf16(value), .little);
            try body.appendSlice(a, &bytes);
        },
        else => unreachable,
    }
}

fn safetensors(
    a: std.mem.Allocator,
    tensors: []const Tensor,
    salt: f32,
    duplicate_first: bool,
    metadata: bool,
) ![]u8 {
    var header: std.ArrayList(u8) = .empty;
    var body: std.ArrayList(u8) = .empty;
    try header.append(a, '{');
    var first = true;
    if (metadata) {
        try header.appendSlice(a, "\"__metadata__\":{\"format\":\"mlx\"}");
        first = false;
    }
    for (tensors) |tensor| {
        var len: usize = tensor.dtype.size();
        for (tensor.shape) |dim| len *= dim;
        const begin = body.items.len;
        for (0..len / tensor.dtype.size()) |i| {
            try appendBodyValue(&body, a, tensor.dtype, @as(f32, @floatFromInt(i % 97)) * salt);
        }
        try appendHeaderTensor(&header, a, &first, tensor.name, tensor.dtype, tensor.shape, begin, body.items.len);
    }
    if (duplicate_first) {
        const tensor = tensors[0];
        var len: usize = tensor.dtype.size();
        for (tensor.shape) |dim| len *= dim;
        const begin = body.items.len;
        for (0..len / tensor.dtype.size()) |i| {
            try appendBodyValue(&body, a, tensor.dtype, @as(f32, @floatFromInt(i % 97)) * salt);
        }
        try appendHeaderTensor(&header, a, &first, tensor.name, tensor.dtype, tensor.shape, begin, body.items.len);
    }
    try header.append(a, '}');
    var out: std.ArrayList(u8) = .empty;
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, header.items.len, .little);
    try out.appendSlice(a, &len);
    try out.appendSlice(a, header.items);
    try out.appendSlice(a, body.items);
    return out.items;
}

fn addLayerTensors(
    a: std.mem.Allocator,
    list: *std.ArrayList(Tensor),
    layer: usize,
    d: host.Dims,
    br: Broken,
    is_core: bool,
) !void {
    for (host.sites) |site| {
        if (is_core and br.drop == site) continue;
        const shape = host.siteShape(d, site);
        const groups: usize = if (site == .wo_a) d.o_groups else 1;
        for (0..groups) |group| {
            const stem = if (site == .wo_a)
                try std.fmt.allocPrint(a, "attn.linears.wo_a.g{d}", .{group})
            else
                testStem(site);
            const b_shape = if (is_core and br.wide and site == .wkv and layer == 2)
                try a.dupe(usize, &.{ d.lora_rank, shape[1] + 1 })
            else
                try a.dupe(usize, &.{ d.lora_rank, shape[1] });
            const dtype: st.DType = if (is_core and br.bf16 and site == .wkv and layer == 2) .bf16 else .f32;
            const a_shape = if (is_core and br.a_wide and site == .wkv and layer == 2)
                try a.dupe(usize, &.{ shape[0] + 1, d.lora_rank })
            else
                try a.dupe(usize, &.{ shape[0], d.lora_rank });
            try list.append(a, .{
                .name = try std.fmt.allocPrint(a, "blocks.{d}.{s}.lora_a", .{ layer, stem }),
                .shape = a_shape,
            });
            try list.append(a, .{
                .name = try std.fmt.allocPrint(a, "blocks.{d}.{s}.lora_b", .{ layer, stem }),
                .shape = b_shape,
                .dtype = dtype,
            });
        }
    }
}

fn testStem(site: host.Site) []const u8 {
    return switch (site) {
        .wq_a => "attn.linears.wq_a",
        .wkv => "attn.linears.wkv",
        .wq_b => "attn.linears.wq_b",
        .wo_a => "attn.linears.wo_a",
        .wo_b => "attn.linears.wo_b",
        .w1 => "ffn.shared_experts.w1",
        .w3 => "ffn.shared_experts.w3",
        .w2 => "ffn.shared_experts.w2",
    };
}

fn shaHex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

fn writeToy(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, sub: []const u8, br: Broken) !void {
    var entry_list: std.ArrayList(Tensor) = .empty;
    var pass: u32 = 1;
    while (pass < 3) : (pass += 1) {
        for ([_]struct { []const u8, [2]usize }{
            .{ "gs", .{ toy.hc, toy.dim } },
            .{ "gm", .{ toy.hc, toy.dim } },
            .{ "a", .{ 2 * toy.dim, toy.entry_rank } },
            .{ "b", .{ toy.entry_rank, toy.dim } },
        }) |item| {
            if (br.drop_entry and pass == 1 and std.mem.eql(u8, item[0], "gm")) continue;
            const is_a = std.mem.eql(u8, item[0], "a");
            const is_b = std.mem.eql(u8, item[0], "b");
            const shape = if (br.entry_shape and pass == 1 and is_a)
                [2]usize{ 2 * toy.dim, toy.entry_rank + 1 }
            else
                item[1];
            try entry_list.append(a, .{
                .name = try std.fmt.allocPrint(a, "entry.p{d}.{s}", .{ pass, item[0] }),
                .shape = try a.dupe(usize, &shape),
                .dtype = if (br.entry_dtype and pass == 1 and is_b) .bf16 else .f32,
            });
        }
    }
    if (br.extra == .entry) {
        try entry_list.append(a, .{ .name = "entry.p1.extra", .shape = try a.dupe(usize, &.{ 1, 1 }) });
    }
    var core_list: std.ArrayList(Tensor) = .empty;
    for (2..4) |layer| try addLayerTensors(a, &core_list, layer, toy, br, true);
    if (br.extra == .plain) {
        try core_list.append(a, .{ .name = "blocks.2.attn.linears.extra.lora_a", .shape = try a.dupe(usize, &.{ 1, 1 }) });
    } else if (br.extra == .routed) {
        try core_list.append(a, .{ .name = "blocks.2.ffn.experts.0.w1.lora_a", .shape = try a.dupe(usize, &.{ 1, 1 }) });
    }
    var coda_list: std.ArrayList(Tensor) = .empty;
    for (4..6) |layer| try addLayerTensors(a, &coda_list, layer, toy, br, false);
    const entry_bytes = try safetensors(a, entry_list.items, 0.01, false, true);
    const core_bytes = try safetensors(a, core_list.items, 0.02, br.duplicate == .tensor, true);
    const coda_bytes = try safetensors(a, coda_list.items, 0.03, false, false);
    const targets = "[\"shexp_w1\",\"shexp_w2\",\"shexp_w3\",\"wkv\",\"wo_a\",\"wo_b\",\"wq_a\",\"wq_b\"]";
    const manifest_targets = if (br.manifest_aliases)
        "[\"w1\",\"shexp_w2\",\"shexp_w3\",\"wkv\",\"wo_a\",\"wo_b\",\"wq_a\",\"wq_b\"]"
    else
        targets;
    const zero_sha: [64]u8 = @splat('0');
    const entry_sha = if (br.bad_sha == .entry) zero_sha else shaHex(entry_bytes);
    const core_sha = if (br.bad_sha == .core) zero_sha else shaHex(core_bytes);
    const coda_sha = if (br.bad_sha == .coda) zero_sha else shaHex(coda_bytes);
    const dup = if (br.duplicate == .json) "\"format\":\"sushi-dsv41-loop-v1\"," else "";
    const json = try std.fmt.allocPrint(
        a,
        "{{\"format\":\"{s}\",{s}\"core\":[{d},{d}],\"coda\":{s},\"passes\":{d},\"entry_rank\":{d},\"hidden\":{d},\"hc_mult\":{d}," ++
            "\"lora_rank\":{d},\"lora_scale\":{d},\"lora_round\":\"{s}\",\"control\":{s},\"entry_sha256\":\"{s}\"," ++
            "\"adapters\":{{\"core\":{{\"layers\":[2,3],\"adapter_sha256\":\"{s}\",\"targets\":{s}}}," ++
            "\"coda\":{{\"layers\":[4,5],\"adapter_sha256\":\"{s}\",\"targets\":{s}}}}}}}",
        .{
            br.format,    dup,      br.core[0], br.core[1],                          br.coda,    br.passes, br.entry_rank,    br.hidden, br.hc,
            br.lora_rank, br.scale, br.round,   if (br.control) "true" else "false", &entry_sha, &core_sha, manifest_targets, &coda_sha, manifest_targets,
        },
    );
    try dir.createDirPath(io, try std.fs.path.join(a, &.{ sub, "core" }));
    try dir.createDirPath(io, try std.fs.path.join(a, &.{ sub, "coda" }));
    const files = [_][2][]const u8{
        .{ "loop.json", json },
        .{ "entry.safetensors", entry_bytes },
        .{ "core/adapter.safetensors", core_bytes },
        .{ "coda/adapter.safetensors", coda_bytes },
    };
    for (files) |file| {
        try dir.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ sub, file[0] }), .data = file[1] });
    }
    if (br.config == .missing) return;
    const config_targets = switch (br.config) {
        .targets => "[\"shexp_w1\",\"shexp_w2\",\"shexp_w3\",\"wkv\",\"wo_a\",\"wo_b\",\"wq_a\",\"routed_w1\"]",
        .aliases => "[\"w1\",\"shexp_w2\",\"shexp_w3\",\"wkv\",\"wo_a\",\"wo_b\",\"wq_a\",\"wq_b\"]",
        else => targets,
    };
    const config_layers = switch (br.config) {
        .layers => "[2,4]",
        else => "[2,3]",
    };
    const config_groups = if (br.config == .groups) "4" else "2";
    const extra_experts = if (br.config == .experts) ",\"expert_adapter_layers\":[2]" else "";
    const config_rank = switch (br.config) {
        .duplicate => ",\"rank\":16,\"rank\":16",
        .rank => ",\"rank\":8",
        else => "",
    };
    const config_sha = if (br.config == .sha)
        try std.fmt.allocPrint(a, ",\"adapter_sha256\":\"{s}\"", .{&zero_sha})
    else
        "";
    const core_config = try std.fmt.allocPrint(
        a,
        "{{\"adapter_layers\":{s},\"targets\":{s},\"wo_a_groups\":{s}{s}{s}{s}}}",
        .{ config_layers, config_targets, config_groups, extra_experts, config_rank, config_sha },
    );
    const coda_config = try std.fmt.allocPrint(
        a,
        "{{\"adapter_layers\":[4,5],\"targets\":{s},\"wo_a_groups\":2}}",
        .{config_targets},
    );
    try dir.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ sub, "core/adapter_config.json" }), .data = core_config });
    try dir.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ sub, "coda/adapter_config.json" }), .data = coda_config });
}

fn openToy(br: Broken) !host.HostAdapter {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeToy(a, testing.io, tmp.dir, "x", br);
    const cwd = try std.process.currentPathAlloc(testing.io, a);
    const path = try std.fmt.allocPrint(a, "{s}/.zig-cache/tmp/{s}/x", .{ cwd, tmp.sub_path });
    return host.HostAdapter.open(testing.allocator, testing.io, path, toy);
}

test "a toy export loads with exact names, hashes, metadata, and TP2 slices" {
    var h = try openToy(.{});
    defer h.close(testing.io);
    try testing.expectEqual([2]u32{ 2, 4 }, h.meta.core);
    try testing.expectEqual([2]u32{ 4, 6 }, h.meta.codaRange());
    try testing.expectEqual(host.Round.trainer, h.meta.round);
    try testing.expect(h.layers[2] != null and h.layers[5] != null and h.layers[1] == null);
    try testing.expectEqual(host.digestOf(h.json, h.sha), h.digest);
    var s = try h.slice(testing.allocator, 3, .wq_b, 1, 2);
    defer s.free(testing.allocator);
    try testing.expectEqual(@as(usize, 16), s.k);
    try testing.expectEqual(@as(usize, 16), s.n);
    const full_b = h.layers[3].?.pairs[@backingInt(host.Site.wq_b)].b;
    const got: u32 = @bitCast(s.b[16 + 3]);
    try testing.expectEqual(std.mem.readInt(u32, full_b[4 * (32 + 16 + 3) ..][0..4], .little), got);
    var w = try h.slice(testing.allocator, 4, .wo_a, 1, 2);
    defer w.free(testing.allocator);
    try testing.expectEqual(@as(usize, 1), w.groups);
    try testing.expectEqual(@as(usize, 16), w.k);
    try testing.expectEqual(@as(usize, 8), w.n);
    try testing.expectEqual(@as(usize, 1), try w.checkpointGroup(0));
    try testing.expectError(error.LoopNoGroup, w.checkpointGroup(1));
    const wa: u32 = @bitCast(w.a[0]);
    try testing.expectEqual(std.mem.readInt(u32, h.layers[4].?.wo_a[1].a[0..4], .little), wa);
    var w2 = try h.slice(testing.allocator, 4, .w2, 1, 2);
    defer w2.free(testing.allocator);
    try testing.expectEqual(@as(usize, 8), w2.k);
    try testing.expectEqual(@as(usize, 32), w2.n);
    const w2a: u32 = @bitCast(w2.a[0]);
    try testing.expectEqual(std.mem.readInt(u32, h.layers[4].?.pairs[@backingInt(host.Site.w2)].a[4 * 8 * 16 ..][0..4], .little), w2a);
}

test "a second toy export can select oracle rounding" {
    var h = try openToy(.{ .round = "oracle" });
    defer h.close(testing.io);
    try testing.expectEqual(host.Round.oracle, h.meta.round);
}

test "every malformed toy export is refused" {
    try testing.expectError(error.LoopFormat, openToy(.{ .format = "sushi-dsv41-loop-v0" }));
    try testing.expectError(error.LoopControl, openToy(.{ .control = true }));
    try testing.expectError(error.LoopPasses, openToy(.{ .passes = 1 }));
    try testing.expectError(error.LoopPasses, openToy(.{ .passes = 65 }));
    try testing.expectError(error.LoopEntry, openToy(.{ .passes = 4 }));
    try testing.expectError(error.LoopUnexpectedTensor, openToy(.{ .passes = 2 }));
    try testing.expectError(error.LoopShape, openToy(.{ .entry_rank = 64 }));
    try testing.expectError(error.LoopShape, openToy(.{ .hidden = 16 }));
    try testing.expectError(error.LoopShape, openToy(.{ .hc = 4 }));
    try testing.expectError(error.LoopShape, openToy(.{ .lora_rank = 8 }));
    try testing.expectError(error.LoopScale, openToy(.{ .scale = 3.0 }));
    try testing.expectError(error.LoopRound, openToy(.{ .round = "bogus" }));
    try testing.expectError(error.LoopCoreShape, openToy(.{ .core = .{ 0, 4 } }));
    try testing.expectError(error.LoopCoreShape, openToy(.{ .core = .{ 1, 4 } }));
    try testing.expectError(error.LoopCoreShape, openToy(.{ .coda = "[4,6]" }));
    try testing.expectError(error.LoopCoreShape, openToy(.{ .coda = "[]" }));
    try testing.expectError(error.LoopTarget, openToy(.{ .manifest_aliases = true }));
    try testing.expectError(error.LoopEntry, openToy(.{ .drop_entry = true }));
    try testing.expectError(error.LoopShape, openToy(.{ .entry_shape = true }));
    try testing.expectError(error.LoopShape, openToy(.{ .entry_dtype = true }));
    try testing.expectError(error.LoopTarget, openToy(.{ .drop = .wkv }));
    try testing.expectError(error.LoopTarget, openToy(.{ .drop = .wo_a }));
    try testing.expectError(error.LoopShape, openToy(.{ .wide = true }));
    try testing.expectError(error.LoopShape, openToy(.{ .a_wide = true }));
    try testing.expectError(error.LoopShape, openToy(.{ .bf16 = true }));
    try testing.expectError(error.LoopSha, openToy(.{ .bad_sha = .entry }));
    try testing.expectError(error.LoopSha, openToy(.{ .bad_sha = .core }));
    try testing.expectError(error.LoopSha, openToy(.{ .bad_sha = .coda }));
    try testing.expectError(error.LoopJson, openToy(.{ .duplicate = .json }));
    try testing.expectError(error.LoopDuplicateTensor, openToy(.{ .duplicate = .tensor }));
    try testing.expectError(error.LoopUnexpectedTensor, openToy(.{ .extra = .plain }));
    try testing.expectError(error.LoopRoutedExpert, openToy(.{ .extra = .routed }));
    try testing.expectError(error.LoopUnexpectedTensor, openToy(.{ .extra = .entry }));
    try testing.expectError(error.LoopIncompleteAdapter, openToy(.{ .config = .missing }));
    try testing.expectError(error.LoopCoreShape, openToy(.{ .config = .layers }));
    try testing.expectError(error.LoopRoutedExpert, openToy(.{ .config = .targets }));
    try testing.expectError(error.LoopTarget, openToy(.{ .config = .aliases }));
    try testing.expectError(error.LoopRoutedExpert, openToy(.{ .config = .experts }));
    try testing.expectError(error.LoopJson, openToy(.{ .config = .duplicate }));
    try testing.expectError(error.LoopShape, openToy(.{ .config = .rank }));
    try testing.expectError(error.LoopShape, openToy(.{ .config = .groups }));
    try testing.expectError(error.LoopSha, openToy(.{ .config = .sha }));
}

fn fixturePath(arena: std.mem.Allocator, name: []const u8) ![]const u8 {
    const dir = if (std.c.getenv("TF_DS_LOOP_TEST_FIXTURES")) |value| std.mem.span(value) else "../../r5a-loop-port/fixtures/kalibrated-loop";
    return std.fmt.allocPrint(arena, "{s}/{s}", .{ dir, name });
}

const Fixture = struct {
    file: st.File,
    arena: std.heap.ArenaAllocator,

    fn open(gpa: std.mem.Allocator, io: std.Io, name: []const u8) !Fixture {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const base = try fixturePath(arena.allocator(), name);
        const path = try std.fmt.allocPrint(arena.allocator(), "{s}_case.safetensors", .{base});
        const file = try st.File.open(gpa, io, path);
        return .{ .file = file, .arena = arena };
    }

    fn close(f: *Fixture, io: std.Io) void {
        f.file.close(io);
        f.arena.deinit();
    }

    fn tensor(f: *const Fixture, name: []const u8) !st.Tensor {
        return f.file.get(name) orelse error.FixtureMissing;
    }

    fn f32s(f: *Fixture, name: []const u8) ![]f32 {
        const t = try f.tensor(name);
        if (t.dtype != .f32) return error.FixtureDType;
        const out = try f.arena.allocator().alloc(f32, t.bytes.len / 4);
        for (out, 0..) |*value, i| value.* = @bitCast(std.mem.readInt(u32, t.bytes[4 * i ..][0..4], .little));
        return out;
    }

    fn bf16s(f: *Fixture, name: []const u8) ![]u16 {
        const t = try f.tensor(name);
        if (t.dtype != .bf16) return error.FixtureDType;
        const out = try f.arena.allocator().alloc(u16, t.bytes.len / 2);
        for (out, 0..) |*value, i| value.* = std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little);
        return out;
    }

    fn dim(f: *const Fixture, name: []const u8, i: usize) !usize {
        return (try f.tensor(name)).dim(i);
    }
};

fn openFixture(gpa: std.mem.Allocator, name: []const u8) !Fixture {
    return Fixture.open(gpa, testing.io, name) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => err,
    };
}

test "independent entry fixtures preserve serial reductions" {
    const gpa = testing.allocator;
    var f = try openFixture(gpa, "entry");
    defer f.close(testing.io);
    const rows = try f.dim("anchor", 0);
    const hc = try f.dim("anchor", 1);
    const d = try f.dim("anchor", 2);
    const rank = try f.dim("a", 1);
    const nrows = rows * hc;
    const anchor = try f.bf16s("anchor");
    const s = try f.bf16s("s");
    const a = try f.f32s("a");
    const b = try f.f32s("b");
    const gs = try f.f32s("gs");
    const gm = try f.f32s("gm");
    const mid = try gpa.alloc(f32, nrows * rank);
    defer gpa.free(mid);
    const stat = try gpa.alloc(f32, nrows * 4);
    defer gpa.free(stat);
    try ref.entryMid(gpa, anchor, s, a, mid, stat, nrows, d, rank);
    try testing.expect(ref.normRel(stat, try f.f32s("stat")) <= 1.5e-6);
    try testing.expect(ref.normRel(mid, try f.f32s("mid")) <= 1.5e-6);
    const out = try gpa.alloc(u16, nrows * d);
    defer gpa.free(out);
    ref.entryOut(anchor, s, stat, mid, b, gs, gm, out, rows, hc, d, rank);
    try testing.expect(ref.maxUlps(out, try f.bf16s("out")) <= 1);
    const applied = try gpa.alloc(u16, nrows * d);
    defer gpa.free(applied);
    try ref.entryApply(gpa, anchor, s, gs, gm, a, b, applied, rows, hc, d, rank);
    try testing.expectEqualSlices(u16, out, applied);
}

test "independent LoRA fixtures preserve serial order and oracle rounding" {
    const gpa = testing.allocator;
    var f = try openFixture(gpa, "lora");
    defer f.close(testing.io);
    const rows = try f.dim("x", 0);
    const k = try f.dim("x", 1);
    const n1 = try f.dim("b1", 1);
    const n2 = try f.dim("b2", 1);
    const rank = try f.dim("b1", 0);
    const x = try f.bf16s("x");
    const a1 = try f.f32s("a1");
    const a2 = try f.f32s("a2");
    const packed_a = try gpa.alloc(f32, k * 32);
    defer gpa.free(packed_a);
    ref.packPair(a1, a2, packed_a, k);
    const t = try gpa.alloc(f32, rows * 32);
    defer gpa.free(t);
    ref.loraA(.{ .bf16 = x }, k, packed_a, k, 32, t, rows, 1, 0, 0);
    try testing.expect(ref.normRel(t, try f.f32s("t")) <= 5e-7);
    const o1 = try f.bf16s("base1");
    ref.loraB(t, 32, try f.f32s("b1"), 16, n1, 2.0, .{ .bf16 = o1 }, n1, rows, 1, 0, 0, 0, .oracle);
    try testing.expectEqualSlices(u16, try f.bf16s("out1"), o1);
    const o2 = try f.bf16s("base2");
    ref.loraB(t[16..], 32, try f.f32s("b2"), 16, n2, 2.0, .{ .bf16 = o2 }, n2, rows, 1, 0, 0, 0, .oracle);
    try testing.expect(ref.maxUlps(o2, try f.bf16s("out2")) <= 1);
    const t16 = try gpa.alloc(f32, rows * rank);
    defer gpa.free(t16);
    ref.loraA(.{ .bf16 = x }, k, a1, k, rank, t16, rows, 1, 0, 0);
    const of = try f.f32s("basef");
    ref.loraB(t16, rank, try f.f32s("b1"), rank, n1, 2.0, .{ .f32 = of }, n1, rows, 1, 0, 0, 0, .oracle);
    try testing.expect(ref.normRel(of, try f.f32s("outf")) <= 2.5e-7);
    ref.loraA(.{ .f32 = try f.f32s("xf") }, k, a1, k, rank, t16, rows, 1, 0, 0);
    const off = try f.f32s("basef");
    ref.loraB(t16, rank, try f.f32s("b1"), rank, n1, 2.0, .{ .f32 = off }, n1, rows, 1, 0, 0, 0, .oracle);
    try testing.expect(ref.normRel(off, try f.f32s("outff")) <= 2.5e-7);
}

test "independent grouped wo_a and SwiGLU fixtures match exactly" {
    const gpa = testing.allocator;
    var wa = try openFixture(gpa, "wo_a");
    defer wa.close(testing.io);
    const rows = try wa.dim("x", 0);
    const groups = try wa.dim("x", 1);
    const gin = try wa.dim("x", 2);
    const gout = try wa.dim("b", 2);
    const tmp = try gpa.alloc(f32, groups * rows * 16);
    defer gpa.free(tmp);
    ref.loraA(.{ .bf16 = try wa.bf16s("x") }, groups * gin, try wa.f32s("a"), gin, 16, tmp, rows, groups, gin, gin * 16);
    const out = try wa.bf16s("base");
    ref.loraB(tmp, 16, try wa.f32s("b"), 16, gout, 2.0, .{ .bf16 = out }, groups * gout, rows, groups, rows * 16, 16 * gout, gout, .oracle);
    try testing.expectEqualSlices(u16, try wa.bf16s("out"), out);
    var sf = try openFixture(gpa, "swiglu");
    defer sf.close(testing.io);
    const g = try sf.bf16s("g");
    const hh = try gpa.alloc(u16, g.len);
    defer gpa.free(hh);
    ref.swiglu(g, try sf.bf16s("u"), hh, 10.0);
    try testing.expectEqualSlices(u16, try sf.bf16s("hh"), hh);
}

fn realAdapterDir() []const u8 {
    if (std.c.getenv("TF_DS_LOOP_TEST_ADAPTER")) |value| return std.mem.span(value);
    return "../../../models/tf-port/Looped-DeepSeek-V4.1-Flash/checkpoints/r5a-000300";
}

test "pinned adapter opens and TP2 slices equal slices.json" {
    const gpa = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const want_path = fixturePath(a, "slices.json") catch return error.SkipZigTest;
    const want_bytes = std.Io.Dir.cwd().readFileAlloc(io, want_path, a, .limited(1 << 22)) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    var h = host.HostAdapter.open(gpa, io, realAdapterDir(), .{}) catch |err| switch (err) {
        error.LoopNoAdapter, error.LoopIncompleteAdapter, error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer h.close(io);
    const want = try std.json.parseFromSliceLeaky(std.json.Value, a, want_bytes, .{});
    const files = want.object.get("files").?.object;
    try testing.expectEqualStrings(files.get("entry").?.string, &h.sha[0]);
    try testing.expectEqualStrings(files.get("core").?.string, &h.sha[1]);
    try testing.expectEqualStrings(files.get("coda").?.string, &h.sha[2]);
    try testing.expectEqual(try std.fmt.parseInt(u64, want.object.get("digest").?.string, 16), h.digest);
    const entry = want.object.get("entry_p1").?.object;
    for ([_][]const u8{ "gs", "gm", "a", "b" }, h.entry) |name, bytes| {
        try testing.expectEqualStrings(entry.get(name).?.string, &shaHex(bytes));
    }
    var checked: usize = 0;
    var layer_it = want.object.get("layers").?.object.iterator();
    while (layer_it.next()) |layer_entry| {
        const layer = try std.fmt.parseInt(usize, layer_entry.key_ptr.*, 10);
        for (0..2) |rank| {
            const rank_text = try std.fmt.allocPrint(a, "{d}", .{rank});
            const per_rank = layer_entry.value_ptr.object.get(rank_text).?.object;
            for (host.sites) |site| {
                var slice = try h.slice(gpa, layer, site, rank, 2);
                defer slice.free(gpa);
                const a_key = try std.fmt.allocPrint(a, "{t}.A", .{site});
                const b_key = try std.fmt.allocPrint(a, "{t}.B", .{site});
                try testing.expectEqualStrings(per_rank.get(a_key).?.string, &shaHex(std.mem.sliceAsBytes(slice.a)));
                try testing.expectEqualStrings(per_rank.get(b_key).?.string, &shaHex(std.mem.sliceAsBytes(slice.b)));
                checked += 2;
            }
        }
    }
    try testing.expectEqual(@as(usize, 512), checked);
}

test "all host and reference declarations compile" {
    testing.refAllDecls(host);
    testing.refAllDecls(ref);
    testing.refAllDecls(Fixture);
}
