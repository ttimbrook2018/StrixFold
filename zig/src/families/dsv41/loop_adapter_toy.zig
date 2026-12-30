//! Toy adapter exporter shared by the loop_adapter_host tests.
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

pub const Broken = struct {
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

pub fn shaHex(bytes: []const u8) [64]u8 {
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

pub fn openToy(br: Broken) !host.HostAdapter {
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
