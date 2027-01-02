const std = @import("std");
const core = @import("core");
const st = core.safetensors;
const Sha256 = std.crypto.hash.sha2.Sha256;
const adapter_json = @import("loop_adapter_json.zig");

pub const reference = @import("loop_reference.zig");
pub const Round = reference.Round;

pub const format = "sushi-dsv41-loop-v1";
pub const max_core = 16;
pub const max_layers = 64;
pub const max_passes = 64;

pub const target_names = [8][]const u8{
    "shexp_w1", "shexp_w2", "shexp_w3", "wkv", "wo_a", "wo_b", "wq_a", "wq_b",
};

pub const Dims = struct {
    dim: usize = 5120,
    hc: usize = 4,
    heads: usize = 64,
    head_dim: usize = 512,
    q_rank: usize = 1280,
    o_rank: usize = 1024,
    o_groups: usize = 8,
    inter: usize = 2304,
    experts: usize = 384,
    layers: usize = 40,
    lora_rank: usize = 16,
    entry_rank: usize = 128,
    lora_scale: f32 = 2.0,

    pub fn groupIn(self: Dims) usize {
        return self.heads / self.o_groups * self.head_dim;
    }
};

pub const Site = enum(u3) { wq_a, wkv, wq_b, wo_a, wo_b, w1, w3, w2 };
pub const sites = [_]Site{ .wq_a, .wkv, .wq_b, .wo_a, .wo_b, .w1, .w3, .w2 };

pub fn siteShape(d: Dims, site: Site) [2]usize {
    return switch (site) {
        .wq_a => .{ d.dim, d.q_rank },
        .wkv => .{ d.dim, d.head_dim },
        .wq_b => .{ d.q_rank, d.heads * d.head_dim },
        .wo_a => .{ d.groupIn(), d.o_rank },
        .wo_b => .{ d.o_groups * d.o_rank, d.dim },
        .w1, .w3 => .{ d.dim, d.inter },
        .w2 => .{ d.inter, d.dim },
    };
}

fn targetSite(name: []const u8) ?Site {
    const names = .{
        .{ "wq_a", Site.wq_a },
        .{ "wq_b", Site.wq_b },
        .{ "wkv", Site.wkv },
        .{ "wo_a", Site.wo_a },
        .{ "wo_b", Site.wo_b },
        .{ "shexp_w1", Site.w1 },
        .{ "shexp_w3", Site.w3 },
        .{ "shexp_w2", Site.w2 },
    };
    inline for (names) |entry| {
        if (std.mem.eql(u8, name, entry[0])) return entry[1];
    }
    return null;
}

fn routedName(name: []const u8) bool {
    return std.mem.indexOf(u8, name, "routed") != null or
        std.mem.indexOf(u8, name, ".experts.") != null or
        std.mem.indexOf(u8, name, "expert_adapter") != null;
}

fn checkTargetSet(targets: []const []const u8) !void {
    if (targets.len != target_names.len) return error.LoopTarget;
    var seen: [target_names.len]bool = @splat(false);
    for (targets) |name| {
        const site = targetSite(name) orelse return if (routedName(name)) error.LoopRoutedExpert else error.LoopTarget;
        const idx = @backingInt(site);
        if (seen[idx]) return error.LoopTarget;
        seen[idx] = true;
    }
    for (seen) |present| {
        if (!present) return error.LoopTarget;
    }
}

pub const Part = struct {
    layers: []const u32 = &.{},
    sha: []const u8 = "",
    targets: []const []const u8 = &.{},
};

pub const Meta = struct {
    core: [2]u32,
    coda: []const u32,
    passes: u32,
    entry_rank: u32,
    hidden: u32,
    hc: u32,
    lora_rank: u32,
    scale: f32,
    round: Round,
    control: bool,
    entry_sha: []const u8,
    core_part: Part,
    coda_part: Part,
    router_sha: ?[]const u8 = null,
    router_layers: []const u32 = &.{},

    pub fn parse(arena: std.mem.Allocator, bytes: []const u8) !Meta {
        const value = std.json.parseFromSliceLeaky(std.json.Value, arena, bytes, .{}) catch return error.LoopJson;
        if (value != .object) return error.LoopJson;
        const obj = value.object;
        if (!std.mem.eql(u8, try adapter_json.jsonString(obj, "format"), format)) return error.LoopFormat;
        const core_range = try adapter_json.jsonU32s(arena, obj.get("core") orelse return error.LoopJson);
        if (core_range.len != 2) return error.LoopJson;
        const round_name = if (obj.get("lora_round")) |v| switch (v) {
            .string => |s| s,
            else => return error.LoopJson,
        } else "oracle";
        const round: Round = if (std.mem.eql(u8, round_name, "trainer"))
            .trainer
        else if (std.mem.eql(u8, round_name, "oracle"))
            .oracle
        else
            return error.LoopRound;
        const adapters = obj.get("adapters") orelse return error.LoopJson;
        if (adapters != .object) return error.LoopJson;
        return .{
            .core = .{ core_range[0], core_range[1] },
            .coda = try adapter_json.jsonU32s(arena, obj.get("coda") orelse return error.LoopJson),
            .passes = try adapter_json.jsonU32(obj, "passes"),
            .entry_rank = try adapter_json.jsonU32(obj, "entry_rank"),
            .hidden = try adapter_json.jsonU32(obj, "hidden"),
            .hc = try adapter_json.jsonU32(obj, "hc_mult"),
            .lora_rank = try adapter_json.jsonU32(obj, "lora_rank"),
            .scale = @floatCast(try adapter_json.jsonNumber(obj, "lora_scale")),
            .round = round,
            .control = if (obj.get("control")) |v| switch (v) {
                .bool => |b| b,
                else => return error.LoopJson,
            } else false,
            .entry_sha = try adapter_json.jsonSha(obj, "entry_sha256"),
            .core_part = try parsePart(arena, adapters.object, "core"),
            .coda_part = try parsePart(arena, adapters.object, "coda"),
            .router_sha = if (obj.get("router_sha256")) |_| try adapter_json.jsonSha(obj, "router_sha256") else null,
            .router_layers = if (obj.get("router_layers")) |rl| try adapter_json.jsonU32s(arena, rl) else if (obj.get("router_sha256") != null) blk: {
                const cs_ = core_range[0];
                const ce_ = core_range[1];
                if (ce_ <= cs_) break :blk &.{};
                const out = try arena.alloc(u32, ce_ - cs_);
                for (out, 0..) |*dst, idx| dst.* = cs_ + @as(u32, @intCast(idx));
                break :blk out;
            } else &.{},
        };
    }

    pub fn check(self: *const Meta, d: Dims) !void {
        if (self.control) return error.LoopControl;
        if (d.layers > max_layers or d.o_groups == 0 or d.o_groups > 16 or d.heads % d.o_groups != 0) return error.LoopShape;
        if (self.hidden != d.dim or self.hc != d.hc or self.lora_rank != d.lora_rank or self.entry_rank != d.entry_rank) return error.LoopShape;
        if (self.scale != d.lora_scale or !std.math.isFinite(self.scale)) return error.LoopScale;
        if (self.passes < 2 or self.passes > max_passes) return error.LoopPasses;
        const cs = self.core[0];
        const ce = self.core[1];
        if (!(0 < cs and cs < ce and ce <= d.layers) or ce - cs > max_core) return error.LoopCoreShape;
        if (self.coda.len == 0 or self.coda.len > max_layers) return error.LoopCoreShape;
        for (self.coda, 0..) |layer, i| {
            if (@as(u64, layer) != @as(u64, ce) + i or layer >= d.layers) return error.LoopCoreShape;
        }
        if (!sameLayers(self.core_part.layers, cs, ce)) return error.LoopCoreShape;
        if (!sameLayers(self.coda_part.layers, ce, ce + self.coda.len)) return error.LoopCoreShape;
        try checkTargetSet(self.core_part.targets);
        try checkTargetSet(self.coda_part.targets);
        if (self.router_sha != null) {
            if (d.experts == 0 or self.router_layers.len == 0 or self.router_layers.len > max_layers) return error.LoopCoreShape;
            const coda_end = ce + @as(u32, @intCast(self.coda.len));
            for (self.router_layers, 0..) |layer, i| {
                if (layer < cs or layer >= coda_end) return error.LoopCoreShape;
                if (i > 0 and layer <= self.router_layers[i - 1]) return error.LoopCoreShape;
            }
        } else if (self.router_layers.len != 0) return error.LoopJson;
    }

    pub fn codaRange(self: *const Meta) [2]u32 {
        return .{ self.core[1], self.core[1] + @as(u32, @intCast(self.coda.len)) };
    }
};

fn sameLayers(layers: []const u32, lo: usize, hi: usize) bool {
    if (layers.len != hi - lo) return false;
    for (layers, 0..) |layer, i| {
        if (layer != lo + i) return false;
    }
    return true;
}

fn parsePart(arena: std.mem.Allocator, adapters: std.json.ObjectMap, name: []const u8) !Part {
    const value = adapters.get(name) orelse return error.LoopJson;
    if (value != .object) return error.LoopJson;
    const obj = value.object;
    const targets_value = obj.get("targets") orelse return error.LoopJson;
    if (targets_value != .array) return error.LoopJson;
    const targets = try arena.alloc([]const u8, targets_value.array.items.len);
    for (targets_value.array.items, targets) |item, *out| {
        out.* = if (item == .string) item.string else return error.LoopJson;
    }
    return .{
        .layers = try adapter_json.jsonU32s(arena, obj.get("layers") orelse return error.LoopJson),
        .sha = try adapter_json.jsonSha(obj, "adapter_sha256"),
        .targets = targets,
    };
}


fn readPath(io: std.Io, arena: std.mem.Allocator, dir: []const u8, sub: []const u8, limit: usize) ![]u8 {
    const path = try std.fs.path.join(arena, &.{ dir, sub });
    return std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(limit));
}

fn hexSha(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

pub fn digestOf(json: []const u8, sha: [3][64]u8) u64 {
    var hasher = Sha256.init(.{});
    hasher.update(json);
    for (sha) |value| hasher.update(&value);
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return std.mem.readInt(u64, digest[0..8], .little);
}

pub fn digestOfWithRouter(json: []const u8, sha: [3][64]u8, router_sha: ?[64]u8) u64 {
    const rs = router_sha orelse return digestOf(json, sha);
    var hasher = Sha256.init(.{});
    hasher.update(json);
    for (sha) |value| hasher.update(&value);
    hasher.update(&rs);
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return std.mem.readInt(u64, digest[0..8], .little);
}

pub const HostRouter = struct {
    weight_delta: []const u8, // f32 [experts, dim]
    bias_delta: []const u8, // f32 [experts]
};

/// Fold an optional pass-1 router FP32 delta into the base FP16 router weight and FP32 bias.
/// Zero deltas preserve the exact base bit pattern (including -0.0).
pub fn foldRouter(base_w_f16: []const u8, base_b_f32: []const u8, router: HostRouter, out_w_f16: []u8, out_b_f32: []u8) void {
    const nw = base_w_f16.len / 2;
    std.debug.assert(out_w_f16.len == base_w_f16.len and router.weight_delta.len == nw * 4);
    for (0..nw) |i| {
        const d: f32 = @bitCast(std.mem.readInt(u32, router.weight_delta[4 * i ..][0..4], .little));
        if (d == 0.0) {
            out_w_f16[2 * i] = base_w_f16[2 * i];
            out_w_f16[2 * i + 1] = base_w_f16[2 * i + 1];
        } else {
            const h: f16 = @bitCast(std.mem.readInt(u16, base_w_f16[2 * i ..][0..2], .little));
            const sum: f16 = @floatCast(@as(f32, @floatCast(h)) + d);
            std.mem.writeInt(u16, out_w_f16[2 * i ..][0..2], @bitCast(sum), .little);
        }
    }
    const nb = base_b_f32.len / 4;
    std.debug.assert(out_b_f32.len == base_b_f32.len and router.bias_delta.len == nb * 4);
    for (0..nb) |i| {
        const d: f32 = @bitCast(std.mem.readInt(u32, router.bias_delta[4 * i ..][0..4], .little));
        if (d == 0.0) {
            @memcpy(out_b_f32[4 * i ..][0..4], base_b_f32[4 * i ..][0..4]);
        } else {
            const b: f32 = @bitCast(std.mem.readInt(u32, base_b_f32[4 * i ..][0..4], .little));
            std.mem.writeInt(u32, out_b_f32[4 * i ..][0..4], @bitCast(b + d), .little);
        }
    }
}

pub const HostPair = struct {
    a: []const u8,
    b: []const u8,
};

pub const HostLayer = struct {
    pairs: [8]HostPair = undefined,
    wo_a: [16]HostPair = undefined,
};

pub const Slice = struct {
    a: []f32,
    b: []f32,
    groups: usize,
    k: usize,
    n: usize,
    group0: usize = 0,

    pub fn free(self: *Slice, gpa: std.mem.Allocator) void {
        gpa.free(self.a);
        gpa.free(self.b);
        self.* = undefined;
    }

    pub fn checkpointGroup(self: *const Slice, local: usize) !usize {
        if (local >= self.groups) return error.LoopNoGroup;
        return self.group0 + local;
    }
};

pub const HostAdapter = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    meta: Meta,
    json: []const u8,
    files: [3]st.File,
    sha: [3][64]u8,
    digest: u64,
    dims: Dims,
    entry: [4][]const u8,
    layers: [max_layers]?HostLayer = @splat(null),
    router_file: ?st.File = null,
    router_sha: ?[64]u8 = null,
    routers: [max_layers]?HostRouter = @splat(null),

    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, d: Dims) !HostAdapter {
        var self: HostAdapter = .{
            .gpa = gpa,
            .arena = std.heap.ArenaAllocator.init(gpa),
            .meta = undefined,
            .json = &.{},
            .files = undefined,
            .sha = undefined,
            .digest = 0,
            .dims = d,
            .entry = undefined,
        };
        const arena = self.arena.allocator();
        var opened: usize = 0;
        errdefer {
            if (self.router_file) |*rf| rf.close(io);
            for (self.files[0..opened]) |*file| file.close(io);
            self.arena.deinit();
        }
        self.json = readPath(io, arena, dir, "loop.json", 1 << 20) catch |err| switch (err) {
            error.FileNotFound => return error.LoopNoAdapter,
            else => return err,
        };
        adapter_json.checkUniqueTopKeys(arena, self.json) catch |err| switch (err) {
            error.LoopDuplicateJson => return error.LoopJson,
            else => return err,
        };
        self.meta = try Meta.parse(arena, self.json);
        try self.meta.check(d);
        const names = [3][]const u8{ "entry.safetensors", "core/adapter.safetensors", "coda/adapter.safetensors" };
        const expected_sha = [3][]const u8{ self.meta.entry_sha, self.meta.core_part.sha, self.meta.coda_part.sha };
        for (names, 0..) |name, i| {
            const path = try std.fs.path.join(arena, &.{ dir, name });
            self.files[i] = st.File.open(gpa, io, path) catch |err| switch (err) {
                error.FileNotFound => return error.LoopIncompleteAdapter,
                error.DuplicateField => return error.LoopDuplicateTensor,
                else => return err,
            };
            opened += 1;
            self.sha[i] = hexSha(self.files[i].map.memory);
            if (!std.mem.eql(u8, &self.sha[i], expected_sha[i])) return error.LoopSha;
        }
        if (self.meta.router_sha) |expected_rsha| {
            const rpath = try std.fs.path.join(arena, &.{ dir, "router.safetensors" });
            self.router_file = st.File.open(gpa, io, rpath) catch |err| switch (err) {
                error.FileNotFound => return error.LoopIncompleteAdapter,
                error.DuplicateField => return error.LoopDuplicateTensor,
                else => return err,
            };
            const got_rsha = hexSha(self.router_file.?.map.memory);
            if (!std.mem.eql(u8, &got_rsha, expected_rsha)) return error.LoopSha;
            self.router_sha = got_rsha;
        }
        self.digest = digestOfWithRouter(self.json, self.sha, self.router_sha);
        try self.admitEntry(arena);
        try self.admitPart(arena, io, dir, "core", 1, &self.meta.core_part);
        try self.admitPart(arena, io, dir, "coda", 2, &self.meta.coda_part);
        if (self.router_file != null) try self.admitRouter(arena);
        return self;
    }

    pub fn close(self: *HostAdapter, io: std.Io) void {
        if (self.router_file) |*rf| rf.close(io);
        for (&self.files) |*file| file.close(io);
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn routerLayerCount(self: *const HostAdapter) usize {
        var n: usize = 0;
        for (self.routers) |r| if (r != null) {
            n += 1;
        };
        return n;
    }

    fn admitRouter(self: *HostAdapter, arena: std.mem.Allocator) !void {
        const rf = &self.router_file.?;
        var expected: std.ArrayList([]const u8) = .empty;
        for (self.meta.router_layers) |layer| {
            try expected.append(arena, try std.fmt.allocPrint(arena, "blocks.{d}.ffn.gate.weight_delta", .{layer}));
            try expected.append(arena, try std.fmt.allocPrint(arena, "blocks.{d}.ffn.gate.bias_delta", .{layer}));
        }
        try checkExactNames(rf, expected.items, .adapter, arena);
        for (self.meta.router_layers) |layer| {
            const w_name = try std.fmt.allocPrint(arena, "blocks.{d}.ffn.gate.weight_delta", .{layer});
            const b_name = try std.fmt.allocPrint(arena, "blocks.{d}.ffn.gate.bias_delta", .{layer});
            const wt = rf.get(w_name) orelse return error.LoopTarget;
            const bt = rf.get(b_name) orelse return error.LoopTarget;
            if (!wt.is(.f32, &.{ self.dims.experts, self.dims.dim })) return error.LoopShape;
            if (!bt.is(.f32, &.{self.dims.experts})) return error.LoopShape;
            self.routers[layer] = .{ .weight_delta = wt.bytes, .bias_delta = bt.bytes };
        }
    }

    fn admitEntry(self: *HostAdapter, arena: std.mem.Allocator) !void {
        var expected: std.ArrayList([]const u8) = .empty;
        var pass: u32 = 1;
        while (pass < self.meta.passes) : (pass += 1) {
            for ([_][]const u8{ "gs", "gm", "a", "b" }) |suffix| {
                try expected.append(arena, try std.fmt.allocPrint(arena, "entry.p{d}.{s}", .{ pass, suffix }));
            }
        }
        try checkExactNames(&self.files[0], expected.items, .entry, arena);
        for ([_]struct { []const u8, [2]usize }{
            .{ "entry.p1.gs", .{ self.dims.hc, self.dims.dim } },
            .{ "entry.p1.gm", .{ self.dims.hc, self.dims.dim } },
            .{ "entry.p1.a", .{ 2 * self.dims.dim, self.dims.entry_rank } },
            .{ "entry.p1.b", .{ self.dims.entry_rank, self.dims.dim } },
        }, 0..) |item, i| {
            const tensor = self.files[0].get(item[0]) orelse return error.LoopEntry;
            if (!tensor.is(.f32, &item[1])) return error.LoopShape;
            self.entry[i] = tensor.bytes;
        }
        pass = 2;
        while (pass < self.meta.passes) : (pass += 1) {
            for ([_]struct { []const u8, [2]usize }{
                .{ "gs", .{ self.dims.hc, self.dims.dim } },
                .{ "gm", .{ self.dims.hc, self.dims.dim } },
                .{ "a", .{ 2 * self.dims.dim, self.dims.entry_rank } },
                .{ "b", .{ self.dims.entry_rank, self.dims.dim } },
            }) |item| {
                var buf: [32]u8 = undefined;
                const name = try std.fmt.bufPrint(&buf, "entry.p{d}.{s}", .{ pass, item[0] });
                const tensor = self.files[0].get(name) orelse return error.LoopEntry;
                if (!tensor.is(.f32, &item[1])) return error.LoopShape;
            }
        }
    }

    fn admitPart(self: *HostAdapter, arena: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, file_index: usize, part: *const Part) !void {
        const config_name = try std.fmt.allocPrint(arena, "{s}/adapter_config.json", .{name});
        const config = readPath(io, arena, dir, config_name, 1 << 20) catch |err| switch (err) {
            error.FileNotFound => return error.LoopIncompleteAdapter,
            else => return err,
        };
        adapter_json.checkUniqueTopKeys(arena, config) catch |err| switch (err) {
            error.LoopDuplicateJson => return error.LoopJson,
            else => return err,
        };
        try checkAdapterConfig(arena, config, part, self.dims);
        var expected: std.ArrayList([]const u8) = .empty;
        for (part.layers) |layer| {
            try appendLayerNames(arena, &expected, layer, self.dims);
        }
        try checkExactNames(&self.files[file_index], expected.items, .adapter, arena);
        for (part.layers) |layer| {
            self.layers[layer] = try loadLayer(arena, &self.files[file_index], layer, self.dims);
        }
    }

    pub fn slice(self: *const HostAdapter, gpa: std.mem.Allocator, layer: usize, site: Site, rank: usize, world: usize) !Slice {
        const d = self.dims;
        if (world == 0 or rank >= world) return error.LoopRank;
        if (d.heads % world != 0 or d.o_groups % world != 0 or d.inter % world != 0) return error.LoopSplit;
        const host_layer = self.layers[layer] orelse return error.LoopNoLayer;
        const r = d.lora_rank;
        const local_groups = d.o_groups / world;
        const group0 = rank * local_groups;
        const inter0 = rank * (d.inter / world);
        if (site == .wo_a) {
            const gin = d.groupIn();
            const a = try gpa.alloc(f32, local_groups * gin * r);
            errdefer gpa.free(a);
            const b = try gpa.alloc(f32, local_groups * r * d.o_rank);
            errdefer gpa.free(b);
            for (0..local_groups) |j| {
                const pair = host_layer.wo_a[group0 + j];
                copyFloats(a[j * gin * r ..][0 .. gin * r], pair.a);
                copyFloats(b[j * r * d.o_rank ..][0 .. r * d.o_rank], pair.b);
            }
            return .{ .a = a, .b = b, .groups = local_groups, .k = gin, .n = d.o_rank, .group0 = group0 };
        }
        const pair = host_layer.pairs[@backingInt(site)];
        const shape = siteShape(d, site);
        const a_range: struct { usize, usize } = switch (site) {
            .wo_b => .{ group0 * d.o_rank, local_groups * d.o_rank },
            .w2 => .{ inter0, d.inter / world },
            else => .{ 0, shape[0] },
        };
        const b_range: struct { usize, usize } = switch (site) {
            .wq_b => .{ rank * (d.heads / world * d.head_dim), d.heads / world * d.head_dim },
            .w1, .w3 => .{ inter0, d.inter / world },
            else => .{ 0, shape[1] },
        };
        const a = try gpa.alloc(f32, a_range[1] * r);
        errdefer gpa.free(a);
        const b = try gpa.alloc(f32, r * b_range[1]);
        errdefer gpa.free(b);
        copyFloats(a, pair.a[4 * a_range[0] * r ..][0 .. 4 * a_range[1] * r]);
        for (0..r) |i| {
            const src = pair.b[4 * (i * shape[1] + b_range[0]) ..][0 .. 4 * b_range[1]];
            copyFloats(b[i * b_range[1] ..][0..b_range[1]], src);
        }
        return .{ .a = a, .b = b, .groups = 1, .k = a_range[1], .n = b_range[1] };
    }
};

const FileKind = enum { entry, adapter };

fn checkExactNames(file: *const st.File, expected: []const []const u8, kind: FileKind, arena: std.mem.Allocator) !void {
    const header_len = file.data - 8;
    const header = file.map.memory[8..][0..header_len];
    adapter_json.checkUniqueTopKeys(arena, header) catch |err| switch (err) {
        error.LoopDuplicateJson => return error.LoopDuplicateTensor,
        else => return err,
    };
    if (file.names.count() != expected.len) {
        var it = file.names.iterator();
        while (it.next()) |entry| {
            if (containsName(expected, entry.key_ptr.*)) continue;
            return if (routedName(entry.key_ptr.*)) error.LoopRoutedExpert else error.LoopUnexpectedTensor;
        }
        return if (kind == .entry) error.LoopEntry else error.LoopTarget;
    }
    for (expected) |name| {
        if (!file.names.contains(name)) return if (kind == .entry) error.LoopEntry else error.LoopTarget;
    }
}

fn containsName(names: []const []const u8, name: []const u8) bool {
    for (names) |candidate| {
        if (std.mem.eql(u8, candidate, name)) return true;
    }
    return false;
}

fn appendLayerNames(arena: std.mem.Allocator, list: *std.ArrayList([]const u8), layer: u32, d: Dims) !void {
    for (sites) |site| {
        const groups: usize = if (site == .wo_a) d.o_groups else 1;
        for (0..groups) |group| {
            const stem = if (site == .wo_a)
                try std.fmt.allocPrint(arena, "attn.linears.wo_a.g{d}", .{group})
            else
                canonicalStem(site);
            try list.append(arena, try std.fmt.allocPrint(arena, "blocks.{d}.{s}.lora_a", .{ layer, stem }));
            try list.append(arena, try std.fmt.allocPrint(arena, "blocks.{d}.{s}.lora_b", .{ layer, stem }));
        }
    }
}

fn canonicalStem(site: Site) []const u8 {
    return switch (site) {
        .wq_a => "attn.linears.wq_a",
        .wkv => "attn.linears.wkv",
        .wq_b => "attn.linears.wq_b",
        .wo_b => "attn.linears.wo_b",
        .w1 => "ffn.shared_experts.w1",
        .w3 => "ffn.shared_experts.w3",
        .w2 => "ffn.shared_experts.w2",
        .wo_a => "attn.linears.wo_a",
    };
}

fn loadLayer(arena: std.mem.Allocator, file: *const st.File, layer: u32, d: Dims) !HostLayer {
    var out: HostLayer = .{};
    for (sites) |site| {
        const shape = siteShape(d, site);
        if (site == .wo_a) {
            for (0..d.o_groups) |group| {
                const stem = try std.fmt.allocPrint(arena, "attn.linears.wo_a.g{d}", .{group});
                out.wo_a[group] = try loadPair(arena, file, layer, stem, shape, d.lora_rank);
            }
        } else {
            out.pairs[@backingInt(site)] = try loadPair(arena, file, layer, canonicalStem(site), shape, d.lora_rank);
        }
    }
    return out;
}

fn loadPair(arena: std.mem.Allocator, file: *const st.File, layer: u32, stem: []const u8, shape: [2]usize, rank: usize) !HostPair {
    const a_name = try std.fmt.allocPrint(arena, "blocks.{d}.{s}.lora_a", .{ layer, stem });
    const b_name = try std.fmt.allocPrint(arena, "blocks.{d}.{s}.lora_b", .{ layer, stem });
    const a = file.get(a_name) orelse return error.LoopTarget;
    const b = file.get(b_name) orelse return error.LoopTarget;
    if (!a.is(.f32, &.{ shape[0], rank }) or !b.is(.f32, &.{ rank, shape[1] })) return error.LoopShape;
    return .{ .a = a.bytes, .b = b.bytes };
}

fn checkAdapterConfig(arena: std.mem.Allocator, bytes: []const u8, part: *const Part, d: Dims) !void {
    const value = std.json.parseFromSliceLeaky(std.json.Value, arena, bytes, .{}) catch return error.LoopJson;
    if (value != .object) return error.LoopJson;
    const obj = value.object;
    const layers = try adapter_json.jsonU32s(arena, obj.get("adapter_layers") orelse return error.LoopJson);
    if (!std.mem.eql(u32, layers, part.layers)) return error.LoopCoreShape;
    if (obj.get("rank")) |rank_value| {
        if (try adapter_json.jsonU32Value(rank_value) != d.lora_rank) return error.LoopShape;
    }
    const groups = if (obj.get("wo_a_groups")) |groups_value| try adapter_json.jsonU32Value(groups_value) else 8;
    if (groups != d.o_groups) return error.LoopShape;
    if (obj.get("adapter_sha256")) |sha_value| {
        const sha = if (sha_value == .string) sha_value.string else return error.LoopJson;
        if (!std.mem.eql(u8, sha, part.sha)) return error.LoopSha;
    }
    if (obj.get("expert_adapter_layers")) |expert_layers| {
        if (expert_layers != .array) return error.LoopJson;
        if (expert_layers.array.items.len != 0) return error.LoopRoutedExpert;
    }
    const targets_value = obj.get("targets") orelse return error.LoopJson;
    if (targets_value != .array) return error.LoopJson;
    const targets = try arena.alloc([]const u8, targets_value.array.items.len);
    for (targets_value.array.items, targets) |item, *out| {
        out.* = if (item == .string) item.string else return error.LoopJson;
    }
    try checkTargetSet(targets);
    for (targets) |target| {
        var in_manifest = false;
        for (part.targets) |manifest_target| {
            if (std.mem.eql(u8, target, manifest_target)) in_manifest = true;
        }
        if (!in_manifest) return error.LoopTarget;
    }
}

fn copyFloats(out: []f32, bytes: []const u8) void {
    for (out, 0..) |*value, i| {
        value.* = @bitCast(std.mem.readInt(u32, bytes[4 * i ..][0..4], .little));
    }
}

test {
    _ = @import("loop_reference.zig");
}
