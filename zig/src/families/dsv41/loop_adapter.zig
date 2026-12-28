//! R5-A loop-adapter configuration, validation, and plan identity (depth 1 is stock).
const std = @import("std");

pub const host = @import("loop_adapter_host.zig");
pub const reference = @import("loop_reference.zig");
pub const Dims = host.Dims;
pub const Site = host.Site;
pub const Meta = host.Meta;
pub const Slice = host.Slice;
pub const HostAdapter = host.HostAdapter;
pub const digestOf = host.digestOf;

pub const Mode = enum(u8) { stock, zero, r5a };
pub const CdRef = enum(u8) { prev, first };

pub const Options = struct {
    depth: u8 = 1,
    dir: ?[]const u8 = null, // TF_DS_LOOP_ADAPTER (the sushi-dsv41-loop-v1 export directory)
    zero: bool = false, // TF_DS_LOOP_ZERO: depth 2 without an adapter, Gate 0's schedule
    cd_omega: f32 = 0,
    cd_ref: CdRef = .prev,
    cd_ref_set: bool = false, // an explicit TF_DS_LOOP_CD_REF is a LoopCD request even with omega 0
    lora_fp32: bool = false, // TF_DS_LORA_FP32=1: fp32 loop kernels only (handshake-verified at depth 2)
    lora_decode_bf16: bool = false, // TF_DS_LORA_DECODE_BF16=1: bf16_t decode LoRA kernels (handshake-verified)
    resolved_digest: ?u64 = null, // opened adapter content digest; null before admission

    /// The environment, with TF_DS_LOOP_* primary and LOOP_* / DSV41_LOOP_* as fallback aliases.
    pub fn fromEnv() !Options {
        return parse(Env{});
    }

    pub fn parse(ctx: anytype) !Options {
        const depth_raw = first(ctx, &.{ "TF_DS_LOOP_DEPTH", "LOOP_DEPTH", "TF_DS_DEPTH", "DSV41_LOOP_DEPTH" });
        const adapter_raw = first(ctx, &.{ "TF_DS_LOOP_ADAPTER", "LOOP_ADAPTER", "LOOP_DIR", "DSV41_LOOP_DIR" });
        const zero_raw = first(ctx, &.{ "TF_DS_LOOP_ZERO", "LOOP_ZERO", "DSV41_LOOP_ZERO" });
        const omega_raw = first(ctx, &.{ "TF_DS_LOOP_CD_OMEGA", "LOOP_CD_OMEGA", "DSV41_LOOP_CD_OMEGA" });
        const ref_raw = first(ctx, &.{ "TF_DS_LOOP_CD_REF", "LOOP_CD_REF", "DSV41_LOOP_CD_REF" });
        const lora_fp32_raw = first(ctx, &.{"TF_DS_LORA_FP32"});
        const lora_dec_raw = first(ctx, &.{"TF_DS_LORA_DECODE_BF16"});
        const ref_text = std.mem.trim(u8, ref_raw orelse "", " \t\r\n");
        return .{
            .depth = try parseDepth(depth_raw),
            .dir = if (adapter_raw) |v| (if (std.mem.trim(u8, v, " \t\r\n").len == 0) null else std.mem.trim(u8, v, " \t\r\n")) else null,
            .zero = try parseFlag(zero_raw),
            .cd_omega = try parseOmega(omega_raw),
            .cd_ref = try parseCdRef(ref_raw),
            .cd_ref_set = ref_text.len != 0,
            .lora_fp32 = parseLoraBool(lora_fp32_raw),
            .lora_decode_bf16 = parseLoraBool(lora_dec_raw),
        };
    }

    fn first(ctx: anytype, names: []const [:0]const u8) ?[]const u8 {
        for (names) |name| if (ctx.get(name)) |v| return v;
        return null;
    }

    pub fn adapterDir(o: Options) ?[]const u8 {
        const d = o.dir orelse return null;
        return if (d.len == 0) null else d;
    }

    pub fn cdActive(o: Options) bool {
        return o.depth == 2 and o.cd_omega != 0;
    }

    /// Depth 1 is always stock. Depth 2 is zero with LOOP_ZERO=1, else R5-A with an adapter.
    pub fn mode(o: Options) !Mode {
        if (!std.math.isFinite(o.cd_omega)) return error.BadLoopCdOmega;
        if (o.depth != 2 and (o.cd_omega != 0 or o.cd_ref_set)) return error.LoopCdNeedsDepth2;
        return switch (o.depth) {
            1 => .stock,
            2 => if (o.zero) .zero else if (o.adapterDir() != null) .r5a else error.LoopNeedsAdapter,
            else => error.BadLoopDepth,
        };
    }

    /// The loop settings TP2 must agree on. Depth 1 adds no token, preserving stock identity.
    pub fn planSuffix(o: Options, buf: []u8) ![]const u8 {
        const m = try o.mode();
        if (m == .stock) return "";
        var w: std.Io.Writer = .fixed(buf);
        try w.print(" loop={d} loop_mode={s}", .{ o.depth, @tagName(m) });
        if (m == .r5a) {
            const digest = o.resolved_digest orelse std.hash.Wyhash.hash(0, o.adapterDir().?);
            try w.print(" loop_adapter={x:0>16}", .{digest});
        }
        if (o.cdActive()) {
            try w.print(" loop_cd={x:0>8}/{s}", .{ @as(u32, @bitCast(o.cd_omega)), @tagName(o.cd_ref) });
        }
        if (o.lora_fp32) try w.print(" lora_fp32=1", .{});
        if (o.lora_decode_bf16) try w.print(" lora_decode_bf16=1", .{});
        return buf[0..w.end];
    }
};

fn parseLoraBool(v: ?[]const u8) bool {
    const s = std.mem.trim(u8, v orelse return false, " \t\r\n");
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

const Env = struct {
    fn get(_: Env, name: [:0]const u8) ?[]const u8 {
        return std.mem.span(std.c.getenv(name) orelse return null);
    }
};

/// LOOP_DEPTH: unset/empty 1; exactly "1" or "2"; anything else refused.
pub fn parseDepth(v: ?[]const u8) !u8 {
    const s = std.mem.trim(u8, v orelse return 1, " \t\r\n");
    if (s.len == 0 or std.mem.eql(u8, s, "1")) return 1;
    if (std.mem.eql(u8, s, "2")) return 2;
    return error.BadLoopDepth;
}

/// LOOP_ZERO: unset/empty/0 false; 1 true; anything else refused.
pub fn parseFlag(v: ?[]const u8) !bool {
    const s = std.mem.trim(u8, v orelse return false, " \t\r\n");
    if (s.len == 0 or std.mem.eql(u8, s, "0")) return false;
    if (std.mem.eql(u8, s, "1")) return true;
    return error.BadLoopFlag;
}

fn parseOmega(v: ?[]const u8) !f32 {
    const s = std.mem.trim(u8, v orelse return 0, " \t\r\n");
    if (s.len == 0) return 0;
    const x = std.fmt.parseFloat(f32, s) catch return error.BadLoopCdOmega;
    if (!std.math.isFinite(x)) return error.BadLoopCdOmega;
    return x;
}

/// LOOP_CD_REF: unset/empty prev, "prev" or "first" (the reference's two references).
pub fn parseCdRef(v: ?[]const u8) !CdRef {
    const s = std.mem.trim(u8, v orelse return .prev, " \t\r\n");
    if (s.len == 0 or std.ascii.eqlIgnoreCase(s, "prev")) return .prev;
    if (std.ascii.eqlIgnoreCase(s, "first")) return .first;
    return error.BadLoopCdRef;
}

/// The topology depth 2 needs: TP2 exactly. `env_world` is TF_TP_WORLD when the launcher supplied it.
pub fn validateTopology(o: Options, rank: u32, world: u32, env_world: ?[]const u8) !void {
    _ = try o.mode();
    if (o.depth != 2) return;
    if (world != 2 or rank >= world) return error.LoopNeedsTp2;
    if (env_world) |text| {
        const s = std.mem.trim(u8, text, " \t\r\n");
        if (s.len == 0) return;
        const w = std.fmt.parseInt(u32, s, 10) catch return error.LoopMismatch;
        if (w != world) return error.LoopMismatch;
    }
}

pub const adapter_files = [_][]const u8{
    "loop.json",
    "entry.safetensors",
    "core/adapter.safetensors",
    "coda/adapter.safetensors",
};

/// Before any model/adapter allocation: the configured export is present and complete.
pub fn checkAdapterFiles(a: std.mem.Allocator, io: std.Io, dir: []const u8) !void {
    for (adapter_files, 0..) |name, i| {
        const path = try std.fs.path.join(a, &.{ dir, name });
        defer a.free(path);
        _ = std.Io.Dir.cwd().statFile(io, path, .{}) catch {
            return if (i == 0) error.LoopNoAdapter else error.LoopIncompleteAdapter;
        };
    }
}

test "LOOP_DEPTH and LOOP_ZERO parse strictly, unset means stock" {
    const Fake = struct {
        fn get(_: *const @This(), _: [:0]const u8) ?[]const u8 {
            return null;
        }
    };
    const o = try Options.parse(&Fake{});
    try std.testing.expectEqual(@as(u8, 1), o.depth);
    try std.testing.expectEqual(Mode.stock, try o.mode());
    try std.testing.expectEqualStrings("", try o.planSuffix(&.{}));
    try std.testing.expectEqual(@as(u8, 1), try parseDepth(null));
    try std.testing.expectEqual(@as(u8, 1), try parseDepth(" "));
    try std.testing.expectEqual(@as(u8, 2), try parseDepth(" 2\n"));
    try std.testing.expectError(error.BadLoopDepth, parseDepth("0"));
    try std.testing.expectError(error.BadLoopDepth, parseDepth("3"));
    try std.testing.expectError(error.BadLoopDepth, parseDepth("01"));
    try std.testing.expect(!try parseFlag(null));
    try std.testing.expect(!try parseFlag("0"));
    try std.testing.expect(try parseFlag("1"));
    try std.testing.expectError(error.BadLoopFlag, parseFlag("yes"));
}

test "loop modes: depth 1 stock, depth 2 zero or adapter, LoopCD needs depth 2" {
    const Fake = struct {
        depth: ?[]const u8 = null,
        adapter: ?[]const u8 = null,
        zero: ?[]const u8 = null,
        omega: ?[]const u8 = null,
        ref: ?[]const u8 = null,
        fn get(f: *const @This(), name: [:0]const u8) ?[]const u8 {
            if (std.mem.eql(u8, name, "LOOP_DEPTH")) return f.depth;
            if (std.mem.eql(u8, name, "LOOP_ADAPTER")) return f.adapter;
            if (std.mem.eql(u8, name, "LOOP_ZERO")) return f.zero;
            if (std.mem.eql(u8, name, "LOOP_CD_OMEGA")) return f.omega;
            if (std.mem.eql(u8, name, "LOOP_CD_REF")) return f.ref;
            return null;
        }
    };
    var f: Fake = .{ .depth = "2" };
    try std.testing.expectError(error.LoopNeedsAdapter, (try Options.parse(&f)).mode());
    f.zero = "1";
    try std.testing.expectEqual(Mode.zero, try (try Options.parse(&f)).mode());
    f.zero = "0";
    f.adapter = "/exports/r5a-000300";
    const r5a = try Options.parse(&f);
    try std.testing.expectEqual(Mode.r5a, try r5a.mode());
    var buf: [160]u8 = undefined;
    const suffix = try r5a.planSuffix(&buf);
    try std.testing.expect(std.mem.indexOf(u8, suffix, " loop=2 loop_mode=r5a loop_adapter=") != null);
    f.omega = "0.3";
    try std.testing.expect((try Options.parse(&f)).cdActive());
    f.depth = "1";
    try std.testing.expectError(error.LoopCdNeedsDepth2, (try Options.parse(&f)).mode());
    f.omega = "0";
    try std.testing.expectEqual(Mode.stock, try (try Options.parse(&f)).mode());
    f.ref = "prev";
    try std.testing.expectError(error.LoopCdNeedsDepth2, (try Options.parse(&f)).mode());
    f.omega = "0.3";
    f.depth = "2";
    const cd = try Options.parse(&f);
    try std.testing.expect(cd.cdActive());
    try std.testing.expect(std.mem.indexOf(u8, try cd.planSuffix(&buf), " loop_cd=") != null);
}

test "LoopCD values are finite and reference names are prev or first" {
    try std.testing.expectEqual(@as(f32, 0.3), try parseOmega("0.3"));
    try std.testing.expectEqual(@as(f32, 0), try parseOmega(""));
    try std.testing.expectError(error.BadLoopCdOmega, parseOmega("nan"));
    try std.testing.expectError(error.BadLoopCdOmega, parseOmega("inf"));
    try std.testing.expectError(error.BadLoopCdOmega, parseOmega("nope"));
    try std.testing.expectEqual(CdRef.prev, try parseCdRef(null));
    try std.testing.expectEqual(CdRef.prev, try parseCdRef("PREV"));
    try std.testing.expectEqual(CdRef.first, try parseCdRef("first"));
    try std.testing.expectError(error.BadLoopCdRef, parseCdRef("current"));
}

test "TF_DS_LOOP_* takes precedence over aliases, LoRA modes enter depth-2 handshake, and depth 2 requires TP2" {
    const Fake = struct {
        fn get(_: *const @This(), name: [:0]const u8) ?[]const u8 {
            if (std.mem.eql(u8, name, "TF_DS_LOOP_DEPTH")) return "2";
            if (std.mem.eql(u8, name, "LOOP_DEPTH")) return "1";
            if (std.mem.eql(u8, name, "TF_DS_LOOP_ADAPTER")) return "/exports/a";
            if (std.mem.eql(u8, name, "LOOP_ADAPTER")) return "/exports/b";
            if (std.mem.eql(u8, name, "TF_DS_LORA_FP32")) return "1";
            if (std.mem.eql(u8, name, "TF_DS_LORA_DECODE_BF16")) return "1";
            return null;
        }
    };
    const o = try Options.parse(&Fake{});
    try std.testing.expectEqual(@as(u8, 2), o.depth);
    try std.testing.expectEqualStrings("/exports/a", o.adapterDir().?);
    try std.testing.expect(o.lora_fp32);
    try std.testing.expect(o.lora_decode_bf16);
    var pbuf: [160]u8 = undefined;
    const suf = try o.planSuffix(&pbuf);
    try std.testing.expect(std.mem.indexOf(u8, suf, " lora_fp32=1") != null);
    try std.testing.expect(std.mem.indexOf(u8, suf, " lora_decode_bf16=1") != null);
    const LegacyAlias = struct {
        fn get(_: *const @This(), name: [:0]const u8) ?[]const u8 {
            if (std.mem.eql(u8, name, "LOOP_DEPTH")) return "2";
            if (std.mem.eql(u8, name, "LOOP_ADAPTER")) return "/exports/legacy";
            return null;
        }
    };
    const leg = try Options.parse(&LegacyAlias{});
    try std.testing.expectEqual(@as(u8, 2), leg.depth);
    try std.testing.expectEqualStrings("/exports/legacy", leg.adapterDir().?);
    try std.testing.expect(!leg.lora_fp32 and !leg.lora_decode_bf16);
    try std.testing.expectError(error.LoopNeedsTp2, validateTopology(o, 0, 4, null));
    try std.testing.expectError(error.LoopNeedsTp2, validateTopology(o, 2, 2, null));
    try validateTopology(o, 0, 2, "2");
    try std.testing.expectError(error.LoopMismatch, validateTopology(o, 0, 2, "4"));
    try std.testing.expectError(error.LoopMismatch, validateTopology(o, 0, 2, "bad"));
}

test "adapter admission checks the four required files before loading" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cwd = try std.process.currentPathAlloc(std.testing.io, std.testing.allocator);
    defer std.testing.allocator.free(cwd);
    const dir = try std.fmt.allocPrint(std.testing.allocator, "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });
    defer std.testing.allocator.free(dir);
    try std.testing.expectError(error.LoopNoAdapter, checkAdapterFiles(std.testing.allocator, std.testing.io, dir));
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "loop.json", .data = "{}" });
    try std.testing.expectError(error.LoopIncompleteAdapter, checkAdapterFiles(std.testing.allocator, std.testing.io, dir));
    try tmp.dir.createDir(std.testing.io, "core", .default_dir);
    try tmp.dir.createDir(std.testing.io, "coda", .default_dir);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "entry.safetensors", .data = "e" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "core/adapter.safetensors", .data = "c" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "coda/adapter.safetensors", .data = "d" });
    try checkAdapterFiles(std.testing.allocator, std.testing.io, dir);
}

test {
    _ = @import("loop_adapter_host_test.zig");
}
