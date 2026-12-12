//! R5-A loop-adapter admission (PR 1: configuration; PR 2: host loader and reference math; PR 4: resident state).
//! Depth 1 is the stock path and adds nothing to the plan identity. PR 4 admits depth 2 through Model.open and
//! loads its resident weights/rings. PR 5 adds depth-2 prefill; PR 6 still refuses depth-2 decode/verify.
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
    dir: ?[]const u8 = null, // LOOP_ADAPTER (the sushi-dsv41-loop-v1 export directory)
    zero: bool = false, // LOOP_ZERO: depth 2 without an adapter, Gate 0's schedule
    cd_omega: f32 = 0,
    cd_ref: CdRef = .prev,
    cd_ref_set: bool = false, // an explicit LOOP_CD_REF is a LoopCD request even with omega 0
    resolved_digest: ?u64 = null, // the opened adapter's content digest (PR 4); null before admission

    /// The environment, with LOOP_* taking precedence over the Kalibrated/vLLM aliases.
    pub fn fromEnv() !Options {
        return parse(Env{});
    }

    pub fn parse(ctx: anytype) !Options {
        const depth_raw = first(ctx, "LOOP_DEPTH", "TF_DS_DEPTH", "DSV41_LOOP_DEPTH", null);
        const adapter_raw = first(ctx, "LOOP_ADAPTER", "LOOP_DIR", "TF_DS_LOOP_ADAPTER", "DSV41_LOOP_DIR");
        const zero_raw = first(ctx, "LOOP_ZERO", "TF_DS_LOOP_ZERO", "DSV41_LOOP_ZERO", null);
        const omega_raw = first(ctx, "LOOP_CD_OMEGA", "TF_DS_LOOP_CD_OMEGA", "DSV41_LOOP_CD_OMEGA", null);
        const ref_raw = first(ctx, "LOOP_CD_REF", "TF_DS_LOOP_CD_REF", "DSV41_LOOP_CD_REF", null);
        const ref_text = std.mem.trim(u8, ref_raw orelse "", " \t\r\n");
        return .{
            .depth = try parseDepth(depth_raw),
            .dir = if (adapter_raw) |v| (if (std.mem.trim(u8, v, " \t\r\n").len == 0) null else std.mem.trim(u8, v, " \t\r\n")) else null,
            .zero = try parseFlag(zero_raw),
            .cd_omega = try parseOmega(omega_raw),
            .cd_ref = try parseCdRef(ref_raw),
            .cd_ref_set = ref_text.len != 0,
        };
    }

    fn first(ctx: anytype, a: [:0]const u8, b: [:0]const u8, c: [:0]const u8, d: ?[:0]const u8) ?[]const u8 {
        if (ctx.get(a)) |v| return v;
        if (ctx.get(b)) |v| return v;
        if (ctx.get(c)) |v| return v;
        if (d) |name| if (ctx.get(name)) |v| return v;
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
        return buf[0..w.end];
    }
};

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

test "loop aliases defer to LOOP_* and depth 2 requires TP2" {
    const Fake = struct {
        fn get(_: *const @This(), name: [:0]const u8) ?[]const u8 {
            if (std.mem.eql(u8, name, "TF_DS_DEPTH")) return "2";
            if (std.mem.eql(u8, name, "TF_DS_LOOP_ADAPTER")) return "/exports/a";
            if (std.mem.eql(u8, name, "LOOP_DEPTH")) return null;
            return null;
        }
    };
    const o = try Options.parse(&Fake{});
    try std.testing.expectEqual(@as(u8, 2), o.depth);
    try std.testing.expectEqualStrings("/exports/a", o.adapterDir().?);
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
