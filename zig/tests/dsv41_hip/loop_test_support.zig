//! Shared GPU loop-test fixtures: receipts, env, upload/download helpers and manifest checks.
const std = @import("std");
const gpu = @import("gpu");
const dsv41 = @import("dsv41");
const loop = dsv41.loop_ops;
const exl3_experts = dsv41.exl3_experts;
const ref = dsv41.loop_adapter.reference;
const st = dsv41.safetensors;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Fail = error{CheckFailed};

pub const Receipt = struct {
    gpa: std.mem.Allocator,
    checks: std.ArrayList(u8) = .empty,
    passed: u32 = 0,
    failed: u32 = 0,
    detail: [1024]u8 = undefined,
    detail_len: usize = 0,

    pub fn note(r: *Receipt, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(r.detail[r.detail_len..], fmt, args) catch return;
        r.detail_len += s.len;
    }

    pub fn expect(r: *Receipt, ok: bool, comptime fmt: []const u8, args: anytype) Fail!void {
        if (ok) return;
        r.note(" FAILED: " ++ fmt, args);
        return error.CheckFailed;
    }

    pub fn run(r: *Receipt, name: []const u8, comptime f: anytype, ctx: anytype) !void {
        r.detail_len = 0;
        const t0 = nowNs();
        const ok = if (f(r, ctx[0], ctx[1])) |_| true else |e| blk: {
            if (e != error.CheckFailed) r.note(" error {s}", .{@errorName(e)});
            break :blk false;
        };
        r.note(" ({d} ms)", .{(nowNs() - t0) / std.time.ns_per_ms});
        if (ok) r.passed += 1 else r.failed += 1;
        std.debug.print("{s} {s}: {s}\n", .{ if (ok) "PASS" else "FAIL", name, r.detail[0..r.detail_len] });
        const sep: []const u8 = if (r.checks.items.len == 0) "" else ",\n";
        try r.checks.appendSlice(r.gpa, try std.fmt.allocPrint(r.gpa, "{s}    {{\"name\": \"{s}\", \"ok\": {}, \"detail\": \"", .{ sep, name, ok }));
        for (r.detail[0..r.detail_len]) |c| {
            if (c == '"' or c == '\\') try r.checks.append(r.gpa, '\\');
            try r.checks.append(r.gpa, if (c < 0x20) ' ' else c);
        }
        try r.checks.appendSlice(r.gpa, "\"}");
    }
};

pub fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

pub fn fixtureDir(a: std.mem.Allocator) ![]const u8 {
    if (std.c.getenv("TF_DS_LOOP_TEST_FIXTURES")) |value| return a.dupe(u8, std.mem.span(value));
    return "loop-fixtures";
}

/// Whether the generated fixture manifests are readable (absent fixtures: skip fixture-backed cases).
pub fn fixturesPresent(a: std.mem.Allocator, io: std.Io) bool {
    const base = fixtureDir(a) catch return false;
    for ([_][]const u8{ "pr3_cases.json", "pr7_cases.json" }) |name| {
        const path = std.fmt.allocPrint(a, "{s}/{s}", .{ base, name }) catch return false;
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch return false;
        _ = bytes;
    }
    return true;
}

pub const Fixture = struct {
    file: st.File,
    arena: std.heap.ArenaAllocator,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, name: []const u8) !Fixture {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const base = try fixtureDir(a);
        const path = try std.fmt.allocPrint(a, "{s}/pr3_{s}_case.safetensors", .{ base, name });
        const file = try st.File.open(gpa, io, path);
        return .{ .file = file, .arena = arena };
    }

    pub fn openLoopCd(gpa: std.mem.Allocator, io: std.Io, name: []const u8) !Fixture {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const base = try fixtureDir(a);
        const path = try std.fmt.allocPrint(a, "{s}/pr7_{s}_case.safetensors", .{ base, name });
        const file = try st.File.open(gpa, io, path);
        return .{ .file = file, .arena = arena };
    }

    pub fn close(f: *Fixture, io: std.Io) void {
        f.file.close(io);
        f.arena.deinit();
    }

    pub fn tensor(f: *const Fixture, name: []const u8) !st.Tensor {
        return f.file.get(name) orelse error.FixtureMissing;
    }

    pub fn f32s(f: *Fixture, name: []const u8) ![]f32 {
        const t = try f.tensor(name);
        if (t.dtype != .f32) return error.FixtureDType;
        const out = try f.arena.allocator().alloc(f32, t.bytes.len / 4);
        for (out, 0..) |*value, i| value.* = @bitCast(std.mem.readInt(u32, t.bytes[4 * i ..][0..4], .little));
        return out;
    }

    pub fn bf16s(f: *Fixture, name: []const u8) ![]u16 {
        const t = try f.tensor(name);
        if (t.dtype != .bf16) return error.FixtureDType;
        const out = try f.arena.allocator().alloc(u16, t.bytes.len / 2);
        for (out, 0..) |*value, i| value.* = std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little);
        return out;
    }

    pub fn dim(f: *const Fixture, name: []const u8, i: usize) !usize {
        return (try f.tensor(name)).dim(i);
    }
};

pub const Env = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const gpu.Driver,
    s: gpu.Stream,
    k: loop.Kernels,
    xk: exl3_experts.Kernels,
};

pub const Case = struct {
    name: []const u8,
    rows: usize,
    kind: Kind,
};

pub const Kind = enum { entry, entry_fast, lora, woa, row_local };

pub fn upload(e: *const Env, items: anytype) !gpu.DeviceBuffer {
    return gpu.DeviceBuffer.fromHost(e.d, std.mem.sliceAsBytes(items));
}

pub fn download(e: *const Env, buf: gpu.DeviceBuffer, out: anytype) !void {
    try e.s.synchronize();
    try buf.download(0, std.mem.sliceAsBytes(out));
}

/// BF16 outputs are compared by absolute error relative to the oracle's largest magnitude: ULP counts explode near 0.
pub fn bf16NormRel(got: []const u16, want: []const u16) f32 {
    var scale: f32 = 0;
    for (want) |w| scale = @max(scale, @abs(ref.bf16ToF32(w)));
    var diff: f32 = 0;
    for (got, want) |g, w| diff = @max(diff, @abs(ref.bf16ToF32(g) - ref.bf16ToF32(w)));
    return if (scale == 0) diff else diff / scale;
}

pub fn bf16MaxAbs(got: []const u16, want: []const u16) f32 {
    var diff: f32 = 0;
    for (got, want) |g, w| diff = @max(diff, @abs(ref.bf16ToF32(g) - ref.bf16ToF32(w)));
    return diff;
}

/// One BF16 spacing at this value (the magnitude bits make it sign-independent).
pub fn bf16Ulp(v: u16) f32 {
    const mag = v & 0x7fff;
    if (mag >= 0x7f80) return std.math.inf(f32);
    return ref.bf16ToF32(mag + 1) - ref.bf16ToF32(mag);
}

/// Absolute tolerance covers cancellation near zero; the ULP term covers rounding-boundary crossings at magnitude.
pub fn bf16Bad(got: []const u16, want: []const u16, ulps: f32, atol: f32) usize {
    var bad: usize = 0;
    for (got, want) |g, w| {
        const diff = @abs(ref.bf16ToF32(g) - ref.bf16ToF32(w));
        const tol = atol + ulps * @max(bf16Ulp(g), bf16Ulp(w));
        if (!(diff <= tol)) bad += 1;
    }
    return bad;
}

pub fn oracleOut(base: []const u16, delta: []const u16, out: []u16) void {
    for (base, delta, out) |b, d, *o| o.* = ref.f32ToBf16(ref.bf16ToF32(b) + ref.bf16ToF32(d));
}

pub fn reduceOut(base: []const u16, delta0: []const u16, delta1: []const u16, out: []u16) void {
    for (base, delta0, delta1, out) |b, d0, d1, *o| {
        const d = ref.f32ToBf16(ref.bf16ToF32(d0) + ref.bf16ToF32(d1));
        o.* = ref.f32ToBf16(ref.bf16ToF32(b) + ref.bf16ToF32(d));
    }
}

fn verifyManifestFile(r: *Receipt, e: *const Env, file_name: []const u8, expected_cases: usize) !void {
    const a = e.gpa;
    const base = try fixtureDir(a);
    const manifest_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ base, file_name });
    const bytes = try std.Io.Dir.cwd().readFileAlloc(e.io, manifest_path, a, .limited(16 << 20));
    const root = try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{});
    const cases = (root.object.get("cases") orelse return error.FixtureMissing).object;
    try r.expect(cases.count() == expected_cases, "manifest holds {d} cases, expected {d}", .{ cases.count(), expected_cases });
    var files: usize = 0;
    var tensors: usize = 0;
    var it = cases.iterator();
    while (it.next()) |kv| {
        const case = kv.value_ptr.*.object;
        const fixture_file = (case.get("file") orelse return error.FixtureMissing).string;
        const want = (case.get("sha256") orelse return error.FixtureMissing).object;
        const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ base, fixture_file });
        var file = try st.File.open(e.gpa, e.io, path);
        var names = file.names.iterator();
        while (names.next()) |entry| {
            const t = file.get(entry.key_ptr.*) orelse return error.FixtureMissing;
            const expected = (want.get(entry.key_ptr.*) orelse return error.FixtureMissing).string;
            var digest: [32]u8 = undefined;
            Sha256.hash(t.bytes, &digest, .{});
            const hex = std.fmt.bytesToHex(digest, .lower);
            if (!std.mem.eql(u8, hex[0..], expected)) {
                r.note(" {s}/{s} sha256 mismatch;", .{ fixture_file, entry.key_ptr.* });
                return error.CheckFailed;
            }
            tensors += 1;
        }
        file.close(e.io);
        files += 1;
    }
    r.note("{d} files, {d} tensors, every sha256 matches the manifest", .{ files, tensors });
}

pub fn verifyManifest(r: *Receipt, e: *const Env, c: Case) !void {
    _ = c;
    try verifyManifestFile(r, e, "pr3_cases.json", 18);
}

pub fn verifyLoopCdManifest(r: *Receipt, e: *const Env, c: Case) !void {
    _ = c;
    try verifyManifestFile(r, e, "pr7_cases.json", 3);
}
