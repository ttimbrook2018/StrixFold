const std = @import("std");
const core = @import("core");
const host = @import("loop_adapter_host.zig");
const ref = host.reference;
const st = core.safetensors;
const testing = std.testing;

const toy = @import("loop_adapter_toy.zig");
const Broken = toy.Broken;
const openToy = toy.openToy;
const shaHex = toy.shaHex;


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
    const dir = if (std.c.getenv("TF_DS_LOOP_TEST_FIXTURES")) |value| std.mem.span(value) else "loop-fixtures";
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

test "foldRouter preserves exact base bits on zero delta and folds nonzero FP32 deltas" {
    const base_w_bits = [_]u16{
        @bitCast(@as(f16, 1.5)),
        0x8000, // -0.0 in IEEE-754 f16
        @bitCast(@as(f16, -2.25)),
        @bitCast(@as(f16, 0.125)),
    };
    const delta_w = [_]f32{ 0.0, 0.0, 0.5, -0.125 };
    const base_b = [_]f32{ 0.25, -0.0 };
    const delta_b = [_]f32{ 0.75, 0.0 };
    var out_w: [base_w_bits.len * 2]u8 = undefined;
    var out_b: [base_b.len * 4]u8 = undefined;
    host.foldRouter(
        std.mem.sliceAsBytes(&base_w_bits),
        std.mem.sliceAsBytes(&base_b),
        .{ .weight_delta = std.mem.sliceAsBytes(&delta_w), .bias_delta = std.mem.sliceAsBytes(&delta_b) },
        &out_w,
        &out_b,
    );
    const got_w = std.mem.bytesAsSlice(u16, &out_w);
    try testing.expectEqual(base_w_bits[0], got_w[0]);
    try testing.expectEqual(base_w_bits[1], got_w[1]); // -0.0 bit-preserved
    try testing.expectEqual(@as(u16, @bitCast(@as(f16, -1.75))), got_w[2]);
    try testing.expectEqual(@as(u16, @bitCast(@as(f16, 0.0))), got_w[3]);
    const got_b = std.mem.bytesAsSlice(u32, &out_b);
    try testing.expectEqual(@as(u32, @bitCast(@as(f32, 1.0))), got_b[0]);
    try testing.expectEqual(@as(u32, @bitCast(@as(f32, -0.0))), got_b[1]);
    const sha: [3][64]u8 = @splat(@splat('a'));
    try testing.expectEqual(host.digestOf("{}", sha), host.digestOfWithRouter("{}", sha, null));
    const rsha: [64]u8 = @splat('b');
    try testing.expect(host.digestOf("{}", sha) != host.digestOfWithRouter("{}", sha, rsha));
}

test "all host and reference declarations compile" {
    testing.refAllDecls(host);
    testing.refAllDecls(ref);
    testing.refAllDecls(Fixture);
}
