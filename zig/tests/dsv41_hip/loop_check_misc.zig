//! Synthetic and resident GPU checks for the loop adapter kernels.
const std = @import("std");
const gpu = @import("gpu");
const dsv41 = @import("dsv41");
const loop = dsv41.loop_ops;
const exl3_experts = dsv41.exl3_experts;
const weights = dsv41.weights;
const ref = dsv41.loop_adapter.reference;
const support = @import("loop_test_support.zig");

const Receipt = support.Receipt;
const Env = support.Env;
const Case = support.Case;
const upload = support.upload;
const download = support.download;
const bf16NormRel = support.bf16NormRel;
const bf16Bad = support.bf16Bad;
const oracleOut = support.oracleOut;
const reduceOut = support.reduceOut;

pub fn checkLoraF32(r: *Receipt, e: *const Env, c: Case) !void {
    _ = c;
    const rows: usize = 7;
    const k: usize = 19;
    const n: usize = 67;
    const rank: usize = 16;
    var x = std.mem.zeroes([7 * 19]u16);
    var a = std.mem.zeroes([19 * 16]f32);
    var b = std.mem.zeroes([16 * 67]f32);
    var t = std.mem.zeroes([7 * 16]f32);
    var base = std.mem.zeroes([7 * 67]f32);
    var out = std.mem.zeroes([7 * 67]f32);
    for (&x, 0..) |*v, i| v.* = @intCast((i * 37 + 11) & 0x3fff);
    for (&a, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 23)) - 11)) / 31.0;
    for (&b, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14)) / 37.0;
    for (&base, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 31)) - 15)) / 43.0;
    var d_x = try upload(e, &x);
    defer d_x.free();
    var d_a = try upload(e, &a);
    defer d_a.free();
    var d_b = try upload(e, &b);
    defer d_b.free();
    var d_t = try gpu.DeviceBuffer.alloc(e.d, t.len * 4);
    defer d_t.free();
    var d_out = try upload(e, &base);
    defer d_out.free();
    try loop.loraA(&e.k, e.s, .{ .x = d_x.ptr, .ldx = k, .x_kind = .bf16, .a = d_a.ptr, .k = k, .c = rank, .t = d_t.ptr, .rows = rows });
    try loop.loraB(&e.k, e.s, .{ .t = d_t.ptr, .t_ld = rank, .b = d_b.ptr, .n = n, .scale = 2.0, .out = d_out.ptr, .ldo = n, .out_kind = .f32, .rows = rows });
    try download(e, d_t, &t);
    try download(e, d_out, &out);
    var t_ref = std.mem.zeroes([7 * 16]f32);
    var out_ref = std.mem.zeroes([7 * 67]f32);
    try loop.kernelLoraA(.{ .bf16 = &x }, k, &a, k, rank, &t_ref, rows, 1, 0, 0);
    @memcpy(&out_ref, &base);
    try loop.kernelLoraB(&t_ref, rank, &b, rank, n, 2.0, .{ .f32 = &out_ref }, n, rows, 1, 0, 0, 0);
    const t_bad = ref.normRel(&t, &t_ref);
    const out_bad = ref.normRel(&out, &out_ref);
    r.note("out_kind f32: t rel {e:.3}, out rel {e:.3}", .{ t_bad, out_bad });
    try r.expect(t_bad == 0 and out_bad == 0, "synthetic fp32 path is not bit exact", .{});
}

/// The promptAdd regression: the fused prompt experts (pf) have no `add` in their ABI
pub fn checkPromptAdd(r: *Receipt, e: *const Env, c: Case) !void {
    _ = c;
    const d = 1024;
    const i = 128;
    const ec = 4;
    const slots = 2;
    const rows = 64;
    var trellis = try gpu.DeviceBuffer.alloc(e.d, 1 << 20);
    defer trellis.free();
    // hipMalloc returns uninitialized pages
    try trellis.fill8(0, null);
    var gate_ptrs = try upload(e, &fillU64(ec, trellis.ptr));
    defer gate_ptrs.free();
    var up_ptrs = try upload(e, &fillU64(ec, trellis.ptr));
    defer up_ptrs.free();
    var down_ptrs = try upload(e, &fillU64(ec, trellis.ptr));
    defer down_ptrs.free();
    var gate_k2 = try upload(e, &fillI32(ec, 4));
    defer gate_k2.free();
    var up_k2 = try upload(e, &fillI32(ec, 4));
    defer up_k2.free();
    var down_k2 = try upload(e, &fillI32(ec, 4));
    defer down_k2.free();
    const sz = exl3_experts.Scratch.sizes(rows, slots, d, i, ec);
    var scb: [14]gpu.DeviceBuffer = undefined;
    for (0..14) |j| scb[j] = try gpu.DeviceBuffer.alloc(e.d, sz[j]);
    defer for (&scb) |*b| b.free();
    const sc = exl3_experts.Scratch{ .rows = rows, .slots = slots, .xg = scb[0].ptr, .xu = scb[1].ptr, .xd = scb[2].ptr, .z = scb[3].ptr, .no_y = scb[4].ptr, .ids = scb[5].ptr, .count = scb[6].ptr, .counts = scb[7].ptr, .members = scb[8].ptr, .work_gu = scb[9].ptr, .work_d = scb[10].ptr, .order = scb[11].ptr, .jobs = scb[12].ptr, .meta = scb[13].ptr };
    var x = std.mem.zeroes([rows * d]u16);
    var pick = std.mem.zeroes([rows * slots]i32);
    var wts = std.mem.zeroes([rows * slots]f32);
    var add = std.mem.zeroes([rows * d]f32);
    for (0..rows * slots) |j| pick[j] = @intCast(j % ec);
    for (0..rows * slots) |j| wts[j] = 1.0;
    for (0..rows * d) |j| add[j] = @floatFromInt(j % 7);
    var d_x = try upload(e, &x);
    defer d_x.free();
    var d_pick = try upload(e, &pick);
    defer d_pick.free();
    var d_wts = try upload(e, &wts);
    defer d_wts.free();
    var d_add = try upload(e, &add);
    defer d_add.free();
    var out0 = try gpu.DeviceBuffer.alloc(e.d, rows * d * 4);
    defer out0.free();
    var out1 = try gpu.DeviceBuffer.alloc(e.d, rows * d * 4);
    defer out1.free();
    var suh_g = try gpu.DeviceBuffer.alloc(e.d, d * 2);
    defer suh_g.free();
    try suh_g.fill8(0, null);
    var suh_u = try gpu.DeviceBuffer.alloc(e.d, d * 2);
    defer suh_u.free();
    try suh_u.fill8(0, null);
    var svh_g = try gpu.DeviceBuffer.alloc(e.d, i * 2);
    defer svh_g.free();
    try svh_g.fill8(0, null);
    var svh_u = try gpu.DeviceBuffer.alloc(e.d, i * 2);
    defer svh_u.free();
    try svh_u.fill8(0, null);
    var suh_d = try gpu.DeviceBuffer.alloc(e.d, i * 2);
    defer suh_d.free();
    try suh_d.fill8(0, null);
    var svh_d = try gpu.DeviceBuffer.alloc(e.d, d * 2);
    defer svh_d.free();
    try svh_d.fill8(0, null);
    const ex = weights.Experts{ .trellis = trellis.ptr, .gate_ptr = gate_ptrs.ptr, .up_ptr = up_ptrs.ptr, .down_ptr = down_ptrs.ptr, .gate_k2 = gate_k2.ptr, .up_k2 = up_k2.ptr, .down_k2 = down_k2.ptr, .suh_g = suh_g.ptr, .suh_u = suh_u.ptr, .svh_g = svh_g.ptr, .svh_u = svh_u.ptr, .suh_d = suh_d.ptr, .svh_d = svh_d.ptr, .count = ec, .dims = d, .width = i, .k2_gu = .{ 4, 4 }, .k2_d = .{ 4, 4 }, .down_k = i, .down_n = d, .k2_masks = .{ 16, 16 } };
    try exl3_experts.promptAdd(&e.xk, e.s, ex, sc, d_x.ptr, d, d_pick.ptr, d_wts.ptr, out0.ptr, rows, 10.0, 0);
    try exl3_experts.promptAdd(&e.xk, e.s, ex, sc, d_x.ptr, d, d_pick.ptr, d_wts.ptr, out1.ptr, rows, 10.0, d_add.ptr);
    try e.s.synchronize();
    var o0 = std.mem.zeroes([rows * d]f32);
    var o1 = std.mem.zeroes([rows * d]f32);
    try download(e, out0, &o0);
    try download(e, out1, &o1);
    var bad: usize = 0;
    for (0..rows * d) |j| {
        if (o1[j] != o0[j] + add[j]) bad += 1;
    }
    r.note("out(add!=0) vs out(0)+add: {d} mismatches of {d}", .{ bad, rows * d });
    try r.expect(bad == 0, "the add is not included in the prompt experts output", .{});
}

fn fillU64(comptime n: usize, v: u64) [n]u64 {
    var a: [n]u64 = undefined;
    for (&a) |*x| x.* = v;
    return a;
}
fn fillI32(comptime n: usize, v: i32) [n]i32 {
    var a: [n]i32 = undefined;
    for (&a) |*x| x.* = v;
    return a;
}

fn readBack(gpa: std.mem.Allocator, d: *const gpu.Driver, ptr: u64, len: usize) ![]u8 {
    const out = try gpa.alloc(u8, len);
    errdefer gpa.free(out);
    try gpu.copyD2H(d, out, ptr);
    return out;
}

/// Resident upload check against a real adapter on each TP rank (opt-in via TF_DS_LOOP_TEST_ADAPTER/MODEL).
pub fn checkResident(r: *Receipt, e: *const Env, c: Case) !void {
    const gpa = e.gpa;
    const adapter = std.mem.span(std.c.getenv("TF_DS_LOOP_TEST_ADAPTER") orelse return error.MissingLoopAdapter);
    const model_dir = std.mem.span(std.c.getenv("TF_DS_LOOP_TEST_MODEL") orelse return error.MissingLoopModel);
    const cfg = try dsv41.Config.read(gpa, e.io, model_dir);
    const dims = dsv41.loop_resident.dimsOf(&cfg);
    const ring = (cfg.window + 16) * cfg.head_dim * 2;
    const sh = dsv41.loop_resident.Shape{
        .rank = c.rows,
        .world = 2,
        .streams = 2,
        .ring_bytes = ring,
        .anchor_rows = 2048,
    };
    var host = try dsv41.loop_resident.HostAdapter.open(gpa, e.io, adapter, dims);
    defer host.close(e.io);
    var arena = try dsv41.prompt.Arena.init(e.d, 0);
    defer arena.deinit();
    const dev = dsv41.loop_resident.Device{ .d = e.d, .stream = e.s, .arena = &arena, .k = e.k };
    var l = try dsv41.loop_resident.upload(gpa, .r5a, &host, dims, dev, sh);
    defer l.deinit(gpa);
    try r.expect(l.digest == host.digest, "resident digest {x} != admitted digest {x}", .{ l.digest, host.digest });
    try r.expect(l.plan.weights == 113_139_712 and l.plan.rings == 3_538_944, "unexpected rank plan weights={d} rings={d}", .{ l.plan.weights, l.plan.rings });
    try r.expect(arena.used == l.plan.total(), "arena used {d} != plan total {d}", .{ arena.used, l.plan.total() });
    const entry = l.entry orelse return error.MissingLoopEntry;
    for ([4]u64{ entry.gs, entry.gm, entry.a, entry.b }, host.entry) |ptr, src| {
        const got = try readBack(gpa, e.d, ptr, src.len);
        defer gpa.free(got);
        try r.expect(std.mem.eql(u8, got, src), "entry tensor bytes differ ({d} bytes)", .{src.len});
    }
    for ([_]usize{ 24, 36 }) |li| {
        const lay = l.layers[li] orelse return error.MissingLoopLayer;
        var wa = try host.slice(gpa, li, .wq_a, c.rows, 2);
        defer wa.free(gpa);
        var wk = try host.slice(gpa, li, .wkv, c.rows, 2);
        defer wk.free(gpa);
        const got_b = try readBack(gpa, e.d, lay.wq_a_b, wa.b.len * 4);
        defer gpa.free(got_b);
        try r.expect(std.mem.eql(u8, got_b, std.mem.sliceAsBytes(wa.b)), "layer {d} wq_a B bytes differ", .{li});
        const got_a = try readBack(gpa, e.d, lay.in_a, dims.dim * 32 * 4);
        defer gpa.free(got_a);
        const expected = try gpa.alloc(f32, dims.dim * 32);
        defer gpa.free(expected);
        for (0..dims.dim) |row| {
            for (0..16) |j| {
                expected[j * dims.dim + row] = wa.a[row * 16 + j];
                expected[(16 + j) * dims.dim + row] = wk.a[row * 16 + j];
            }
        }
        try r.expect(std.mem.eql(u8, got_a, std.mem.sliceAsBytes(expected)), "layer {d} packed lora_a bytes differ", .{li});
    }
    for (l.pass_rings) |base| {
        const bytes = try readBack(gpa, e.d, base, sh.streams * ring);
        defer gpa.free(bytes);
        var nonzero = false;
        for (bytes) |b| if (b != 0) {
            nonzero = true;
            break;
        };
        try r.expect(!nonzero, "fresh pass rings are not zeroed", .{});
    }
    const key = try dsv41.loop_resident.stateKey(0x1234, &l, @intCast(c.rows), 2);
    try r.expect(key.adapter == host.digest and key.depth == 2 and key.rank == c.rows and key.world == 2, "bad resident state key", .{});
    var zero_arena = try dsv41.prompt.Arena.init(e.d, 0);
    defer zero_arena.deinit();
    const zero_dev = dsv41.loop_resident.Device{ .d = e.d, .stream = e.s, .arena = &zero_arena, .k = e.k };
    var z = try dsv41.loop_resident.upload(gpa, .zero, null, dims, zero_dev, sh);
    defer z.deinit(gpa);
    try r.expect(z.plan.weights == 0 and z.entry == null and z.pass_rings.len == 12, "zero-entry plan is not weightless", .{});
    try r.expect(zero_arena.used == z.plan.total(), "zero arena used {d} != plan total {d}", .{ zero_arena.used, z.plan.total() });
    const zero_key = try dsv41.loop_resident.stateKey(0x1234, &z, @intCast(c.rows), 2);
    try r.expect(zero_key.adapter == 0 and zero_key.depth == 2, "zero-entry state key carries an adapter", .{});
    for (z.pass_rings) |base| {
        const bytes = try readBack(gpa, e.d, base, sh.streams * ring);
        defer gpa.free(bytes);
        var nonzero = false;
        for (bytes) |b| if (b != 0) {
            nonzero = true;
            break;
        };
        try r.expect(!nonzero, "zero-entry pass rings are not zeroed", .{});
    }
    r.note("rank {d}: {d} weight bytes, {d} region bytes, {d} pass rings, entry/LoRA exact; zero region {d}", .{ c.rows, l.plan.weights, l.plan.region, l.pass_rings.len, z.plan.region });
}
