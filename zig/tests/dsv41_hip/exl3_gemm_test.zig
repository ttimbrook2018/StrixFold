//! GPU arithmetic numerics for k2=4/6 exl3.shared_gemm (bm 128/256) against an independent FP64 CPU reference.
const std = @import("std");
const gpu = @import("gpu");
const dsv41 = @import("dsv41");
const hip_load = dsv41.hip_load;
const exl3_linear = dsv41.exl3_linear;
const weights = dsv41.weights;

const had_scale: f64 = 0.08838834764831845; // 1 / sqrt(128)

fn mix(x0: u64) u64 {
    var x = x0 +% 0x9E3779B97F4A7C15;
    x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
    x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn f32ToBf16(f: f32) u16 {
    const u: u32 = @bitCast(f);
    return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

fn f16ToF64(h: u16) f64 {
    return @floatCast(@as(f16, @bitCast(h)));
}

fn fwht128(v: *[128]f64) void {
    var len: usize = 1;
    while (len < 128) : (len <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += len * 2) {
            for (0..len) |j| {
                const a = v[i + j];
                const b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}

/// Independent CPU MUL1 decode matching exl3.hip strips layout into W_q [K, N] fp16 bits.
fn cpuUnpackMul1(words: []const u32, k: usize, n: usize, k2: usize, out_w: []u16) void {
    const bits_per_val = k2 / 2;
    const tw: usize = 4 * k2;
    const tb: usize = 256 * bits_per_val;
    const kt_max = k / 16;
    const nt_max = n / 16;
    const stride_k = 8 * tw;
    const stride_nb = kt_max * stride_k;
    const c_mul: f16 = @bitCast(@as(u16, 0x1EEE));
    const c_add: f16 = @bitCast(@as(u16, 0xC931));
    for (0..kt_max) |kt| {
        for (0..nt_max) |nt| {
            const tile = words[kt * stride_k + (nt >> 3) * stride_nb + (nt & 7) * tw ..][0..tw];
            for (0..16) |r| {
                const h = r >> 3;
                const q = (r & 7) >> 1;
                const rem = r & 1;
                for (0..16) |c| {
                    const p = 32 * (c & 7) + 8 * q + 4 * (c >> 3) + 2 * h + rem;
                    const s = ((p + 1) * bits_per_val + tb - 16) % tb;
                    const wi = s >> 5;
                    const o: u5 = @intCast(s & 31);
                    const w0 = tile[wi];
                    const w1 = tile[(wi + 1) % tw];
                    const u32_win: u32 = if (o == 0) w0 else (w0 << o) | (w1 >> @intCast(32 - @as(u6, o)));
                    const state: u32 = u32_win >> 16;
                    const prod: u32 = state *% 0x83DCD12D;
                    const bsum: u16 = @intCast((prod & 0xff) + ((prod >> 8) & 0xff) + ((prod >> 16) & 0xff) + ((prod >> 24) & 0xff));
                    const hv: f16 = @bitCast(@as(u16, 0x6400) + bsum);
                    const val: f16 = @mulAdd(f16, hv, c_mul, c_add);
                    out_w[(kt * 16 + r) * n + nt * 16 + c] = @bitCast(val);
                }
            }
        }
    }
}

/// FP64 reference for y[row, :] = H128(((x[row, :] * suh) H128 / sqrt(128)) @ W_q) / sqrt(128) * svh.
fn cpuLinearRefRow(x_row: []const u16, suh: []const u16, wq: []const u16, svh: []const u16, k: usize, n: usize, xh_tmp: []f64, out_row: []f64) void {
    var b: usize = 0;
    while (b < k) : (b += 128) {
        var blk: [128]f64 = undefined;
        for (0..128) |j| blk[j] = @as(f64, bf16ToF32(x_row[b + j])) * f16ToF64(suh[b + j]);
        fwht128(&blk);
        for (0..128) |j| xh_tmp[b + j] = blk[j] * had_scale;
    }
    @memset(out_row, 0.0);
    for (0..k) |kk| {
        const xv = xh_tmp[kk];
        const wrow = wq[kk * n ..][0..n];
        for (0..n) |nn| out_row[nn] += xv * f16ToF64(wrow[nn]);
    }
    b = 0;
    while (b < n) : (b += 128) {
        var blk: [128]f64 = undefined;
        for (0..128) |j| blk[j] = out_row[b + j];
        fwht128(&blk);
        for (0..128) |j| out_row[b + j] = blk[j] * had_scale * f16ToF64(svh[b + j]);
    }
}

const BoundK46 = struct {
    rot_in: gpu.Function,
    unpack: [17]?gpu.Function = @splat(null),
    shared_gemm: [17][2]?gpu.Function = @splat(@splat(null)),
};

fn bindK46(kit: *const gpu.Kit) !BoundK46 {
    var b: BoundK46 = .{ .rot_in = undefined };
    const p = hip_load.params;
    var found_rot = false;
    for (kit.entries, 0..) |*e, i| {
        if (std.mem.eql(u8, e.k.id, "exl3.rot_in")) {
            b.rot_in = (try gpu.Kernel("exl3.rot_in", p.Exl3RotIn).bindIndex(kit, i)).f;
            found_rot = true;
        } else if (std.mem.eql(u8, e.k.id, "exl3.unpack")) {
            const k2: usize = @intCast(e.k.spec.map.get("k2") orelse continue);
            const cb: usize = @intCast(e.k.spec.map.get("cb") orelse continue);
            if (cb == 2 and k2 <= 16) b.unpack[k2] = (try gpu.Kernel("exl3.unpack", p.Exl3Unpack).bindIndex(kit, i)).f;
        } else if (std.mem.eql(u8, e.k.id, "exl3.shared_gemm")) {
            const k2: usize = @intCast(e.k.spec.map.get("k2") orelse continue);
            const cb: usize = @intCast(e.k.spec.map.get("cb") orelse continue);
            const bm: usize = @intCast(e.k.spec.map.get("bm") orelse continue);
            if (cb == 2 and k2 <= 16 and (bm == 128 or bm == 256)) {
                b.shared_gemm[k2][if (bm == 256) 1 else 0] = (try gpu.Kernel("exl3.shared_gemm", p.Exl3Gemm).bindIndex(kit, i)).f;
            }
        }
    }
    if (!found_rot) return error.MissingKernel;
    return b;
}

const SyntheticLin = struct {
    k: usize,
    n: usize,
    k2: usize,
    words_h: []u32,
    suh_h: []u16,
    svh_h: []u16,
    words_d: gpu.DeviceBuffer,
    suh_d: gpu.DeviceBuffer,
    svh_d: gpu.DeviceBuffer,

    fn init(gpa: std.mem.Allocator, d: *const gpu.Driver, k: usize, n: usize, k2: usize, seed: u64) !SyntheticLin {
        const n_words = (n / 128) * (k / 16) * 8 * (4 * k2);
        const words_h = try gpa.alloc(u32, n_words);
        errdefer gpa.free(words_h);
        for (words_h, 0..) |*w, i| w.* = @truncate(mix(seed ^ (i *% 0x9e3779b1)));
        const suh_h = try gpa.alloc(u16, k);
        errdefer gpa.free(suh_h);
        for (suh_h, 0..) |*v, i| v.* = if ((mix(seed + 17 + i) & 1) == 0) 0x3c00 else 0xbc00;
        const svh_h = try gpa.alloc(u16, n);
        errdefer gpa.free(svh_h);
        for (svh_h, 0..) |*v, i| {
            const r = @as(f32, @floatFromInt(@as(i32, @intCast(mix(seed + 99 + i) % 1000)) - 500)) / 500.0;
            const s: f16 = @floatCast(if (r >= 0) 0.5 + r else -0.5 + r);
            v.* = @bitCast(s);
        }
        var words_d = try gpu.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(words_h));
        errdefer words_d.free();
        var suh_d = try gpu.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(suh_h));
        errdefer suh_d.free();
        var svh_d = try gpu.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(svh_h));
        errdefer svh_d.free();
        return .{ .k = k, .n = n, .k2 = k2, .words_h = words_h, .suh_h = suh_h, .svh_h = svh_h, .words_d = words_d, .suh_d = suh_d, .svh_d = svh_d };
    }

    fn deinit(self: *SyntheticLin, gpa: std.mem.Allocator) void {
        self.svh_d.free();
        self.suh_d.free();
        self.words_d.free();
        gpa.free(self.svh_h);
        gpa.free(self.suh_h);
        gpa.free(self.words_h);
    }

    fn asLinear(self: *const SyntheticLin) weights.Linear {
        return .{ .words = self.words_d.ptr, .suh = self.suh_d.ptr, .svh = self.svh_d.ptr, .k = @intCast(self.k), .n = @intCast(self.n), .k2 = @intCast(self.k2) };
    }
};

fn launchRotIn(f: gpu.Function, s: gpu.Stream, x: u64, ldx: usize, suh: u64, xh: u64, m: usize, k: usize) !void {
    var args: gpu.Args = .{};
    args.add(x);
    args.add(@as(c_int, 1));
    args.add(@as(c_longlong, @intCast(ldx)));
    args.add(suh);
    args.add(xh);
    args.add(@as(c_int, @intCast(k)));
    try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast((k / 128 + 3) / 4), .y = @intCast(m) }, .block = .{ .x = 128 } }, s, &args);
}

fn launchGemm(f: gpu.Function, s: gpu.Stream, l: weights.Linear, xh: u64, out: u64, os: usize, m: usize, bm: usize, out_f32: bool) !void {
    const st = exl3_linear.strides(l);
    var args: gpu.Args = .{};
    args.add(xh);
    args.add(l.words);
    args.add(@as(i64, st[0]));
    args.add(@as(i64, st[1]));
    args.add(l.svh);
    args.add(out);
    args.add(@as(i64, @intCast(os)));
    args.add(@as(c_int, @intCast(m)));
    args.add(@as(c_int, @intCast(l.k)));
    args.add(@as(c_int, @intCast(l.n)));
    args.add(@as(c_int, @intFromBool(out_f32)));
    try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast((l.n / 128) * ((m + bm - 1) / bm)) }, .block = .{ .x = 256 } }, s, &args);
}

fn fillRandomBf16(buf: []u16, seed: u64) void {
    for (buf, 0..) |*v, i| {
        const a = @as(f32, @floatFromInt(@as(i32, @intCast(mix(seed +% i *% 3) % 2001)) - 1000)) / 1000.0;
        const b = @as(f32, @floatFromInt(@as(i32, @intCast(mix(seed +% i *% 3 + 1) % 2001)) - 1000)) / 1000.0;
        v.* = f32ToBf16((a + b) * 0.5);
    }
}

pub fn check(r: anytype, e: anytype) !void {
    const gpa = e.gpa;
    const bk = try bindK46(e.kit);
    for ([_]usize{ 4, 6 }) |k2| {
        try r.expect(bk.unpack[k2] != null, "missing exl3.unpack k2={d}", .{k2});
        try r.expect(bk.shared_gemm[k2][0] != null and bk.shared_gemm[k2][1] != null, "missing exl3.shared_gemm k2={d}", .{k2});
    }

    var worst_nrmse_f32: f64 = 0;
    var worst_nrmse_bf16: f64 = 0;
    var worst_nrmse_bf16_stored: f64 = 0;
    var cases_checked: usize = 0;

    // 1. Exhaustive FP64 reference + bit-exact m128==m256 + unpack cross-check on K=256, N=256, os=288.
    for ([_]usize{ 4, 6 }) |k2| {
        const k: usize = 256;
        const n: usize = 256;
        const os: usize = n + 32;
        var sl = try SyntheticLin.init(gpa, e.d, k, n, k2, 0x1000 + k2);
        defer sl.deinit(gpa);
        const lin = sl.asLinear();

        const wq_cpu = try gpa.alloc(u16, k * n);
        defer gpa.free(wq_cpu);
        cpuUnpackMul1(sl.words_h, k, n, k2, wq_cpu);
        var dw = try gpu.DeviceBuffer.alloc(e.d, k * n * 2);
        defer dw.free();
        const st = exl3_linear.strides(lin);
        var ua: gpu.Args = .{};
        ua.add(lin.words);
        ua.add(dw.ptr);
        ua.add(@as(c_int, @intCast(n)));
        ua.add(@as(i64, st[0]));
        ua.add(@as(i64, st[1]));
        try gpu.launch.launch(bk.unpack[k2].?, .{ .grid = .{ .x = @intCast(n / 16), .y = @intCast(k / 16) }, .block = .{ .x = 32 } }, e.s, &ua);
        try e.s.synchronize();
        const wq_gpu = try gpa.alloc(u16, k * n);
        defer gpa.free(wq_gpu);
        try dw.download(0, std.mem.sliceAsBytes(wq_gpu));
        var unpack_diff: usize = 0;
        for (wq_cpu, wq_gpu) |a, b| unpack_diff += @intFromBool(a != b);
        try r.expect(unpack_diff == 0, "k2={d} cpuUnpackMul1 vs GPU exl3.unpack diff={d}", .{ k2, unpack_diff });

        const xh_tmp = try gpa.alloc(f64, k);
        defer gpa.free(xh_tmp);
        const ref_row = try gpa.alloc(f64, n);
        defer gpa.free(ref_row);

        for ([_]usize{ 1, 17, 127, 128, 129, 255, 256, 257, 385, 640 }) |m| {
            const x_h = try gpa.alloc(u16, m * k);
            defer gpa.free(x_h);
            fillRandomBf16(x_h, 0x20000 + k2 * 1000 + m);
            var dx = try gpu.DeviceBuffer.fromHost(e.d, std.mem.sliceAsBytes(x_h));
            defer dx.free();
            var dxh = try gpu.DeviceBuffer.alloc(e.d, m * k * 2);
            defer dxh.free();
            try launchRotIn(bk.rot_in, e.s, dx.ptr, k, lin.suh, dxh.ptr, m, k);

            var df0 = try gpu.DeviceBuffer.alloc(e.d, m * os * 4);
            defer df0.free();
            var df1 = try gpu.DeviceBuffer.alloc(e.d, m * os * 4);
            defer df1.free();
            try df0.fill8(0xA5, e.s.handle);
            try df1.fill8(0x5A, e.s.handle);
            try launchGemm(bk.shared_gemm[k2][0].?, e.s, lin, dxh.ptr, df0.ptr, os, m, 128, true);
            try launchGemm(bk.shared_gemm[k2][1].?, e.s, lin, dxh.ptr, df1.ptr, os, m, 256, true);
            var db0 = try gpu.DeviceBuffer.alloc(e.d, m * os * 2);
            defer db0.free();
            var db1 = try gpu.DeviceBuffer.alloc(e.d, m * os * 2);
            defer db1.free();
            try db0.fill8(0xA5, e.s.handle);
            try db1.fill8(0x5A, e.s.handle);
            try launchGemm(bk.shared_gemm[k2][0].?, e.s, lin, dxh.ptr, db0.ptr, os, m, 128, false);
            try launchGemm(bk.shared_gemm[k2][1].?, e.s, lin, dxh.ptr, db1.ptr, os, m, 256, false);
            try e.s.synchronize();

            const f0 = try gpa.alloc(f32, m * os);
            defer gpa.free(f0);
            const f1 = try gpa.alloc(f32, m * os);
            defer gpa.free(f1);
            const b0 = try gpa.alloc(u16, m * os);
            defer gpa.free(b0);
            const b1 = try gpa.alloc(u16, m * os);
            defer gpa.free(b1);
            try df0.download(0, std.mem.sliceAsBytes(f0));
            try df1.download(0, std.mem.sliceAsBytes(f1));
            try db0.download(0, std.mem.sliceAsBytes(b0));
            try db1.download(0, std.mem.sliceAsBytes(b1));

            var tile_diff_f32: usize = 0;
            var tile_diff_bf16: usize = 0;
            var guard_bad: usize = 0;
            var se_f32: f64 = 0;
            var se_bf: f64 = 0;
            var se_bf_st: f64 = 0;
            var sr: f64 = 0;
            for (0..m) |row| {
                cpuLinearRefRow(x_h[row * k ..][0..k], sl.suh_h, wq_cpu, sl.svh_h, k, n, xh_tmp, ref_row);
                for (0..n) |col| {
                    const idx = row * os + col;
                    if (@as(u32, @bitCast(f0[idx])) != @as(u32, @bitCast(f1[idx]))) tile_diff_f32 += 1;
                    if (b0[idx] != b1[idx]) tile_diff_bf16 += 1;
                    try r.expect(std.math.isFinite(f0[idx]), "non-finite f32 at k2={d} m={d}", .{ k2, m });
                    const rv = ref_row[col];
                    const df = @as(f64, f0[idx]) - rv;
                    const bv = @as(f64, bf16ToF32(b0[idx]));
                    const db = bv - rv;
                    const db_st = bv - @as(f64, bf16ToF32(f32ToBf16(@floatCast(rv))));
                    se_f32 += df * df;
                    se_bf += db * db;
                    se_bf_st += db_st * db_st;
                    sr += rv * rv;
                }
                for (n..os) |col| {
                    if (@as(u32, @bitCast(f0[row * os + col])) != 0xA5A5A5A5) guard_bad += 1;
                    if (@as(u32, @bitCast(f1[row * os + col])) != 0x5A5A5A5A) guard_bad += 1;
                    if (b0[row * os + col] != 0xA5A5) guard_bad += 1;
                    if (b1[row * os + col] != 0x5A5A) guard_bad += 1;
                }
            }
            const nrmse_f32 = @sqrt(se_f32 / @max(sr, 1e-30));
            const nrmse_bf = @sqrt(se_bf / @max(sr, 1e-30));
            const nrmse_bf_st = @sqrt(se_bf_st / @max(sr, 1e-30));
            worst_nrmse_f32 = @max(worst_nrmse_f32, nrmse_f32);
            worst_nrmse_bf16 = @max(worst_nrmse_bf16, nrmse_bf);
            worst_nrmse_bf16_stored = @max(worst_nrmse_bf16_stored, nrmse_bf_st);
            try r.expect(tile_diff_f32 == 0 and tile_diff_bf16 == 0, "k2={d} m={d} m128!=m256 f32={d} bf16={d}", .{ k2, m, tile_diff_f32, tile_diff_bf16 });
            try r.expect(guard_bad == 0, "k2={d} m={d} stride padding clobbered={d}", .{ k2, m, guard_bad });
            try r.expect(nrmse_f32 <= 1e-3, "k2={d} m={d} f32 nrmse={e}", .{ k2, m, nrmse_f32 });
            try r.expect(nrmse_bf <= 3.5e-3, "k2={d} m={d} bf16 nrmse={e}", .{ k2, m, nrmse_bf });
            cases_checked += 1;
        }
    }

    // 2. Realistic TP2 shapes (5120x1152 and 1152x5120): f32+bf16 m128==m256, stride guards, 6-row sampled FP64 NRMSE.
    const real_shapes = [_][3]usize{ .{ 5120, 1152, 640 }, .{ 1152, 5120, 385 } };
    for ([_]usize{ 4, 6 }) |k2| {
        for (real_shapes) |sh| {
            const k = sh[0];
            const n = sh[1];
            const m = sh[2];
            const os = n + 32;
            var sl = try SyntheticLin.init(gpa, e.d, k, n, k2, 0x90000 + k2 * 100 + k);
            defer sl.deinit(gpa);
            const lin = sl.asLinear();
            const wq_cpu = try gpa.alloc(u16, k * n);
            defer gpa.free(wq_cpu);
            cpuUnpackMul1(sl.words_h, k, n, k2, wq_cpu);
            const x_h = try gpa.alloc(u16, m * k);
            defer gpa.free(x_h);
            fillRandomBf16(x_h, 0xA0000 + k2 * 100 + k);
            var dx = try gpu.DeviceBuffer.fromHost(e.d, std.mem.sliceAsBytes(x_h));
            defer dx.free();
            var dxh = try gpu.DeviceBuffer.alloc(e.d, m * k * 2);
            defer dxh.free();
            try launchRotIn(bk.rot_in, e.s, dx.ptr, k, lin.suh, dxh.ptr, m, k);

            var df0 = try gpu.DeviceBuffer.alloc(e.d, m * os * 4);
            defer df0.free();
            var df1 = try gpu.DeviceBuffer.alloc(e.d, m * os * 4);
            defer df1.free();
            var db0 = try gpu.DeviceBuffer.alloc(e.d, m * os * 2);
            defer db0.free();
            var db1 = try gpu.DeviceBuffer.alloc(e.d, m * os * 2);
            defer db1.free();
            try df0.fill8(0xA5, e.s.handle);
            try df1.fill8(0x5A, e.s.handle);
            try db0.fill8(0xA5, e.s.handle);
            try db1.fill8(0x5A, e.s.handle);
            try launchGemm(bk.shared_gemm[k2][0].?, e.s, lin, dxh.ptr, df0.ptr, os, m, 128, true);
            try launchGemm(bk.shared_gemm[k2][1].?, e.s, lin, dxh.ptr, df1.ptr, os, m, 256, true);
            try launchGemm(bk.shared_gemm[k2][0].?, e.s, lin, dxh.ptr, db0.ptr, os, m, 128, false);
            try launchGemm(bk.shared_gemm[k2][1].?, e.s, lin, dxh.ptr, db1.ptr, os, m, 256, false);
            try e.s.synchronize();

            const f0 = try gpa.alloc(f32, m * os);
            defer gpa.free(f0);
            const f1 = try gpa.alloc(f32, m * os);
            defer gpa.free(f1);
            const b0 = try gpa.alloc(u16, m * os);
            defer gpa.free(b0);
            const b1 = try gpa.alloc(u16, m * os);
            defer gpa.free(b1);
            try df0.download(0, std.mem.sliceAsBytes(f0));
            try df1.download(0, std.mem.sliceAsBytes(f1));
            try db0.download(0, std.mem.sliceAsBytes(b0));
            try db1.download(0, std.mem.sliceAsBytes(b1));

            var diff: usize = 0;
            var guard_bad: usize = 0;
            for (0..m) |row| {
                for (0..n) |col| {
                    const idx = row * os + col;
                    diff += @intFromBool(@as(u32, @bitCast(f0[idx])) != @as(u32, @bitCast(f1[idx])));
                    diff += @intFromBool(b0[idx] != b1[idx]);
                }
                for (n..os) |col| {
                    const idx = row * os + col;
                    guard_bad += @intFromBool(@as(u32, @bitCast(f0[idx])) != 0xA5A5A5A5);
                    guard_bad += @intFromBool(@as(u32, @bitCast(f1[idx])) != 0x5A5A5A5A);
                    guard_bad += @intFromBool(b0[idx] != 0xA5A5);
                    guard_bad += @intFromBool(b1[idx] != 0x5A5A);
                }
            }
            try r.expect(diff == 0, "real shape k2={d} {d}x{d} m={d} m128!=m256 diff={d}", .{ k2, k, n, m, diff });
            try r.expect(guard_bad == 0, "real shape k2={d} {d}x{d} guard_bad={d}", .{ k2, k, n, guard_bad });

            const xh_tmp = try gpa.alloc(f64, k);
            defer gpa.free(xh_tmp);
            const ref_row = try gpa.alloc(f64, n);
            defer gpa.free(ref_row);
            var se_f32: f64 = 0;
            var se_bf: f64 = 0;
            var sr: f64 = 0;
            for ([_]usize{ 0, 127, 128, 255, 256, m - 1 }) |row| {
                cpuLinearRefRow(x_h[row * k ..][0..k], sl.suh_h, wq_cpu, sl.svh_h, k, n, xh_tmp, ref_row);
                for (0..n) |col| {
                    const idx = row * os + col;
                    const rv = ref_row[col];
                    const d0 = @as(f64, f0[idx]) - rv;
                    const db = @as(f64, bf16ToF32(b0[idx])) - rv;
                    se_f32 += d0 * d0;
                    se_bf += db * db;
                    sr += rv * rv;
                }
            }
            const nrmse_f32 = @sqrt(se_f32 / @max(sr, 1e-30));
            const nrmse_bf = @sqrt(se_bf / @max(sr, 1e-30));
            worst_nrmse_f32 = @max(worst_nrmse_f32, nrmse_f32);
            worst_nrmse_bf16 = @max(worst_nrmse_bf16, nrmse_bf);
            try r.expect(nrmse_f32 <= 1e-3, "real shape k2={d} {d}x{d} f32 nrmse={e}", .{ k2, k, n, nrmse_f32 });
            try r.expect(nrmse_bf <= 3.5e-3, "real shape k2={d} {d}x{d} bf16 nrmse={e}", .{ k2, k, n, nrmse_bf });
            cases_checked += 1;
        }
    }

    r.note("4 k4/k6 shared_gemm kernels ({d} cases): unpack 0 diff, m128==m256 0 diff, guards 0, max nrmse f32={e:.2} bf16={e:.2} (vs bf16-ref {e:.2})", .{ cases_checked, worst_nrmse_f32, worst_nrmse_bf16, worst_nrmse_bf16_stored });
}
