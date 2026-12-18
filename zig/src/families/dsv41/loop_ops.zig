//! R5-A loop-adapter GPU launchers and the host references that replay their exact reduction order (PR 3/PR 7).
//! hip_load.zig binds the six loop.* kernels from the native kit; the kernels themselves are loop.hip. The
//! references here are deliberately separate from loop_reference.zig's serial oracle math: they model the GPU's
//! 256-lane partials, xor trees, wave-order sums, and increasing-input-order FMA so a GPU test can compare bits,
//! while the serial references keep checking independently generated fixtures.
const std = @import("std");
const gpu = @import("gpu");
const lr = @import("loop_reference.zig");

pub const lora_rank = 16;
pub const entry_rank = 128;
pub const max_entry_d = 5120;
/// Columns of lora_a's output a workgroup computes: the grid's z dimension splits C (16 or 32) into 8 or 16 tiles,
/// filling the CUs at decode's small row counts with the same per-column reduction order.
pub const lora_a_cols = 2;
/// Rows of lora_b a workgroup tiles while reading B once per output column (bit-exact per-row FMA order).
pub const lora_b_rows = 8;

/// The t of a packed [A1 | A2] lora_a (C = 32): half 0 -> A1's rank columns, half 1 -> A2's; read with t_ld = 32.
pub fn packedHalf(t: u64, half: u1) u64 {
    return t + @as(u64, half) * lora_rank * 4;
}

/// The same half of a packed bf16 t [rows, 2*rank] (the fused path's A operand, rank bf16 elements each half).
pub fn packedHalfBf16(t: u64, half: u1) u64 {
    return t + @as(u64, half) * lora_rank * 2;
}

pub const XKind = enum(i32) { bf16 = 0, f32 = 1 };
pub const OutKind = enum(i32) { bf16 = 0, f32 = 1, local_bf16 = 2 };
/// A LoRA operand's layout: f32 A [k, c] / B [r, n] (the reference upload), or the fused path's transposed bf16
/// A^T [c, k] / pre-scaled B^T [n, r] (the same buffers hipBLAS reads: one upload serves both paths).
pub const WKind = enum(i32) { f32 = 0, bf16_t = 1, f32_t = 2 };

/// Field-for-field parameter lists of loop.hip's extern "C" kernels (u64: a device address).
pub const params = struct {
    pub const LoraA = extern struct {
        x: u64,
        ldx: i64,
        x_kind: i32,
        a: u64,
        k: i32,
        c: i32,
        t: u64,
        r: i32,
        g: i32,
        x_gstride: i64,
        a_gstride: i64,
        a_kind: i32,
    };
    pub const LoraB = extern struct {
        t: u64,
        t_ld: i32,
        b: u64,
        n: i32,
        scale: f32,
        out: u64,
        ldo: i64,
        out_kind: i32,
        r: i32,
        g: i32,
        t_gstride: i64,
        b_gstride: i64,
        o_gstride: i64,
        b_kind: i32,
    };
    pub const EntryMid = extern struct {
        anchor: u64,
        s: u64,
        a: u64,
        mid: u64,
        stat: u64,
        rs: i32,
        d: i32,
    };
    pub const EntryOut = extern struct {
        anchor: u64,
        s: u64,
        stat: u64,
        mid: u64,
        b: u64,
        gs: u64,
        gm: u64,
        out: u64,
        r: i32,
        hc: i32,
        d: i32,
    };
    pub const EntryPrep = extern struct {
        anchor: u64,
        s: u64,
        x: u64,
        stat: u64,
        rs: i32,
        d: i32,
    };
    pub const EntryApply = extern struct {
        anchor: u64,
        s: u64,
        stat: u64,
        delta: u64,
        gs: u64,
        gm: u64,
        out: u64,
        rs: i32,
        hc: i32,
        d: i32,
    };
    pub const ReduceAdd = extern struct {
        base: u64,
        delta0: u64,
        delta1: u64,
        out: u64,
        count: u64,
    };
    pub const LoopCd = extern struct {
        final: u64,
        ref: u64,
        out: u64,
        omega: f32,
        rs: i32,
        d: i32,
    };
};

/// The bound kernels (hip_load.loop). `module`/`kit_owned` are not needed: the kit owns the code objects.
pub const Kernels = struct {
    lora_a: gpu.Function,
    lora_b: gpu.Function,
    entry_mid: gpu.Function,
    entry_out: gpu.Function,
    entry_prep: gpu.Function,
    entry_apply: gpu.Function,
    reduce_add: gpu.Function,
    loop_cd: gpu.Function,
};

pub const LoraA = struct {
    x: u64,
    ldx: usize,
    x_kind: XKind,
    a: u64,
    k: usize,
    c: usize,
    t: u64,
    rows: usize,
    groups: usize = 1,
    x_gstride: usize = 0,
    a_gstride: usize = 0,
    a_kind: WKind = .f32,
};

pub const LoraB = struct {
    t: u64,
    t_ld: usize,
    b: u64,
    n: usize,
    scale: f32,
    out: u64,
    ldo: usize,
    out_kind: OutKind,
    rows: usize,
    groups: usize = 1,
    t_gstride: usize = 0,
    b_gstride: usize = 0,
    o_gstride: usize = 0,
    b_kind: WKind = .f32,
};

pub const EntryW = struct { gs: u64, gm: u64, a: u64, b: u64 };

fn i32v(v: usize) !i32 {
    return if (v <= std.math.maxInt(i32)) @intCast(v) else error.LoopShape;
}

fn i64v(v: usize) !i64 {
    return if (v <= std.math.maxInt(i64)) @intCast(v) else error.LoopShape;
}

/// tf_ds_loop_lora_a: grid (ceil(rows / 4), groups, C / lora_a_cols), block 256.
pub fn loraA(k: *const Kernels, s: gpu.Stream, p: LoraA) !void {
    if (p.rows == 0) return;
    if (p.c != 16 and p.c != 32) return error.BadLoraColumns;
    if (p.k == 0 or p.groups == 0 or p.groups > 65535) return error.LoopShape;
    var a: gpu.Args = .{};
    a.add(p.x);
    a.add(try i64v(p.ldx));
    a.add(@as(i32, @backingInt(p.x_kind)));
    a.add(p.a);
    a.add(try i32v(p.k));
    a.add(try i32v(p.c));
    a.add(p.t);
    a.add(try i32v(p.rows));
    a.add(try i32v(p.groups));
    a.add(try i64v(p.x_gstride));
    a.add(try i64v(p.a_gstride));
    a.add(@as(i32, @backingInt(p.a_kind)));
    try gpu.launch.launch(k.lora_a, .{ .grid = .{ .x = @intCast((p.rows + 3) / 4), .y = @intCast(p.groups), .z = @intCast(p.c / lora_a_cols) }, .block = .{ .x = 256 } }, s, &a);
}

/// tf_ds_loop_lora_b: grid (ceil(n / 256), ceil(rows / lora_b_rows), groups), block 256.
pub fn loraB(k: *const Kernels, s: gpu.Stream, p: LoraB) !void {
    if (p.rows == 0) return;
    if ((p.rows + lora_b_rows - 1) / lora_b_rows > 65535 or p.groups == 0 or p.groups > 65535 or p.n == 0) return error.LoopShape;
    if (p.t_ld < lora_rank) return error.LoopShape;
    var a: gpu.Args = .{};
    a.add(p.t);
    a.add(try i32v(p.t_ld));
    a.add(p.b);
    a.add(try i32v(p.n));
    a.add(p.scale);
    a.add(p.out);
    a.add(try i64v(p.ldo));
    a.add(@as(i32, @backingInt(p.out_kind)));
    a.add(try i32v(p.rows));
    a.add(try i32v(p.groups));
    a.add(try i64v(p.t_gstride));
    a.add(try i64v(p.b_gstride));
    a.add(try i64v(p.o_gstride));
    a.add(@as(i32, @backingInt(p.b_kind)));
    try gpu.launch.launch(k.lora_b, .{ .grid = .{ .x = @intCast((p.n + 255) / 256), .y = @intCast((p.rows + lora_b_rows - 1) / lora_b_rows), .z = @intCast(p.groups) }, .block = .{ .x = 256 } }, s, &a);
}

/// tf_ds_loop_entry_mid over `rs = rows * hc` row-streams: grid rs, block 128.
pub fn entryMid(k: *const Kernels, s: gpu.Stream, anchor: u64, sv: u64, a: u64, mid: u64, stat: u64, rs: usize, d: usize) !void {
    if (rs == 0) return;
    if (d == 0 or d > max_entry_d) return error.BadEntryWidth;
    var args: gpu.Args = .{};
    args.add(anchor);
    args.add(sv);
    args.add(a);
    args.add(mid);
    args.add(stat);
    args.add(try i32v(rs));
    args.add(try i32v(d));
    try gpu.launch.launch(k.entry_mid, .{ .grid = .{ .x = @intCast(rs) }, .block = .{ .x = entry_rank } }, s, &args);
}

/// tf_ds_loop_entry_out: grid (rows * hc, ceil(d / 256)), block 256. out must not alias anchor or s.
pub fn entryOut(k: *const Kernels, s: gpu.Stream, anchor: u64, sv: u64, stat: u64, mid: u64, b: u64, gs: u64, gm: u64, out: u64, rows: usize, hc: usize, d: usize) !void {
    if (rows == 0) return;
    if (d == 0 or d > max_entry_d or hc == 0) return error.BadEntryWidth;
    if (out == anchor or out == sv) return error.EntryInPlace;
    const rs = rows * hc;
    var args: gpu.Args = .{};
    for ([_]u64{ anchor, sv, stat, mid, b, gs, gm, out }) |v| args.add(v);
    args.add(try i32v(rows));
    args.add(try i32v(hc));
    args.add(try i32v(d));
    try gpu.launch.launch(k.entry_out, .{ .grid = .{ .x = @intCast(rs), .y = @intCast((d + 255) / 256) }, .block = .{ .x = 256 } }, s, &args);
}

/// Both entry halves; mid [rows*hc, 128] and stat [rows*hc, 4] are caller scratch.
pub fn entry(k: *const Kernels, s: gpu.Stream, anchor: u64, sv: u64, e: EntryW, mid: u64, stat: u64, out: u64, rows: usize, hc: usize, d: usize) !void {
    try entryMid(k, s, anchor, sv, e.a, mid, stat, rows * hc, d);
    try entryOut(k, s, anchor, sv, stat, mid, e.b, e.gs, e.gm, out, rows, hc, d);
}

/// tf_ds_loop_entry_prep over `rs` row-streams: grid rs, block 128. Writes normalized [ns | na] rows fp32 [rs, 2D].
pub fn entryPrep(k: *const Kernels, s: gpu.Stream, anchor: u64, sv: u64, x: u64, stat: u64, rs: usize, d: usize) !void {
    if (rs == 0) return;
    if (d == 0 or d > max_entry_d) return error.BadEntryWidth;
    var args: gpu.Args = .{};
    args.add(anchor);
    args.add(sv);
    args.add(x);
    args.add(stat);
    args.add(try i32v(rs));
    args.add(try i32v(d));
    try gpu.launch.launch(k.entry_prep, .{ .grid = .{ .x = @intCast(rs) }, .block = .{ .x = 128 } }, s, &args);
}

/// tf_ds_loop_entry_apply over `rs` row-streams with the Sgemm delta [rs, D] fp32: grid (rs, ceil(D/256)), block 256.
pub fn entryApply(k: *const Kernels, s: gpu.Stream, anchor: u64, sv: u64, stat: u64, delta: u64, gs: u64, gm: u64, out: u64, rs: usize, hc: usize, d: usize) !void {
    if (rs == 0) return;
    if (d == 0 or d > max_entry_d or hc == 0) return error.BadEntryWidth;
    var args: gpu.Args = .{};
    for ([_]u64{ anchor, sv, stat, delta, gs, gm, out }) |v| args.add(v);
    args.add(try i32v(rs));
    args.add(try i32v(hc));
    args.add(try i32v(d));
    try gpu.launch.launch(k.entry_apply, .{ .grid = .{ .x = @intCast(rs), .y = @intCast((d + 255) / 256) }, .block = .{ .x = 256 } }, s, &args);
}

/// out = bf16(base + bf16(delta0 + delta1)); grid-stride 256-thread blocks, at most 65535 blocks.
pub fn reduceAdd(k: *const Kernels, s: gpu.Stream, base: u64, delta0: u64, delta1: u64, out: u64, count: usize) !void {
    if (count == 0) return;
    var args: gpu.Args = .{};
    args.add(base);
    args.add(delta0);
    args.add(delta1);
    args.add(out);
    args.add(@as(u64, count));
    try gpu.launch.launch(k.reduce_add, .{ .grid = .{ .x = @intCast(@min((count + 255) / 256, 65535)) }, .block = .{ .x = 256 } }, s, &args);
}

/// loop_cd over `rs = rows * hc` independent row-streams: grid rs, block 128. out may alias final, not ref.
pub fn loopCd(k: *const Kernels, s: gpu.Stream, final: u64, ref: u64, out: u64, omega: f32, rs: usize, d: usize) !void {
    if (rs == 0) return;
    if (d == 0 or d > max_entry_d) return error.BadLoopCdWidth;
    if (out == ref) return error.LoopCdInPlace;
    var args: gpu.Args = .{};
    for ([_]u64{ final, ref, out }) |v| args.add(v);
    args.add(omega);
    args.add(try i32v(rs));
    args.add(try i32v(d));
    try gpu.launch.launch(k.loop_cd, .{ .grid = .{ .x = @intCast(rs) }, .block = .{ .x = 128 } }, s, &args);
}

// -- host references: the kernels' exact arithmetic

fn blockSum128(v: *const [128]f32) f32 {
    var red: [4]f32 = undefined;
    for (0..4) |w| {
        var old: [32]f32 = undefined;
        var next: [32]f32 = undefined;
        for (0..32) |lane| old[lane] = v[w * 32 + lane];
        for ([_]usize{ 16, 8, 4, 2, 1 }) |off| {
            for (0..32) |lane| next[lane] = old[lane] + old[lane ^ off];
            old = next;
        }
        red[w] = old[0];
    }
    return ((red[0] + red[1]) + red[2]) + red[3];
}

pub fn kernelLoraA(
    x: lr.XIn,
    ldx: usize,
    a: []const f32,
    k: usize,
    c: usize,
    t: []f32,
    rows: usize,
    groups: usize,
    x_gstride: usize,
    a_gstride: usize,
) !void {
    if (c != 16 and c != 32) return error.BadLoraColumns;
    for (0..groups) |g| {
        var r0: usize = 0;
        while (r0 < rows) : (r0 += 4) {
            // [warp][lane][row-in-tile][column]: each thread's FMA partials, then the xor trees and wave sums.
            var staged: [8][32][4][32]f32 = undefined;
            for (0..256) |tid| {
                const lane = tid & 31;
                const warp = tid >> 5;
                var acc = std.mem.zeroes([4][32]f32);
                var kk = tid;
                while (kk < k) : (kk += 256) {
                    var xv: [4]f32 = undefined;
                    for (0..4) |i| xv[i] = if (r0 + i < rows)
                        x.at((r0 + i) * ldx + g * x_gstride + kk)
                    else
                        0;
                    for (0..c) |col| {
                        const av = a[g * a_gstride + kk * c + col];
                        for (0..4) |i| acc[i][col] = @mulAdd(f32, xv[i], av, acc[i][col]);
                    }
                }
                for (0..4) |i| {
                    for (0..c) |col| {
                        staged[warp][lane][i][col] = acc[i][col];
                    }
                }
            }
            for (0..4) |i| {
                for (0..c) |col| {
                    var warp_sums: [8]f32 = undefined;
                    for (0..8) |w| {
                        var old: [32]f32 = undefined;
                        var next: [32]f32 = undefined;
                        for (0..32) |lane| old[lane] = staged[w][lane][i][col];
                        for ([_]usize{ 16, 8, 4, 2, 1 }) |off| {
                            for (0..32) |lane| next[lane] = old[lane] + old[lane ^ off];
                            old = next;
                        }
                        warp_sums[w] = old[0];
                    }
                    var sum = warp_sums[0];
                    for (1..8) |w| {
                        sum += warp_sums[w];
                    }
                    if (r0 + i < rows) {
                        t[(g * rows + r0 + i) * c + col] = sum;
                    }
                }
            }
        }
    }
}

pub const KernelOut = union(enum) {
    bf16: []u16,
    f32: []f32,
    local_bf16: []u16,
};

pub fn kernelLoraB(
    t: []const f32,
    t_ld: usize,
    b: []const f32,
    r: usize,
    n: usize,
    scale: f32,
    out: KernelOut,
    ldo: usize,
    rows: usize,
    groups: usize,
    t_gstride: usize,
    b_gstride: usize,
    o_gstride: usize,
) !void {
    if (r != lora_rank) return error.BadLoraRank;
    for (0..groups) |g| for (0..rows) |row| for (0..n) |col| {
        var z: f32 = 0;
        for (0..lora_rank) |i| z = @mulAdd(f32, t[g * t_gstride + row * t_ld + i], b[g * b_gstride + i * n + col], z);
        const v = z * scale;
        const at = g * o_gstride + row * ldo + col;
        switch (out) {
            .bf16 => |ob| ob[at] = lr.f32ToBf16(lr.bf16ToF32(ob[at]) + lr.bf16ToF32(lr.f32ToBf16(v))),
            .f32 => |of| of[at] = of[at] + v,
            .local_bf16 => |ob| ob[at] = lr.f32ToBf16(v),
        }
    };
}

pub fn kernelEntryMid(
    gpa: std.mem.Allocator,
    anchor: []const u16,
    s: []const u16,
    a: []const f32,
    mid: []f32,
    stat: []f32,
    rows: usize,
    d: usize,
    r: usize,
) !void {
    if (r != entry_rank) return error.BadEntryRank;
    if (d == 0 or d > max_entry_d) return error.BadEntryWidth;
    const af = try gpa.alloc(f32, d);
    defer gpa.free(af);
    const sf = try gpa.alloc(f32, d);
    defer gpa.free(sf);
    for (0..rows) |row| {
        var sa: [128]f32 = undefined;
        var ss: [128]f32 = undefined;
        for (0..128) |tid| {
            var xa: f32 = 0;
            var xs: f32 = 0;
            var k = tid;
            while (k < d) : (k += 128) {
                const av = lr.bf16ToF32(anchor[row * d + k]);
                const sv = lr.bf16ToF32(s[row * d + k]);
                af[k] = av;
                sf[k] = sv;
                xa = @mulAdd(f32, av, av, xa);
                xs = @mulAdd(f32, sv, sv, xs);
            }
            sa[tid] = xa;
            ss[tid] = xs;
        }
        const fd: f32 = @floatFromInt(d);
        const ra = @sqrt(blockSum128(&sa) / fd + 1e-6);
        const rs = @sqrt(blockSum128(&ss) / fd + 1e-6);
        var sn: [128]f32 = undefined;
        for (0..128) |tid| {
            var xn: f32 = 0;
            var k = tid;
            while (k < d) : (k += 128) {
                const ns = sf[k] / rs;
                sf[k] = ns;
                af[k] = af[k] / ra;
                xn = @mulAdd(f32, ns, ns, xn);
            }
            sn[tid] = xn;
        }
        const rn = @sqrt(blockSum128(&sn) / fd + 1e-6);
        for (0..entry_rank) |col| {
            var acc: f32 = 0;
            for (0..d) |k| acc = @mulAdd(f32, sf[k], a[k * entry_rank + col], acc);
            for (0..d) |k| acc = @mulAdd(f32, af[k], a[(d + k) * entry_rank + col], acc);
            mid[row * entry_rank + col] = acc;
        }
        stat[row * 4 ..][0..4].* = .{ ra, rs, rn, ra / rn };
    }
}

pub fn kernelEntryOut(
    anchor: []const u16,
    s: []const u16,
    stat: []const f32,
    mid: []const f32,
    b: []const f32,
    gs: []const f32,
    gm: []const f32,
    out: []u16,
    rows: usize,
    hc: usize,
    d: usize,
    r: usize,
) !void {
    if (r != entry_rank) return error.BadEntryRank;
    for (0..rows * hc) |row| {
        const stream = row % hc;
        const rs = stat[row * 4 + 1];
        const q = stat[row * 4 + 3];
        for (0..d) |col| {
            var delta: f32 = 0;
            for (0..entry_rank) |c| delta = @mulAdd(f32, mid[row * entry_rank + c], b[c * d + col], delta);
            const av = lr.bf16ToF32(anchor[row * d + col]);
            const ns = lr.bf16ToF32(s[row * d + col]) / rs;
            const s_hat = ns * q;
            const t1 = s_hat - av;
            const t2 = std.math.tanh(gs[stream * d + col]) * t1;
            const t3 = av + t2;
            const t4 = gm[stream * d + col] * delta;
            out[row * d + col] = lr.f32ToBf16(t3 + t4);
        }
    }
}

pub fn kernelLoopCd(
    final: []const u16,
    ref: []const u16,
    out: []u16,
    omega: f32,
    rs: usize,
    d: usize,
) !void {
    if (d == 0 or d > max_entry_d) return error.BadLoopCdWidth;
    if (final.len < rs * d or ref.len < rs * d or out.len < rs * d) return error.LoopShape;
    const fd: f32 = @floatFromInt(d);
    for (0..rs) |row| {
        var sf: [128]f32 = undefined;
        var sp: [128]f32 = undefined;
        for (0..128) |tid| {
            var af: f32 = 0;
            var ap: f32 = 0;
            var k = tid;
            while (k < d) : (k += 128) {
                const mf = lr.bf16ToF32(final[row * d + k]);
                const rf = lr.bf16ToF32(ref[row * d + k]);
                const pushed = @mulAdd(f32, omega, mf - rf, mf);
                af = @mulAdd(f32, mf, mf, af);
                ap = @mulAdd(f32, pushed, pushed, ap);
            }
            sf[tid] = af;
            sp[tid] = ap;
        }
        const rms_f = @sqrt(blockSum128(&sf) / fd + 1e-6);
        const rms_p = @sqrt(blockSum128(&sp) / fd + 1e-6);
        const scale = rms_f / rms_p;
        for (0..d) |k| {
            const mf = lr.bf16ToF32(final[row * d + k]);
            const rf = lr.bf16ToF32(ref[row * d + k]);
            out[row * d + k] = lr.f32ToBf16(@mulAdd(f32, omega, mf - rf, mf) * scale);
        }
    }
}

pub fn kernelReduceAdd(base: []const u16, delta0: []const u16, delta1: []const u16, out: []u16) void {
    for (base, delta0, delta1, out) |b, d0, d1, *dst| {
        const d = lr.f32ToBf16(lr.bf16ToF32(d0) + lr.bf16ToF32(d1));
        dst.* = lr.f32ToBf16(lr.bf16ToF32(b) + lr.bf16ToF32(d));
    }
}

test "kernel-order references implement FMA, oracle/trainer/local narrowing, and row-local reduction" {
    const x = [_]u16{ 0x3f80, 0x4000, 0x4040, 0x4080 };
    var a = std.mem.zeroes([2 * 16]f32);
    a[0] = 1;
    a[16 + 1] = 1;
    var b = std.mem.zeroes([16 * 2]f32);
    b[0] = 1;
    b[2 + 1] = 1;
    var t = std.mem.zeroes([2 * 16]f32);
    try kernelLoraA(.{ .bf16 = &x }, 2, &a, 2, 16, &t, 2, 1, 0, 0);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2 }, t[0..2]);
    try std.testing.expectEqualSlices(f32, &.{ 3, 4 }, t[16..18]);
    var oracle = [_]u16{ 0x3f80, 0x3f80, 0x3f80, 0x3f80 };
    var trainer = [_]f32{ 1, 1, 1, 1 };
    var local = std.mem.zeroes([4]u16);
    try kernelLoraB(&t, 16, &b, 16, 2, 2.0, .{ .bf16 = &oracle }, 2, 2, 1, 0, 0, 0);
    try kernelLoraB(&t, 16, &b, 16, 2, 2.0, .{ .f32 = &trainer }, 2, 2, 1, 0, 0, 0);
    try kernelLoraB(&t, 16, &b, 16, 2, 2.0, .{ .local_bf16 = &local }, 2, 2, 1, 0, 0, 0);
    try std.testing.expectEqualSlices(u16, &.{ 0x4040, 0x40a0, 0x40e0, 0x4110 }, &oracle);
    try std.testing.expectEqualSlices(f32, &.{ 3, 5, 7, 9 }, &trainer);
    try std.testing.expectEqualSlices(u16, &.{ 0x4000, 0x4080, 0x40c0, 0x4100 }, &local);
    const base = [_]u16{ 0x3f80, 0x3f80, 0x3f80, 0x3f80 };
    const d0 = [_]u16{ 0x3f80, 0x4000, 0x4040, 0x4080 };
    const d1 = [_]u16{ 0x3f80, 0x3f80, 0x3f80, 0x3f80 };
    var reduced: [4]u16 = undefined;
    kernelReduceAdd(&base, &d0, &d1, &reduced);
    try std.testing.expectEqualSlices(u16, &.{ 0x4040, 0x4080, 0x40a0, 0x40c0 }, &reduced);
}
