const std = @import("std");

pub const Round = enum(u8) { oracle, trainer };

pub const XIn = union(enum) {
    bf16: []const u16,
    f32: []const f32,

    pub fn at(self: XIn, i: usize) f32 {
        return switch (self) {
            .bf16 => |v| bf16ToF32(v[i]),
            .f32 => |v| v[i],
        };
    }
};

pub const OutRef = union(enum) {
    bf16: []u16,
    f32: []f32,
};

pub fn bf16ToF32(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

pub fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if (std.math.isNan(v)) return @truncate((bits >> 16) | 0x40);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

pub fn bf16Ulps(a: u16, b: u16) u32 {
    const av: i32 = if (a & 0x8000 != 0) -@as(i32, a & 0x7fff) else @as(i32, a);
    const bv: i32 = if (b & 0x8000 != 0) -@as(i32, b & 0x7fff) else @as(i32, b);
    return @abs(av - bv);
}

pub fn maxUlps(got: []const u16, want: []const u16) u32 {
    var out: u32 = 0;
    for (got, want) |g, w| out = @max(out, bf16Ulps(g, w));
    return out;
}

pub fn normRel(got: []const f32, want: []const f32) f32 {
    var scale: f32 = 0;
    for (want) |w| scale = @max(scale, @abs(w));
    var diff: f32 = 0;
    for (got, want) |g, w| diff = @max(diff, @abs(g - w));
    return if (scale == 0) diff else diff / scale;
}

pub fn loraA(
    x: XIn,
    ldx: usize,
    a: []const f32,
    k: usize,
    c: usize,
    t: []f32,
    rows: usize,
    groups: usize,
    x_gstride: usize,
    a_gstride: usize,
) void {
    for (0..groups) |g| {
        for (0..rows) |row| {
            for (0..c) |col| {
                var acc: f32 = 0;
                for (0..k) |kk| {
                    const xv = x.at(row * ldx + g * x_gstride + kk);
                    acc = acc + xv * a[g * a_gstride + kk * c + col];
                }
                t[(g * rows + row) * c + col] = acc;
            }
        }
    }
}

pub fn loraB(
    t: []const f32,
    t_ld: usize,
    b: []const f32,
    r: usize,
    n: usize,
    scale: f32,
    out: OutRef,
    ldo: usize,
    rows: usize,
    groups: usize,
    t_gstride: usize,
    b_gstride: usize,
    o_gstride: usize,
    round: Round,
) void {
    for (0..groups) |g| {
        for (0..rows) |row| {
            for (0..n) |col| {
                var acc: f32 = 0;
                for (0..r) |i| acc = acc + t[g * t_gstride + row * t_ld + i] * b[g * b_gstride + i * n + col];
                const v = acc * scale;
                const at = g * o_gstride + row * ldo + col;
                switch (out) {
                    .bf16 => |ob| {
                        const base = bf16ToF32(ob[at]);
                        ob[at] = switch (round) {
                            .oracle => f32ToBf16(base + bf16ToF32(f32ToBf16(v))),
                            .trainer => f32ToBf16(base + v),
                        };
                    },
                    .f32 => |of| of[at] = of[at] + v,
                }
            }
        }
    }
}

pub fn loraDelta(
    gpa: std.mem.Allocator,
    x: XIn,
    a: []const f32,
    b: []const f32,
    k: usize,
    r: usize,
    n: usize,
    scale: f32,
    out: OutRef,
    rows: usize,
    round: Round,
) !void {
    const t = try gpa.alloc(f32, rows * r);
    defer gpa.free(t);
    loraA(x, k, a, k, r, t, rows, 1, 0, 0);
    loraB(t, r, b, r, n, scale, out, n, rows, 1, 0, 0, 0, round);
}

pub fn groupedWoALoraDelta(
    gpa: std.mem.Allocator,
    x: []const u16,
    a: []const f32,
    b: []const f32,
    rows: usize,
    groups: usize,
    gin: usize,
    gout: usize,
    r: usize,
    scale: f32,
    out: OutRef,
    round: Round,
) !void {
    const t = try gpa.alloc(f32, groups * rows * r);
    defer gpa.free(t);
    loraA(.{ .bf16 = x }, groups * gin, a, gin, r, t, rows, groups, gin, gin * r);
    loraB(t, r, b, r, gout, scale, out, groups * gout, rows, groups, rows * r, r * gout, gout, round);
}

pub fn entryMid(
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
    const ns = try gpa.alloc(f32, d);
    defer gpa.free(ns);
    const na = try gpa.alloc(f32, d);
    defer gpa.free(na);
    for (0..rows) |row| {
        const ar = anchor[row * d ..][0..d];
        const sr = s[row * d ..][0..d];
        var sa: f32 = 0;
        var ss: f32 = 0;
        for (0..d) |kk| {
            const av = bf16ToF32(ar[kk]);
            const sv = bf16ToF32(sr[kk]);
            sa = sa + av * av;
            ss = ss + sv * sv;
        }
        const ra = @sqrt(sa / @as(f32, @floatFromInt(d)) + 1e-6);
        const rs = @sqrt(ss / @as(f32, @floatFromInt(d)) + 1e-6);
        var sn: f32 = 0;
        for (0..d) |kk| {
            ns[kk] = bf16ToF32(sr[kk]) / rs;
            na[kk] = bf16ToF32(ar[kk]) / ra;
            sn = sn + ns[kk] * ns[kk];
        }
        const rn = @sqrt(sn / @as(f32, @floatFromInt(d)) + 1e-6);
        for (0..r) |col| {
            var acc: f32 = 0;
            for (0..d) |kk| acc = acc + ns[kk] * a[kk * r + col];
            for (0..d) |kk| acc = acc + na[kk] * a[(d + kk) * r + col];
            mid[row * r + col] = acc;
        }
        stat[row * 4 ..][0..4].* = .{ ra, rs, rn, ra / rn };
    }
}

pub fn entryOut(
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
) void {
    for (0..rows * hc) |row| {
        const stream = row % hc;
        const rs = stat[row * 4 + 1];
        const q = stat[row * 4 + 3];
        for (0..d) |col| {
            var delta: f32 = 0;
            for (0..r) |kk| delta = delta + mid[row * r + kk] * b[kk * d + col];
            const av = bf16ToF32(anchor[row * d + col]);
            const ns = bf16ToF32(s[row * d + col]) / rs;
            const s_hat = ns * q;
            const gated_s = std.math.tanh(gs[stream * d + col]) * (s_hat - av);
            const gated_delta = gm[stream * d + col] * delta;
            out[row * d + col] = f32ToBf16(av + gated_s + gated_delta);
        }
    }
}

pub fn entryApply(
    gpa: std.mem.Allocator,
    anchor: []const u16,
    s: []const u16,
    gs: []const f32,
    gm: []const f32,
    a: []const f32,
    b: []const f32,
    out: []u16,
    rows: usize,
    hc: usize,
    d: usize,
    r: usize,
) !void {
    const mid = try gpa.alloc(f32, rows * hc * r);
    defer gpa.free(mid);
    const stat = try gpa.alloc(f32, rows * hc * 4);
    defer gpa.free(stat);
    try entryMid(gpa, anchor, s, a, mid, stat, rows * hc, d, r);
    entryOut(anchor, s, stat, mid, b, gs, gm, out, rows, hc, d, r);
}

pub fn swiglu(g: []const u16, u: []const u16, out: []u16, limit: f32) void {
    for (g, u, out) |gv, uv, *dst| {
        const gf = @min(bf16ToF32(gv), limit);
        const uf = @min(@max(bf16ToF32(uv), -limit), limit);
        const silu = gf / (1.0 + @exp(-gf));
        dst.* = f32ToBf16(silu * uf);
    }
}

pub fn packPair(a1: []const f32, a2: []const f32, out: []f32, k: usize) void {
    for (0..k) |row| {
        @memcpy(out[row * 32 ..][0..16], a1[row * 16 ..][0..16]);
        @memcpy(out[row * 32 + 16 ..][0..16], a2[row * 16 ..][0..16]);
    }
}

test "bf16 conversion rounds to nearest even and keeps NaNs" {
    try std.testing.expectEqual(@as(u16, 0x3f80), f32ToBf16(bf16ToF32(0x3f80)));
    try std.testing.expectEqual(@as(u16, 0x3f80), f32ToBf16(@bitCast(@as(u32, 0x3f808000))));
    try std.testing.expectEqual(@as(u16, 0x3f82), f32ToBf16(@bitCast(@as(u32, 0x3f818000))));
    try std.testing.expect(std.math.isNan(bf16ToF32(f32ToBf16(std.math.nan(f32)))));
    try std.testing.expectEqual(@as(u32, 0), bf16Ulps(0, 0x8000));
}

test "serial LoRA projects and supports oracle and trainer rounding" {
    const x = [_]u16{ 0x3f80, 0x4000, 0x4040, 0x4080 };
    const a = [_]f32{ 1, 0, 0, 1 };
    const b = [_]f32{ 1, 0, 0, 1 };
    var t: [4]f32 = @splat(0);
    loraA(.{ .bf16 = &x }, 2, &a, 2, 2, &t, 2, 1, 0, 0);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4 }, &t);
    var oracle = [_]u16{ 0x3f80, 0x3f80, 0x3f80, 0x3f80 };
    var trainer = [_]u16{ 0x3f80, 0x3f80, 0x3f80, 0x3f80 };
    loraB(&t, 2, &b, 2, 2, 2.0, .{ .bf16 = &oracle }, 2, 2, 1, 0, 0, 0, .oracle);
    loraB(&t, 2, &b, 2, 2, 2.0, .{ .bf16 = &trainer }, 2, 2, 1, 0, 0, 0, .trainer);
    try std.testing.expectEqualSlices(u16, &.{ 0x4040, 0x40a0, 0x40e0, 0x4110 }, &oracle);
    try std.testing.expectEqualSlices(u16, &.{ 0x4040, 0x40a0, 0x40e0, 0x4110 }, &trainer);
}
