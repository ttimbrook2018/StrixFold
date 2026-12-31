//! What a prompt chunk's launches work with: the kernels, the rows' values, the buffers on the card and their places.
const std = @import("std");
const cuda = @import("cuda");
const glue = @import("glue.zig");
const fs = @import("fill_slab.zig");
const Chunk = fs.Chunk;

const D = fs.hidden;
pub const heads = 64;
pub const most = fs.max_rows;
pub const part_most = fs.part_rows;
/// Ids a row of an index layer's list, always: -1 where fewer keys are visible.
pub const ids = glue.index_k;
/// Rows of a scoring launch at most (the scratch may hold fewer for a deep index).
const score_rows = 256;

pub const Kernel = enum {
    fill_mix,
    fill_mix0,
    fill_finish,
    fill_gemm_k8,
    fill_gemm_k10,
    fill_gemm_k12,
    fill_gemm_k16,
    fill_engram_rot,
    fill_compress,
    fill_attn,
    fill_ring,
    fill_wait,

    pub const Mod = enum { fill_mix, fill_gemm, fill_attn, fill_link };

    pub fn module(k: Kernel) Mod {
        return switch (k) {
            .fill_mix, .fill_mix0, .fill_finish => .fill_mix,
            .fill_gemm_k8, .fill_gemm_k10, .fill_gemm_k12, .fill_gemm_k16, .fill_engram_rot => .fill_gemm,
            .fill_compress, .fill_attn, .fill_ring => .fill_attn,
            .fill_wait => .fill_link,
        };
    }
};
pub const Kernels = std.EnumArray(Kernel, cuda.Function);
pub const Images = std.EnumArray(Kernel.Mod, []const u8);

/// A chunk's values by row, made by the host, in the extent's own positions.
pub const Rows = extern struct {
    pos: [most]i64,
    vis: [most]i64,
    base: [most]i64, // the extent's first pool row
    none: [most]i64, // -1: q_kv_norm stores nothing in the ring
    ids: [most]i64, // 0, 1, 2 ..
    gpos: [most / 2]i64, // a pair's first position
    target: [most / 2]i64, // its pool row in the extent

    pub fn fill(o: *Rows, c: *const Chunk) void {
        const start: i64 = @intCast(c.start);
        for (0..most) |i| {
            const p = start + @as(i64, @intCast(i));
            o.pos[i] = p;
            o.vis[i] = @divFloor(p + 1, 2);
            o.base[i] = @intCast(c.base / 2);
            o.none[i] = -1;
            o.ids[i] = @intCast(i);
        }
        for (0..most / 2) |i| {
            const g = @divExact(start, 2) + @as(i64, @intCast(i));
            o.gpos[i] = 2 * g;
            o.target[i] = g;
        }
    }
};

/// The buffers on the card. A chunk's: a place for each of its rows; the others hold one part's rows.
pub const Buffers = struct {
    // a chunk's
    h: u64, // the streams between layers
    g: [2]u64, // the ranks' partials of the layer before
    xf: u64, // what goes out as x; before layer 0 the embedding rows
    eg: [2]u64, // one Engram layer's hash columns
    yeg: u64, // its projection
    top: u64, // the last index layer's lists
    pre: u64,
    post: u64,
    comb: u64,
    rows: u64, // Rows
    // a part's
    tmp: u64, // the streams inside a layer
    pre_a: u64,
    part: u64,
    xa: u64,
    qa: u64,
    ykv: u64,
    ckv: u64,
    cgate: u64,
    qr: u64,
    xq: u64,
    xiq: u64,
    win: u64,
    lat2: u64,
    lat: u64,
    xl: u64,
    ikp: u64,
    iq: [2]u64, // the index's queries, and roped; later wo_a's output, which only its rotation is read of
    iw: u64,
    /// In a part's course: xeg (Engram); xh (the attention site's rotated inputs); the scores; q, xo, xu, at.
    work: u64,

    const names = @typeInfo(Buffers).@"struct".field_names;

    pub fn sizes(engram: bool) std.enums.EnumFieldStruct(std.meta.FieldEnum(Buffers), usize, null) {
        const e: usize = @intFromBool(engram);
        const n = part_most;
        return .{
            .h = most * fs.h_row,
            .g = most * fs.own_row,
            .xf = most * fs.x_row,
            .eg = e * most * fs.eg_row,
            .yeg = e * most * yeg_row,
            .top = most * ids * 8,
            .pre = most * 16,
            .post = most * 16,
            .comb = most * 64,
            .rows = @sizeOf(Rows),
            .tmp = n * fs.h_row,
            .pre_a = n * 16,
            .part = glue.hcPartBytes(n),
            .xa = n * fs.x_row,
            .qa = n * 2560,
            .ykv = n * 1024,
            .ckv = n * 2048,
            .cgate = n * 2048,
            .qr = n * 2560,
            .xq = n * 2560,
            .xiq = n * 2560,
            .win = n * 1024,
            .lat2 = n / 2 * 1024,
            .lat = n / 2 * 1024,
            .xl = n / 2 * 1024,
            .ikp = n / 2 * 256,
            .iq = n * 8192,
            .iw = n * 64,
            .work = work_bytes,
        };
    }

    /// Bytes needed beyond `spare`, and each buffer's place: the first of `spare`'s regions it fits, else base and on.
    pub fn place(b: *Buffers, engram: bool, base: u64, spare: []const Region) usize {
        var free: [8]Region = undefined;
        @memcpy(free[0..spare.len], spare);
        const size = sizes(engram);
        var at: usize = 0;
        inline for (names) |f| {
            const n = std.mem.alignForward(usize, @field(size, f), align_to);
            const to = &@field(b, f);
            for (if (@TypeOf(to.*) == u64) to[0..1] else to) |*x| {
                x.* = for (free[0..spare.len]) |*r| {
                    const from = std.mem.alignForward(u64, r.at, align_to);
                    const end = r.at + r.len;
                    if (from + n > end) continue;
                    r.at = from + n;
                    r.len = end - r.at;
                    break from;
                } else own: {
                    at += n;
                    break :own base + at - n;
                };
            }
        }
        return at;
    }
};
pub const Region = struct { at: u64, len: usize };
const align_to = 4096;
pub const yeg_row = 5 * D * 2;
// `work` at the end of a part's course
pub const q_bytes = part_most * heads * 512 * 2;
pub const xu_bytes = part_most * 16384;
const work_bytes = 2 * q_bytes + xu_bytes + 2 * part_most * fs.own_row;
comptime {
    std.debug.assert(work_bytes >= 4 * part_most * fs.x_row and work_bytes >= part_most * 2 * fs.eg_row);
}

/// Rows of a scoring launch over n keys: what the scratch holds, whole fours.
pub fn scoreRows(n: usize) usize {
    const nt = (n + 63) / 64;
    return @min(score_rows, work_bytes / (nt * 256 + (nt + 3) * 4) / 4 * 4);
}
comptime {
    std.debug.assert(scoreRows(1 << 20) >= 32);
}

/// What of Engram is projected before (layer, before): layer 1's rows when needed, layer 14's a part a layer earlier.
const Ahead = struct { part: usize, j: usize };
pub fn ahead(parts: usize, layer: usize, part: usize) ?Ahead {
    if (layer == fs.engram_at[0]) return .{ .part = part, .j = 0 };
    const last = fs.engram_at[1];
    if (part == 0 and layer < last and layer + parts >= last) return .{ .part = layer + parts - last, .j = 1 };
    return null;
}
