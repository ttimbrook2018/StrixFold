//! A prompt chunk's launches on the card (fill_card.zig), queued at once, layer by layer and part by part.

// ORDER: `compute` runs every kernel that computes, in the order queued. The parts are a chain, so one is enough.

// `polls` waits for flags, one thread at a time, by priority: its block is on the card before the flag comes.

// `up` brings what a flag announced, `down` takes x out, then its flag. Events tie them: poll, up, compute, down.

// An event is recorded and waited for by one thread at once, and a wait keeps the record it saw: one a stream.

// A BUFFER IS FREE by the flags: own(p, l) answers xf(p, l), which left after the last reader of own(p, l - 1).

// x of (p, l + 1) is written after own(p, l) came. Layer 14's Engram rows: behind own of layer 10, or 9 with 3 parts.

// A FLAG IS A COPY of a word on the card that the part's last poll set to the epoch. A poll that gives up does not.

// The words are the epoch before when a chunk begins, so one that no poll set never counts as raised.

// FAILURES: after a wait without its flag the rest runs on old data and announces nothing; check says what it was.

// An x announced before may still change while it is read. No result comes of it: rank 1 takes state after the last x.

const std = @import("std");
const cuda = @import("cuda");
const fg = @import("fill_glue.zig");
const glue = @import("glue.zig");
const sched = @import("sched.zig");
const fs = @import("fill_slab.zig");
const slab = @import("slab.zig");
const work = @import("fill_work.zig");
const extra = @import("fill_driver.zig");
const Kernel = work.Kernel;
const Rows = work.Rows;
const Chunk = fs.Chunk;
const Lin = glue.Lin;
const D = fs.hidden;
const heads = work.heads;
const most = work.most;
const part_most = work.part_most;
const ids = work.ids;
const eps: f32 = 1e-20;
const hc_eps: f32 = 1e-6;

pub const Queue = struct {
    k: work.Kernels,
    /// The decode rounds' kernels, weights, state and stream (its first).
    base: *sched.Sched,
    b: work.Buffers,
    streams: std.EnumArray(Stream, cuda.Stream),
    marks: std.EnumArray(Stream, cuda.Event),
    mem: fs.Fill,
    slab_at: u64,
    wait_ns: u64,
    state: u64, // fg.State on the card
    write: extra.Write,
    /// Pinned: a chunk's Rows on their way to the card, the index's err word on its way back.
    out: *Rows,
    err: *u32,
    engram: bool,
    launches: usize = 0, // of the last chunk
    where: struct { step: []const u8 = "", layer: usize = 0, part: usize = 0 } = .{},

    pub const Stream = enum { compute, polls, up, down };
    pub const Error = cuda.Error || error{ CardRefused, BadChunk };

    /// What the launches need from the descriptor, checked before the first one.
    pub fn accepts(q: *const Queue, c: *const Chunk, context: usize, pool: usize, slots: usize) bool {
        if (c.rows < 2 or c.rows > most or c.parts < 1 or c.parts > fs.max_parts or c.cut[0] != 0 or c.cut[c.parts] != c.rows) return false;
        for (0..c.parts) |p| {
            if (c.cut[p + 1] <= c.cut[p] or c.cut[p + 1] - c.cut[p] > part_most or c.cut[p] % fs.part_step != 0) return false;
        }
        if (c.part(c.parts - 1).n < 2 or c.slot >= slots or c.start % 2 != 0 or c.base % 2 != 0) return false;
        if (c.start > context or c.rows > context - c.start or c.base > pool or c.start + c.rows > pool - c.base) return false;
        if (c.engram != 0 and (c.engram != fs.engram_layers or !q.engram)) return false;
        // the last part has all the rows that go back
        return c.back_count <= fs.back_rows and c.back_first <= c.rows and c.back_count == c.rows - c.back_first and (c.back_count == 0 or c.back_first >= c.cut[c.parts - 1]);
    }

    pub fn queue(q: *Queue, c: *const Chunk) Error!void {
        q.launches = 0;
        q.where = .{ .step = "the rows' positions" };
        const s = q.stream(.compute);
        q.out.fill(c);
        try s.d.check(s.d.api.cuMemcpyHtoDAsync_v2(q.b.rows, q.out, @sizeOf(Rows), s.handle), "cuMemcpyHtoDAsync");
        {
            const w = q.stream(.polls);
            try w.d.check(w.d.api.cuMemsetD32Async(q.pass(0, 0), c.epoch -% 1, fs.max_parts * (fs.layers + 1), w.handle), "cuMemsetD32Async");
        }
        for (0..fs.layers + 1) |l| for (0..c.parts) |p| {
            if (c.engram != 0) if (work.ahead(c.parts, l, p)) |e| {
                q.where = .{ .layer = fs.engram_at[e.j], .part = e.part };
                try q.project(c, e.part, e.j);
            };
            q.where = .{ .layer = l, .part = p };
            if (l == 0) {
                try q.fetch(c, .emb, p, 0, l, q.pass(p, l), q.b.xf);
            } else {
                // rank 0's is the first of the two, by the link's way
                try q.fetch(c, .own0, p, l - 1, l - 1, 0, q.b.g[0]);
                try q.fetch(c, .own1, p, l - 1, l - 1, q.pass(p, l), q.b.g[1]);
            }
            try q.follow(.compute, .up);
            if (l < fs.layers) try q.layer(c, p, l) else try q.site(c, p, l, .attn, q.chunkAt(q.b.h, c, p, fs.h_row), q.b.tmp, .pending, q.chunkAt(q.b.xf, c, p, fs.x_row), &.{});
            try q.follow(.down, .compute);
            try q.send(.{ .off = fs.spanOf(c, .xf, p, l).off, .len = fs.spanOf(c, .xf, p, l).len }, q.chunkAt(q.b.xf, c, p, fs.x_row));
            try q.raise(.xf, p, l, q.pass(p, l));
        };
        if (c.back_count > 0) {
            const p = c.parts - 1;
            const r = c.back_first - c.cut[p];
            q.where = .{ .step = "the rows handed back", .layer = fs.layers, .part = p };
            try q.send(fs.spanOf(c, .back, 0, 0), q.b.tmp + r * fs.h_row);
            // the pre that layer 20's mix read, not the one it made: HIP runs that mix again on these rows
            try q.send(fs.backPre(c), q.chunkAt(q.b.pre, c, p, fs.pre_row) + r * fs.pre_row);
            try q.raise(.back, 0, 0, q.pass(p, fs.layers));
        }
        q.where = .{ .step = "the index's error word", .layer = fs.layers };
        try s.d.check(s.d.api.cuMemcpyDtoHAsync_v2(q.err, q.state + @offsetOf(fg.State, "err"), 4, s.handle), "cuMemcpyDtoHAsync");
    }

    fn stream(q: *const Queue, x: Stream) cuda.Stream {
        return q.streams.get(x);
    }

    /// What `s` does from here on comes after all that `after` has so far.
    fn follow(q: *Queue, s: Stream, after: Stream) Error!void {
        const e = q.marks.get(after);
        try e.record(q.stream(after));
        try q.stream(s).wait(e);
    }

    fn chunkAt(_: *const Queue, buf: u64, c: *const Chunk, p: usize, row: usize) u64 {
        return buf + c.cut[p] * row;
    }

    fn pass(q: *const Queue, p: usize, l: usize) u64 {
        return q.state + @offsetOf(fg.State, "pass") + (p * (fs.layers + 1) + l) * 4;
    }

    /// Part p's rows of a region into the chunk's place `to`, once their flag is up. layer: the model's, for a fault.
    fn fetch(q: *Queue, c: *const Chunk, r: fs.Region, p: usize, index: usize, l: usize, passed: u64, to: u64) Error!void {
        const a: fg.WaitArgs = .{
            .slab = q.slab_at,
            .state = q.state,
            .pass = passed,
            .wait_ns = q.wait_ns,
            .flag = @intCast(fs.flagAt(r, p, index)),
            .epoch = c.epoch,
            .fault = @bitCast(slab.Fault{ .why = .timeout, .at = r.at(), .group = @intCast(p), .layer = @intCast(l) }),
        };
        if (!fg.waitOk(&a)) return q.refuse(.fill_wait);
        try q.goOn(.polls, Kernel.fill_wait, .{ .x = 1, .y = 1, .z = 1, .threads = 1 }, .{a});
        try q.follow(.up, .polls);
        const from = q.mem.bytesAt(c, r, p, index);
        const s = q.stream(.up);
        try s.d.check(s.d.api.cuMemcpyHtoDAsync_v2(to + from.len / c.part(p).n * c.cut[p], from.ptr, from.len, s.handle), "cuMemcpyHtoDAsync");
    }

    fn send(q: *Queue, to: slab.Span, from: u64) Error!void {
        const s = q.stream(.down);
        const bytes = q.mem.s.span(to);
        try s.d.check(s.d.api.cuMemcpyDtoHAsync_v2(bytes.ptr, from, bytes.len, s.handle), "cuMemcpyDtoHAsync");
    }

    /// The flag after what `down` sent: a copy of the part's word.
    fn raise(q: *Queue, r: fs.Region, p: usize, index: usize, passed: u64) Error!void {
        try q.write.value(q.stream(.down), q.state + @offsetOf(fg.State, "barrier"), 0);
        try q.send(.{ .off = fs.flagAt(r, p, index), .len = 4 }, passed);
    }

    fn refuse(q: *Queue, k: anytype) error{CardRefused} {
        q.where.step = @tagName(k);
        return error.CardRefused;
    }

    fn goOn(q: *Queue, s: Stream, comptime k: anytype, g: glue.Grid, values: anytype) Error!void {
        const f = if (comptime @TypeOf(k) == Kernel) q.k.get(k) else q.base.k.get(k);
        q.where.step = @tagName(k);
        var args: cuda.Args = .{};
        inline for (values) |v| args.add(v);
        try cuda.launch.launch(f, .{ .grid = .{ .x = g.x, .y = g.y, .z = g.z }, .block = .{ .x = g.threads } }, q.stream(s), &args);
        q.launches += 1;
    }

    fn go(q: *Queue, comptime k: anytype, g: glue.Grid, values: anytype) Error!void {
        return q.goOn(.compute, k, g, values);
    }

    const Item = struct { w: Lin, whole_k: i32 = 0, xh: u64, ldx: i64, y: u64, ldy: i64, dt: glue.Dt, rope: bool = false, next: ?struct { suh: u64, xh: u64, ld: i64, off: i32 } = null };

    /// Linears of one input step, a launch for each bit width. t: the layer's tables; pos: the rows' positions (rope).
    fn linears(q: *Queue, rows: i32, items: []const Item, t: [2]u64, pos: u64) Error!void {
        inline for (.{ .{ 8, Kernel.fill_gemm_k8 }, .{ 10, Kernel.fill_gemm_k10 }, .{ 12, Kernel.fill_gemm_k12 }, .{ 16, Kernel.fill_gemm_k16 } }) |v| {
            var a: glue.GArgs = .{};
            var grid: i32 = 0;
            for (items) |*i| if (i.w.K2 == v[0]) {
                if (a.n == glue.gmax) return q.refuse(v[1]);
                const l = fg.gemmAdd(&a, &grid, rows, i.w, if (i.whole_k > 0) i.whole_k else i.w.K, i.xh, i.ldx, i.y, i.ldy, i.dt);
                if (i.rope) {
                    l.rcos = t[0];
                    l.rsin = t[1];
                    l.rpos = pos;
                    l.rhd = 512;
                    l.rrd = 64;
                }
                if (i.next) |n| {
                    l.rsuh = n.suh;
                    l.rxh = n.xh;
                    l.ldr = n.ld;
                    l.roff = n.off;
                }
            };
            if (a.n > 0) {
                if (grid <= 0) return q.refuse(v[1]);
                try q.go(v[1], .{ .x = @intCast(grid), .y = 1, .z = 1, .threads = fg.block }, .{a});
            }
        }
        for (items) |*i| if (i.w.K2 != 8 and i.w.K2 != 10 and i.w.K2 != 12 and i.w.K2 != 16) return q.refuse(Kernel.fill_gemm_k10);
    }

    /// Engram layer j's projection of part p, once both ranks' columns are there.
    fn project(q: *Queue, c: *const Chunk, p: usize, j: usize) Error!void {
        const l = fs.engram_at[j];
        const w = &q.base.w.layers[l].eng;
        const n: i32 = @intCast(c.part(p).n);
        try q.fetch(c, .eg0, p, j, l, 0, q.b.eg[0]);
        try q.fetch(c, .eg1, p, j, l, 0, q.b.eg[1]);
        try q.follow(.compute, .up);
        const a: fg.EngramRotArgs = .{ .x = .{ q.chunkAt(q.b.eg[0], c, p, fs.eg_row), q.chunkAt(q.b.eg[1], c, p, fs.eg_row) }, .suh = w.suh, .xh = q.b.work, .rows = n };
        if (w.K != 2 * fs.eg_k or w.N != 5 * D or !fg.engramRotOk(&a)) return q.refuse(Kernel.fill_engram_rot);
        try q.go(Kernel.fill_engram_rot, fg.engramRotGrid(n), .{a});
        try q.linears(n, &.{.{ .w = w.*, .xh = q.b.work, .ldx = w.K, .y = q.chunkAt(q.b.yeg, c, p, work.yeg_row), .ldy = w.N, .dt = .bf16 }}, .{ 0, 0 }, 0);
    }

    const Post = union(enum) { none, pending, at: [2]u64 };

    /// A mixing site: the pending partials into the streams (x -> xo), the mixes, x normed at `out`, turned for `next`.

    /// Without partials the streams stay at x.
    fn site(q: *Queue, c: *const Chunk, p: usize, l: usize, comptime which: enum { attn, ffn }, x: u64, xo: u64, post: Post, out: u64, next: []const *const Lin) Error!void {
        const w = &q.base.w.layers[l];
        const b = &q.b;
        const n: i32 = @intCast(c.part(p).n);
        const pre = q.chunkAt(b.pre, c, p, 16);
        const from, const to = if (which == .attn) .{ pre, b.pre_a } else .{ b.pre_a, pre };
        var m: fg.MixArgs = .{ .x = x, .xo = xo, .post = q.chunkAt(b.post, c, p, 16), .comb = q.chunkAt(b.comb, c, p, 64), .pre_in = from, .@"fn" = if (which == .attn) w.fn_a else w.fn_f, .part = b.part, .out = out, .rows = n, .np = 2 };
        switch (post) {
            .none => m.np = 0,
            .pending => for (&m.g, b.g) |*g, y| {
                g.* = q.chunkAt(y, c, p, fs.own_row);
            },
            .at => |g| m.g = g,
        }
        if (!fg.mixOk(&m)) return q.refuse(Kernel.fill_mix);
        if (m.np == 0) try q.go(Kernel.fill_mix0, fg.mix0Grid(n), .{m}) else try q.go(Kernel.fill_mix, fg.mixGrid(n), .{m});
        var f: fg.FinishArgs = .{ .part = b.part, .scale = if (which == .attn) w.sc_a else w.sc_f, .base = if (which == .attn) w.ba_a else w.ba_f, .nw = if (which == .attn) w.an else w.fnw, .out = out, .pre_out = to, .post = m.post, .comb = m.comb, .eps = eps, .hc_eps = hc_eps, .rows = n, .iters = 20 };
        for (next, 0..) |r, i| {
            f.rot_s[i] = r.suh;
            f.rot_o[i] = b.work + i * c.part(p).n * fs.x_row;
        }
        if (!fg.finishOk(&f)) return q.refuse(Kernel.fill_finish);
        try q.go(Kernel.fill_finish, fg.finishGrid(n), .{f});
    }

    fn rowsAt(q: *const Queue, comptime field: []const u8, first: usize) u64 {
        return q.b.rows + @offsetOf(Rows, field) + first * 8;
    }

    fn layer(q: *Queue, c: *const Chunk, p: usize, l: usize) Error!void {
        const s = q.base;
        const w = &s.w.layers[l];
        const b = &q.b;
        const first = c.part(p).first;
        const rows = c.part(p).n;
        const n: i32 = @intCast(rows);
        const start = c.start + first;
        const pool = sched.poolOf(l);
        const source = pool != null and slab.pool_layers[pool.?] == l;
        const tables: [2]u64 = .{ s.st.cos[@intFromBool(pool != null)], s.st.sin[@intFromBool(pool != null)] };
        const pos = q.rowsAt("pos", first);
        const h = q.chunkAt(b.h, c, p, fs.h_row);
        const pre = q.chunkAt(b.pre, c, p, 16);

        // the attention site; its streams end at tmp
        const into: [4]*const Lin = .{ &w.wqa, &w.wkv, &w.cwkv, &w.cgate };
        const next = into[0..if (source) 4 else 2];
        if (l == 0) {
            const e: glue.EmbedArgs = .{ .emb = q.chunkAt(b.xf, c, p, fs.x_row), .ids = q.rowsAt("ids", 0), .h = b.tmp, .pre = pre, .rows = n };
            try q.go(sched.Kernel.embed_init, .{ .x = @intCast(5 * n), .y = 1, .z = 1, .threads = glue.mix_block }, .{e});
            try q.site(c, p, l, .attn, b.tmp, 0, .none, b.xa, next);
        } else if (c.engram != 0 and w.eng.T != 0) {
            const e: glue.EngramArgs = .{ .h = h, .out = b.tmp, .kv = q.chunkAt(b.yeg, c, p, work.yeg_row), .qk = w.qk, .g = .{ q.chunkAt(b.g[0], c, p, fs.own_row), q.chunkAt(b.g[1], c, p, fs.own_row), 0, 0 }, .post = q.chunkAt(b.post, c, p, 16), .comb = q.chunkAt(b.comb, c, p, 64), .eps = eps, .rows = n, .np = 2 };
            if (e.qk % 16 != 0) return q.refuse(sched.Kernel.engram_gate);
            try q.go(sched.Kernel.engram_gate, .{ .x = @intCast(n), .y = 1, .z = 1, .threads = glue.mix_block }, .{e});
            try q.site(c, p, l, .attn, b.tmp, 0, .none, b.xa, next);
        } else try q.site(c, p, l, .attn, h, b.tmp, .pending, b.xa, next);

        const in: [4]Item = .{
            .{ .w = w.wqa, .xh = b.work, .ldx = D, .y = b.qa, .ldy = 1280, .dt = .bf16 },
            .{ .w = w.wkv, .xh = b.work + rows * fs.x_row, .ldx = D, .y = b.ykv, .ldy = 512, .dt = .bf16 },
            .{ .w = w.cwkv, .xh = b.work + 2 * rows * fs.x_row, .ldx = D, .y = b.ckv, .ldy = 512, .dt = .f32 },
            .{ .w = w.cgate, .xh = b.work + 3 * rows * fs.x_row, .ldx = D, .y = b.cgate, .ldy = 512, .dt = .f32 },
        };
        try q.linears(n, in[0..next.len], tables, pos);
        {
            var a: glue.QKvNormArgs = .{ .x = b.qa, .w = w.qn, .out = b.qr, .s0 = w.wqb.suh, .h0 = b.xq, .y = b.ykv, .wk = w.kvn, .cos = tables[0], .sin = tables[1], .pos = pos, .kout = b.win, .ring = s.st.ring[l], .slots = q.rowsAt("none", 0), .xs = 1280, .rows = n, .eps = eps };
            if (source) {
                a.s1 = w.iwqb.suh;
                a.h1 = b.xiq;
            }
            if (!glue.qKvNormOk(&a)) return q.refuse(sched.Kernel.q_kv_norm);
            try q.go(sched.Kernel.q_kv_norm, glue.qKvNormGrid(n), .{a});
        }
        if (source) {
            try q.keys(c, p, l, pool.?);
            try q.choose(c, p, l, pool.?, tables);
        }
        const wq = b.work;
        const xo = wq + work.q_bytes;
        const xu = xo + work.q_bytes;
        const at = xu + work.xu_bytes;
        try q.linears(n, &.{.{ .w = w.wqb, .xh = b.xq, .ldx = 1280, .y = wq, .ldy = heads * 512, .dt = .bf16, .rope = true }}, tables, pos);
        const ring = s.st.ring[l] + c.slot * slab.ring_bytes;
        {
            var a: fg.AttnArgs = .{ .q = wq, .win = b.win, .ring = ring, .sink = w.sink, .cos = tables[0], .sin = tables[1], .suh = w.woa_suh, .xh = xo, .start = @intCast(start), .rows = n, .heads = heads, .ring_size = slab.ring_rows, .scale = 0.04419417382415922 };
            if (pool) |k| {
                a.codes = s.st.planes[k][0] + c.base / 2 * slab.plane_row[0];
                a.scales = s.st.planes[k][1] + c.base / 2 * slab.plane_row[1];
                a.idx = q.chunkAt(b.top, c, p, ids * 8);
                a.n_idx = ids;
            }
            if (!fg.attnOk(&a)) return q.refuse(Kernel.fill_attn);
            try q.go(Kernel.fill_attn, fg.attnGrid(n, heads), .{a});
            const r: fg.RingArgs = .{ .win = b.win, .ring = ring, .start = @intCast(start), .rows = n, .ring_size = slab.ring_rows };
            if (!fg.ringOk(&r)) return q.refuse(Kernel.fill_ring);
            try q.go(Kernel.fill_ring, fg.ringGrid(n), .{r});
        }
        {
            var a: [8]Item = undefined;
            for (&a, &w.woa, 0..) |*i, v, g| i.* = .{ .w = v, .xh = xo + g * rows * 8192, .ldx = 4096, .y = b.iq[g / 4] + g % 4 * 2048, .ldy = 4096, .dt = .bf16, .next = .{ .suh = w.wob.suh, .xh = xu, .ld = 8192, .off = @intCast(1024 * g) } };
            try q.linears(n, &a, tables, pos);
            var o: [2]Item = undefined;
            for (&o, 0..) |*i, r| {
                var half = w.wob;
                half.K = @divExact(half.K, 2);
                half.T += r * 256 * 128 * @as(u64, @intCast(half.K2)); // half the 512 tiles of K
                i.* = .{ .w = half, .whole_k = w.wob.K, .xh = xu + r * 8192, .ldx = 8192, .y = at + r * rows * fs.own_row, .ldy = D, .dt = .f32 };
            }
            try q.linears(n, &o, tables, pos);
        }
        try q.site(c, p, l, .ffn, b.tmp, h, .{ .at = .{ at, at + rows * fs.own_row } }, q.chunkAt(b.xf, c, p, fs.x_row), &.{});
    }

    /// A kv source layer's rows into its stores: the raw rows, the closed pairs' compressed rows and their index keys.
    fn keys(q: *Queue, c: *const Chunk, p: usize, l: usize, pool: usize) Error!void {
        const s = q.base;
        const w = &s.w.layers[l];
        const b = &q.b;
        const first = c.part(p).first;
        const rows = c.part(p).n;
        const start = c.start + first;
        const raw: [2]u64 = .{ s.st.raws[2 * pool] + c.slot * slab.raw_bytes, s.st.raws[2 * pool + 1] + c.slot * slab.raw_bytes };
        const even: i32 = @intCast(rows / 2 * 2);
        const a: fg.CompressArgs = .{ .kv = b.ckv, .gate = b.cgate, .lat = b.lat2, .raw_kv = raw[0], .raw_gate = raw[1], .start = @intCast(start), .rows = even, .raw_rows = slab.raw_rows };
        if (!fg.compressOk(&a)) return q.refuse(Kernel.fill_compress);
        try q.go(Kernel.fill_compress, fg.compressGrid(even), .{a});
        if (rows % 2 != 0) { // the chunk's odd last row: a pair still open, in the raw stores alone
            const row = slab.raw_bytes / slab.raw_rows;
            const g = q.stream(.compute);
            for (raw, [_]u64{ b.ckv, b.cgate }) |to, from|
                try g.d.check(g.d.api.cuMemcpyDtoDAsync_v2(to + (start + rows - 1) % slab.raw_rows * row, from + (rows - 1) * row, row, g.handle), "cuMemcpyDtoDAsync");
        }
        const f = @divExact(even, 2);
        try q.store(c, first, f, pool, 0, .{ .kv = b.lat2, .w = w.cn, .lat = b.lat, .d = 512 });
        var r: glue.RArgs = .{};
        var warps: i32 = 0;
        fg.rotAdd(&r, &warps, f, 512, b.lat, 512, .bf16, w.iwk.suh, b.xl);
        if (warps <= 0) return q.refuse(sched.Kernel.rot_many);
        try q.go(sched.Kernel.rot_many, .{ .x = @intCast(@divTrunc(warps + 3, 4)), .y = 1, .z = 1, .threads = glue.dense_block }, .{r});
        try q.linears(f, &.{.{ .w = w.iwk, .xh = b.xl, .ldx = 512, .y = b.ikp, .ldy = 128, .dt = .bf16 }}, .{ 0, 0 }, 0);
        try q.store(c, first, f, pool, 2, .{ .kv = b.ikp, .w = w.ikn, .lat = 0, .d = 128 });
    }

    fn store(q: *Queue, c: *const Chunk, first: usize, f: i32, pool: usize, plane: usize, x: struct { kv: u64, w: u64, lat: u64, d: i32 }) Error!void {
        const st = &q.base.st;
        const a: glue.KvStoreArgs = .{
            .kv = x.kv,
            .w = x.w,
            .lat = x.lat,
            .cos = st.cos[1],
            .sin = st.sin[1],
            .gpos = q.rowsAt("gpos", first / 2),
            .codes = st.planes[pool][plane] + c.base / 2 * slab.plane_row[plane],
            .scales = st.planes[pool][plane + 1] + c.base / 2 * slab.plane_row[plane + 1],
            .target = q.rowsAt("target", first / 2),
            .rows = f,
            .d = x.d,
            .eps = eps,
        };
        if (!glue.kvStoreOk(&a)) return q.refuse(sched.Kernel.kv_store);
        try q.go(sched.Kernel.kv_store, glue.kvStoreGrid(f, x.d), .{a});
    }

    /// An index layer's lists for the part's rows, over the keys up to its end.
    fn choose(q: *Queue, c: *const Chunk, p: usize, l: usize, pool: usize, tables: [2]u64) Error!void {
        const s = q.base;
        const w = &s.w.layers[l];
        const b = &q.b;
        const first = c.part(p).first;
        const rows = c.part(p).n;
        const n: usize = @intCast((c.start + first + rows) / 2);
        const top = q.chunkAt(b.top, c, p, ids * 8);
        if (n <= ids) // every visible key
            return q.go(sched.Kernel.iota_vis, .{ .x = ids / 256, .y = @intCast(rows), .z = 1, .threads = 256 }, .{ q.rowsAt("vis", first), top, @as(i32, ids) });
        try q.linears(@intCast(rows), &.{.{ .w = w.iwqb, .xh = b.xiq, .ldx = 1280, .y = b.iq[0], .ldy = 4096, .dt = .bf16 }}, .{ 0, 0 }, 0);
        const r: glue.RopeQdArgs = .{ .x = b.iq[0], .out = b.iq[1], .cos = tables[0], .sin = tables[1], .pos = q.rowsAt("pos", first), .rows = @intCast(rows) };
        if (!glue.ropeQdOk(&r)) return q.refuse(sched.Kernel.rope_qd);
        try q.go(sched.Kernel.rope_qd, glue.ropeQdGrid(r.rows), .{r});
        try q.go(sched.Kernel.index_wts, .{ .x = @intCast(rows), .y = 4, .z = 1, .threads = 256 }, .{ b.xa, @as(i64, D), w.wproj, b.iw, @as(f32, 0.015625) });
        const step = work.scoreRows(n);
        const tmax = std.mem.alignForward(u64, b.work + step * ((n + 63) / 64) * 256, 16);
        var at: usize = 0;
        while (at < rows) : (at += step) {
            const m = @min(step, rows - at);
            const a: glue.IndexArgs = .{ .q = b.iq[1] + at * 8192, .k = s.st.planes[pool][2], .ks = s.st.planes[pool][3], .w = b.iw + at * 64, .vis = q.rowsAt("vis", first + at), .base = q.rowsAt("base", 0), .out = b.work, .tmax = tmax, .err = q.state + @offsetOf(fg.State, "err"), .rows = @intCast(m), .n = @intCast(n), .rb = 4 };
            if (!glue.indexOk(&a, 4)) return q.refuse(sched.Kernel.index_score_t2);
            try q.go(sched.Kernel.index_score_t2, .{ .x = @min(2 * s.sms, @as(u32, @intCast((n + 255) / 256))), .y = @intCast((m + 3) / 4), .z = 1, .threads = 128 }, .{a});
            const t: glue.IndexSelectArgs = .{ .score = a.out, .tmax = tmax, .vis = a.vis, .out = top + at * ids * 8, .rows = a.rows, .n = a.n, .k = ids };
            if (!glue.indexSelectOk(&t)) return q.refuse(sched.Kernel.index_select);
            try q.go(sched.Kernel.index_select, .{ .x = @intCast(m), .y = 1, .z = 1, .threads = 1024 }, .{t});
        }
    }
};
