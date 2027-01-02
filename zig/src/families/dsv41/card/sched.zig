//! A decode round's launches on the card: two row groups, a stream each. It never allocates, loads or waits.
const std = @import("std");
const cuda = @import("cuda");
const slab = @import("slab.zig");
const glue = @import("glue.zig");
const types = @import("sched_types.zig");
const Lin = glue.Lin;
const Desc = slab.Desc;

pub const layers = types.layers;
pub const rows_max = types.rows_max;
pub const engram_at = types.engram_at;
pub const Layer = types.Layer;
pub const Weights = types.Weights;
pub const State = types.State;
pub const Kernel = types.Kernel;
pub const Kernels = types.Kernels;
pub const Glue = types.Glue;
pub const Group = types.Group;
pub const Adapt = types.Adapt;
pub const Lora = types.Lora;
pub const Own = types.Own;
pub const Status = types.Status;
pub const poolOf = types.poolOf;
const z_bytes = types.z_bytes;
const cn_bytes = types.cn_bytes;
const D = slab.hidden;
const heads = 64;
const eps: f32 = 1e-20;
const hc_eps: f32 = 1e-6;
const vocab = slab.vocab;
/// The layers whose attention site leaves a tap of the streams it reads (config dspark_taps).
const first_tap = layers - slab.taps;
/// The index layer whose blocks the later ones choose from (config candidate_source).
const cand_source = 20;

pub const Sched = struct {
    k: Kernels,
    w: Weights,
    st: State,
    grp: [slab.max_groups]Group,
    streams: [slab.max_groups]cuda.Stream,
    /// By layer: group A's KV and compressed rows are stored.
    stored: [layers]cuda.Event,
    slab_at: u64, // the slab for the card
    wait_ns: u64,
    status: u64, // a Status on the card
    /// Pinned: each group's Glue on its way to the card, and its own words on their way back.
    out: *[slab.max_groups]Glue,
    back: *[slab.max_groups]Own,
    sms: u32,
    keys: usize, // the most positions the scratch holds scores for
    engram: bool,
    launches: usize = 0, // of the last round
    /// A test's broken order of B's rows after A's: no wait at all, or for A's window rows alone.
    broken: enum { no, no_wait, early } = .no,
    /// The last round's streams before the last post, a group (a test reads them).
    last: [slab.max_groups]u64 = @splat(0),
    /// Where queue is, for the message of a refused or failed launch.
    where: struct { kernel: Kernel = .poll, step: usize = 0, layer: usize = 0, group: usize = 0 } = .{},
    /// The R5-A adapter on the card (the entry and the per-layer LoRA) and the loop scratch;
    /// null: the stock or zero schedule (no adapter).
    adapt: ?Adapt = null,
    cd_omega: f32 = 0,
    /// Capture each round shape into a CUDA graph (link.cu reads Desc.epoch live when epoch == 0).
    graphs_on: bool = false,
    graph_fork: ?cuda.Event = null,
    graph_join: ?cuda.Event = null,
    graphs: [max_graphs]?GraphEntry = @splat(null),
    graph_next: usize = 0,
    graph_hits: u64 = 0,
    graph_captures: u64 = 0,

    pub const max_graphs = 32;
    pub const GraphKey = struct {
        groups: u32,
        count: [slab.max_groups]u32,
        start: [slab.max_groups]u32,
        head: u32,
        want: u32,
        taps: u32,
        engram: u32,
        bucket: u32,
        loop: u32,
    };
    pub const GraphEntry = struct {
        key: GraphKey,
        exec: cuda.graph.Exec,
        launches: usize,
        last: [slab.max_groups]u64,
    };

    pub const Error = cuda.Error || error{ CardRefused, BadRound };

    pub fn clearGraphs(s: *Sched) void {
        for (&s.graphs) |*slot| {
            if (slot.*) |*e| {
                e.exec.deinit();
                slot.* = null;
            }
        }
        s.graph_next = 0;
    }

    pub fn deinitGraphs(s: *Sched) void {
        s.clearGraphs();
        if (s.graph_fork) |*e| {
            e.deinit();
            s.graph_fork = null;
        }
        if (s.graph_join) |*e| {
            e.deinit();
            s.graph_join = null;
        }
    }

    /// What the launches of a round need from its descriptor, checked before the first one.
    pub fn accepts(s: *const Sched, d: *const Desc, context: usize, pool: usize, slots: usize) bool {
        if (d.rows < 1 or d.rows > slab.max_rows or d.groups < 1 or d.groups > slab.max_groups) return false;
        var at: u32 = 0;
        for (0..d.groups) |g| {
            if (d.start[g] != at or d.count[g] < 1 or d.count[g] > rows_max) return false;
            at += d.count[g];
        }
        if (at != d.rows or (d.engram != 0 and (d.engram != slab.engram_layers or !s.engram))) return false;
        if (d.bucket < 1024 or d.bucket > s.keys) return false;
        const head = std.enums.fromInt(slab.HeadOut, d.head) orelse return false;
        if (head == .candidates and (d.want < 1 or d.want > glue.head_want)) return false;
        for (0..d.rows) |i| {
            if (d.pos[i] < 0 or d.pos[i] >= context or d.pos[i] >= d.bucket or d.slot[i] < 0 or d.slot[i] >= slots) return false;
            if (d.base[i] < 0 or @mod(d.base[i], 2) != 0 or d.end[i] > pool) return false;
            // no position may reach the extent's last pair: open pairs of several rows write it at once
            if (d.base[i] + d.pos[i] + 2 >= d.end[i]) return false;
        }
        return d.ordered();
    }

    pub fn queue(s: *Sched, d: *const Desc) Error!void {
        if (!s.graphs_on or s.broken != .no or (d.groups > 1 and (s.graph_fork == null or s.graph_join == null))) {
            return s.queueDirect(d);
        }
        return s.queueGraph(d);
    }

    fn queueDirect(s: *Sched, d: *const Desc) Error!void {
        for (0..d.groups) |k| s.out[k].fill(d, k);
        return s.queueBody(d);
    }

    fn queueGraph(s: *Sched, d: *const Desc) Error!void {
        const sp = spanOf(d);
        if (sp <= 0 or sp > 17) return s.refuse(.attn_score);
        for (0..d.groups) |k| s.out[k].fill(d, k);
        const key: GraphKey = .{
            .groups = d.groups,
            .count = d.count,
            .start = d.start,
            .head = d.head,
            .want = d.want,
            .taps = d.taps,
            .engram = d.engram,
            .bucket = d.bucket,
            .loop = d.loop,
        };
        const s0 = s.streams[0];
        for (&s.graphs) |*slot| {
            if (slot.*) |*e| {
                if (std.meta.eql(e.key, key)) {
                    try e.exec.launchOn(s0);
                    s.launches = e.launches;
                    s.last = e.last;
                    s.graph_hits += 1;
                    return;
                }
            }
        }
        var dg = d.*;
        dg.epoch = 0; // link.cu reads Desc.epoch live from slab + TF_DS_CARD_DESC_OFF
        try cuda.graph.beginCapture(s0, .thread_local);
        var capturing = true;
        errdefer if (capturing) {
            if (cuda.graph.endCapture(s0)) |g_err| {
                var gg = g_err;
                gg.deinit();
            } else |_| {}
        };
        if (d.groups > 1) {
            try s.graph_fork.?.record(s0);
            try s.streams[1].wait(s.graph_fork.?);
        }
        try s.queueBody(&dg);
        if (d.groups > 1) {
            try s.graph_join.?.record(s.streams[1]);
            try s0.wait(s.graph_join.?);
        }
        var g = try cuda.graph.endCapture(s0);
        capturing = false;
        defer g.deinit();
        var exec = try g.instantiate();
        errdefer exec.deinit();
        try exec.upload(s0);
        try exec.launchOn(s0);
        const idx = s.graph_next;
        if (s.graphs[idx]) |*old_e| old_e.exec.deinit();
        s.graphs[idx] = .{ .key = key, .exec = exec, .launches = s.launches, .last = s.last };
        s.graph_next = (idx + 1) % max_graphs;
        s.graph_captures += 1;
    }

    fn queueBody(s: *Sched, d: *const Desc) Error!void {
        s.launches = 0;
        const n: usize = d.groups;
        const head: slab.HeadOut = @fromBackingInt(d.head);
        var cur: [slab.max_groups]u64 = undefined;
        for (0..n) |k| {
            const a = &s.grp[k];
            const g = &s.streams[k];
            s.where = .{ .kernel = .embed_init, .group = k };
            try g.d.check(g.d.api.cuMemcpyHtoDAsync_v2(a.glue, &s.out[k], @sizeOf(Glue), g.handle), "cuMemcpyHtoDAsync");
            const e: glue.EmbedArgs = .{ .emb = s.slab_at + slab.emb_off, .ids = a.gl("row"), .h = a.h[1], .pre = a.pre[0], .rows = @intCast(d.count[k]) };
            if (!glue.embedOk(&e)) return s.refuse(.embed_init);
            try s.go(.embed_init, k, .{ .x = glue.hcRowGrid(e.rows) }, glue.mix_block, 0, .{e});
            cur[k] = a.h[1];
        }
        const loop = d.loop != 0;
        const steps: usize = if (loop) slab.max_steps else layers;
        for (0..steps) |si| for (0..n) |k| {
            const l = slab.stepLayer(si, loop);
            s.where = .{ .step = si, .layer = l, .group = k };
            // before the wait for the last step's sum: the projection reads nothing of the round
            if (d.engram != 0 and s.w.layers[l].eng.T != 0) try s.engramRows(d, k, l);
            if (si > 0) try s.poll(k, glue.pollSum(s.place(d, k), si - 1, s.grp[k].G));
            try s.layer(d, k, l, si, slab.stepPass(si, loop), loop and l == slab.pass_core0, &cur[k]);
        };
        for (0..n) |k| {
            s.where = .{ .step = steps, .layer = layers, .group = k };
            try s.poll(k, glue.pollSum(s.place(d, k), steps - 1, s.grp[k].G));
            s.last[k] = cur[k];
            try s.headLaunches(d, k, cur[k], head);
            const g = &s.streams[k];
            try g.d.check(g.d.api.cuMemcpyDtoHAsync_v2(&s.back[k], s.own(k), @sizeOf(Own), g.handle), "cuMemcpyDtoHAsync");
        }
    }

    pub fn own(s: *const Sched, k: usize) u64 {
        return s.status + @offsetOf(Status, "own") + k * @sizeOf(Own);
    }

    fn place(s: *const Sched, d: *const Desc, k: usize) glue.At {
        return .{ .slab = s.slab_at, .state = s.status, .wait_ns = s.wait_ns, .epoch = d.epoch, .group = @intCast(k), .start = d.start[k], .rows = d.count[k] };
    }

    fn refuse(s: *Sched, k: Kernel) error{CardRefused} {
        s.where.kernel = k;
        return error.CardRefused;
    }

    pub fn go(s: *Sched, k: Kernel, stream: usize, grid: cuda.Dim3, threads: u32, shared: u32, values: anytype) cuda.Error!void {
        s.where.kernel = k;
        var args: cuda.Args = .{};
        inline for (values) |v| args.add(v);
        try cuda.launch.launch(s.k.get(k), .{ .grid = grid, .block = .{ .x = threads }, .shared = shared }, s.streams[stream], &args);
        s.launches += 1;
    }

    fn goGrid(s: *Sched, k: Kernel, stream: usize, g: glue.Grid, values: anytype) cuda.Error!void {
        try s.go(k, stream, .{ .x = g.x, .y = g.y, .z = g.z }, g.threads, 0, values);
    }

    pub fn poll(s: *Sched, k: usize, a: glue.PollArgs) Error!void {
        if (!glue.pollOk(&a)) return s.refuse(.poll);
        try s.go(.poll, k, .{}, glue.link_block, 0, .{a});
    }

    pub fn publish(s: *Sched, k: usize, a: glue.PublishArgs) Error!void {
        if (!glue.publishOk(&a)) return s.refuse(.publish);
        try s.go(.publish, k, .{ .x = glue.publishGrid(&a) }, glue.link_block, 0, .{a});
    }

    /// The state's copies, on group A's stream; the caller waits for it.
    pub fn spans(s: *Sched, a: glue.SpansArgs) Error!void {
        if (!glue.spansOk(&a)) return s.refuse(.spans);
        const n = glue.spansGrid(&a);
        if (n > 0) try s.go(.spans, 0, .{ .x = n }, glue.link_block, 0, .{a});
    }

    const Item = struct { w: *const Lin, xh: u64, ldx: i64, y: u64, ldy: i64, dt: glue.Dt, cos: u64 = 0, sin: u64 = 0 };

    /// Linears of one input step: a launch for each bit width.
    fn linears(s: *Sched, k: usize, rows: i32, items: []const Item) Error!void {
        const a = &s.grp[k];
        var z = a.Z;
        var cn: u64 = a.cn;
        inline for (.{ .{ 8, Kernel.glinear_k8 }, .{ 10, Kernel.glinear_k10 }, .{ 12, Kernel.glinear_k12 }, .{ 16, Kernel.glinear_k16 } }) |v| {
            var g: glue.GArgs = .{};
            var grid: i32 = 0;
            for (items) |i| if (i.w.K2 == v[0]) {
                if (g.n == glue.gmax) return s.refuse(v[1]);
                const l = g.add(&grid, &z, rows, i.w.*, i.xh, i.ldx, i.y, i.ldy, i.dt, cn);
                cn += @intCast(@divExact(i.w.N, 128) * 4);
                if (i.cos != 0) {
                    l.rcos = i.cos;
                    l.rsin = i.sin;
                    l.rpos = a.gl("pos");
                    l.rhd = 512;
                    l.rrd = 64;
                }
            };
            if (g.n > 0) {
                if (grid <= 0 or !glue.glinearOk(&g) or z - a.Z > z_bytes or cn - a.cn > cn_bytes) return s.refuse(v[1]);
                try s.go(v[1], k, .{ .x = @intCast(grid) }, glue.dense_block, glue.denseSmem(rows), .{g});
            }
        }
        for (items) |i| if (i.w.K2 != 8 and i.w.K2 != 10 and i.w.K2 != 12 and i.w.K2 != 16) return s.refuse(.glinear_k10);
    }

    fn rotate(s: *Sched, k: usize, rows: i32, x: u64, dt: glue.Dt, w: *const Lin, xh: u64) Error!void {
        var r: glue.RArgs = .{};
        var warps: i32 = 0;
        r.add(&warps, rows, w.K, x, w.K, dt, w.suh, xh);
        if (warps <= 0) return s.refuse(.rot_many);
        try s.go(.rot_many, k, .{ .x = @intCast(@divTrunc(warps + 3, 4)) }, glue.dense_block, 0, .{r});
    }

    /// Bytes of a kv source layer's rows into its pool: the compressed values (d 512) or the index keys (d 128).
    fn store(s: *Sched, k: usize, rows: i32, l: usize, kv: u64, gate: u64, d: i32, norm: u64, lat: u64, plane: usize) Error!void {
        const a = &s.grp[k];
        const p = poolOf(l).?;
        const ratio: usize = slab.pool_ratio[p];
        const v: glue.KvStoreArgs = .{
            .kv = kv,
            .gate = gate,
            .raw_kv = if (gate != 0) s.st.raws[2 * p] else 0,
            .raw_score = if (gate != 0) s.st.raws[2 * p + 1] else 0,
            .rslot = a.gl("rslot"),
            .gi = a.gl("gi"),
            .w = norm,
            .lat = lat,
            .cos = s.st.cos[1],
            .sin = s.st.sin[1],
            .gpos = if (ratio == 2) a.gl("gpos2") else a.gl("pos"),
            .codes = s.st.planes[p][plane],
            .scales = s.st.planes[p][plane + 1],
            .target = a.gl2("target", ratio),
            .rows = rows,
            .d = d,
            .flags = if (gate != 0) 2 else 0,
            .eps = eps,
        };
        if (!glue.kvStoreOk(&v)) return s.refuse(.kv_store);
        try s.goGrid(.kv_store, k, glue.kvStoreGrid(rows, d), .{v});
    }

    fn hc(a: *const Group, rows: i32, norm: u64, out: u64) glue.HcArgs {
        return .{ .post = a.post, .comb = a.comb, .nw = norm, .out = out, .eps = eps, .hc_eps = hc_eps, .rows = rows, .iters = 20, .part = a.part, .cnt = a.cnt };
    }

    /// The rows' Engram projection, once they are there.
    fn engramRows(s: *Sched, d: *const Desc, k: usize, l: usize) Error!void {
        const a = &s.grp[k];
        const w = &s.w.layers[l].eng;
        const R: i32 = @intCast(d.count[k]);
        const j = std.mem.indexOfScalar(usize, &engram_at, l) orelse return s.refuse(.poll);
        try s.poll(k, glue.pollEngram(s.place(d, k), l, j, a.eg));
        try s.rotate(k, R, a.eg, .bf16, w, a.xeg);
        try s.linears(k, R, &.{.{ .w = w, .xh = a.xeg, .ldx = slab.engram_k, .y = a.yeg, .ldy = 5 * D, .dt = .bf16 }});
    }

    /// The R5-A LoRA for (l, pass), when the loop schedule and adapter are active (core pass 1 + coda).
    fn layerLora(s: *const Sched, d: *const Desc, l: usize, pass: u8) ?*const Lora {
        if (d.loop == 0) return null;
        if (!((pass == 1 and l < slab.pass_core0 + slab.pass_layers) or (pass == 0 and l >= slab.pass_core0 + slab.pass_layers))) return null;
        const ad = &(s.adapt orelse return null);
        return if (ad.layers[l]) |*lo| lo else null;
    }

    /// R5-A LoRA A step: t = x @ A^T (the fp32 decode path, x_kind 0 bf16, a_kind 2 f32_t).
    fn loraA(s: *Sched, k: usize, t: u64, x: u64, ldx: u64, kk: u32, a_addr: u64, c: u32, rows: u32, g: u32, x_gstride: u64, a_gstride: u64) Error!void {
        const la = glue.LoopLoraAArgs{ .x = x, .a = a_addr, .t = t, .ldx = ldx, .x_gstride = x_gstride, .a_gstride = a_gstride, .k = kk, .c = c, .r = rows, .g = g, .x_kind = 0, .a_kind = 2 };
        if (!glue.loopLoraAOk(&la)) return s.refuse(.loop_lora_a);
        try s.go(.loop_lora_a, k, .{ .x = @intCast((rows + 3) / 4), .y = g, .z = c / 2 }, glue.link_block, 0, .{la});
    }

    /// R5-A LoRA B step: out += scale * (t @ B) (the fp32 decode path, b_kind 0, scale 2.0).
    fn loraB(s: *Sched, k: usize, t: u64, t_ld: u32, b: u64, out: u64, ldo: u64, n: u32, out_kind: u32, rows: u32, g: u32, t_gstride: u64, b_gstride: u64, o_gstride: u64) Error!void {
        const lb = glue.LoopLoraBArgs{ .t = t, .b = b, .out = out, .t_gstride = t_gstride, .b_gstride = b_gstride, .o_gstride = o_gstride, .ldo = ldo, .t_ld = t_ld, .n = n, .r = rows, .g = g, .out_kind = out_kind, .b_kind = 0, .scale = 2.0 };
        if (!glue.loopLoraBOk(&lb)) return s.refuse(.loop_lora_b);
        try s.go(.loop_lora_b, k, .{ .x = @intCast((n + 255) / 256), .y = @intCast((rows + 7) / 8), .z = g }, glue.link_block, 0, .{lb});
    }

    /// One single-output projection's R5-A LoRA: lora_a then lora_b.
    fn loraProj(s: *Sched, k: usize, t: u64, x: u64, ldx: u64, kk: u32, a_addr: u64, c: u32, b: u64, out: u64, ldo: u64, n: u32, out_kind: u32, rows: u32, g: u32, x_gstride: u64, a_gstride: u64, t_gstride: u64, b_gstride: u64, o_gstride: u64) Error!void {
        try s.loraA(k, t, x, ldx, kk, a_addr, c, rows, g, x_gstride, a_gstride);
        try s.loraB(k, t, if (c == 32) 32 else 16, b, out, ldo, n, out_kind, rows, g, t_gstride, b_gstride, o_gstride);
    }

    fn layer(s: *Sched, d: *const Desc, k: usize, l: usize, si: usize, pass: u8, turn: bool, cur: *u64) Error!void {
        const w = &s.w.layers[l];
        const a = &s.grp[k];
        const g = &s.streams[k];
        const R: i32 = @intCast(d.count[k]);
        const rd = @as(u64, d.count[k]) * D; // a partial's values
        const pool = poolOf(l);
        const ratio: usize = if (pool) |p| slab.pool_ratio[p] else 0;
        const cos = s.st.cos[@intFromBool(pool != null)];
        const sin = s.st.sin[@intFromBool(pool != null)];
        const source = pool != null and slab.pool_layers[pool.?] == l;
        const two = d.groups > 1;
        const lo = s.layerLora(d, l, pass);
        // the loop's ring: pass 0 the window ring, pass 1 the pass-1 ring (the core only)
        const ring = if (pass == 1) s.st.pass_ring[l - slab.pass_core0] else s.st.ring[l];
        // the loop turn: stash (pass 0) or restore/enter (pass 1) the group's residual + pre-mix at the core's entry
        if (turn) {
            // the pending post (the previous layer's MLP gather) applies to the residual first, as the HIP's turn does
            var hp = glue.HcArgs{ .np = 2, .g = .{ a.G, a.G + rd * 4, 0, 0 }, .x = cur.*, .xo = cur.*, .post = a.post, .comb = a.comb, .rows = R };
            if (!glue.hcOk(&hp)) return s.refuse(.hc_post);
            try s.go(.hc_post, k, .{ .x = glue.hcRowGrid(R) }, glue.mix_block, 0, .{hp});
            const h_bytes: u64 = @as(u64, d.count[k]) * 4 * D * 2;
            const pre_bytes: u64 = @as(u64, d.count[k]) * 4 * 4;
            const st = s.streams[k];
            if (pass == 0) {
                // the whole [rows, hc, D] residual and [rows, hc] pre-mix (matching round.zig's anchor_h / anchor_pre)
                try st.d.check(st.d.api.cuMemcpyDtoDAsync_v2(s.st.anchor[k], cur.*, h_bytes, st.handle), "cuMemcpyDtoDAsync");
                try st.d.check(st.d.api.cuMemcpyDtoDAsync_v2(s.st.anchor_pre[k], a.pre[0], pre_bytes, st.handle), "cuMemcpyDtoDAsync");
            } else {
                try st.d.check(st.d.api.cuMemcpyDtoDAsync_v2(a.pre[0], s.st.anchor_pre[k], pre_bytes, st.handle), "cuMemcpyDtoDAsync");
                if (s.adapt) |ad| {
                    // the R5-A entry transform: the anchor + the current residual -> the new residual
                    const rows = d.count[k];
                    const rs = rows * 4;
                    const out = a.other(cur.*);
                    var m = glue.LoopEntryMidArgs{ .anchor = s.st.anchor[k], .s = cur.*, .a = ad.entry.a, .mid = ad.mid[k], .stat = ad.stat[k], .rs = @intCast(rs), .d = D };
                    if (!glue.loopEntryMidOk(&m)) return s.refuse(.loop_entry_mid);
                    try s.go(.loop_entry_mid, k, .{ .x = @intCast(rs) }, glue.entry_block, 0, .{m});
                    var o = glue.LoopEntryOutArgs{ .anchor = s.st.anchor[k], .s = cur.*, .stat = ad.stat[k], .mid = ad.mid[k], .b = ad.entry.b, .gs = ad.entry.gs, .gm = ad.entry.gm, .out = out, .r = @intCast(rows), .hc = 4, .d = D };
                    if (!glue.loopEntryOutOk(&o)) return s.refuse(.loop_entry_out);
                    try s.go(.loop_entry_out, k, .{ .x = @intCast(rs), .y = @intCast((D + 255) / 256) }, glue.link_block, 0, .{o});
                    if (s.cd_omega != 0) {
                        try st.d.check(st.d.api.cuMemcpyDtoDAsync_v2(s.st.anchor[k], cur.*, h_bytes, st.handle), "cuMemcpyDtoDAsync");
                    }
                    cur.* = out;
                } else {
                    try st.d.check(st.d.api.cuMemcpyDtoDAsync_v2(cur.*, s.st.anchor[k], h_bytes, st.handle), "cuMemcpyDtoDAsync");
                }
            }
        }

        const cd_coda = d.loop != 0 and pass == 0 and l == slab.pass_core0 + slab.pass_layers and s.adapt != null and s.cd_omega != 0;
        if (cd_coda) {
            var hp = glue.HcArgs{ .np = 2, .g = .{ a.G, a.G + rd * 4, 0, 0 }, .x = cur.*, .xo = cur.*, .post = a.post, .comb = a.comb, .rows = R };
            if (!glue.hcOk(&hp)) return s.refuse(.hc_post);
            try s.go(.hc_post, k, .{ .x = glue.hcRowGrid(R) }, glue.mix_block, 0, .{hp});
            const cd: glue.LoopCdArgs = .{ .final = cur.*, .ref = s.st.anchor[k], .out = cur.*, .rs = d.count[k] * 4, .d = D, .omega = s.cd_omega };
            if (!glue.loopCdOk(&cd)) return s.refuse(.loop_cd);
            try s.go(.loop_cd, k, .{ .x = cd.rs }, glue.entry_block, 0, .{cd});
        }

        // the attention site: the pending post, collapse, norm, rotations and the next coefficients
        var post = l > 0 and !turn and !cd_coda;
        if (d.engram != 0 and w.eng.T != 0) {
            const e: glue.EngramArgs = .{ .h = cur.*, .out = cur.*, .kv = a.yeg, .qk = w.qk, .g = .{ a.G, a.G + rd * 4, 0, 0 }, .post = a.post, .comb = a.comb, .eps = eps, .rows = R, .np = if (post) 2 else 0 };
            if (!glue.engramOk(&e)) return s.refuse(.engram_gate);
            try s.go(.engram_gate, k, .{ .x = @intCast(R) }, glue.mix_block, 0, .{e});
            post = false;
        }
        {
            var h = hc(a, R, w.an, a.xA);
            h.x = cur.*;
            h.@"fn" = w.fn_a;
            h.scale = w.sc_a;
            h.base = w.ba_a;
            h.pre_in = a.pre[0];
            h.pre_out = a.pre[1];
            if (post) {
                h.np = 2;
                h.g = .{ a.G, a.G + rd * 4, 0, 0 };
                h.xo = a.other(cur.*);
            }
            for ([_]*const Lin{ &w.wqa, &w.wkv, &w.cwkv, &w.cgate }, 0..) |r, i| if (r.T != 0) {
                h.rot_s[i] = r.suh;
                h.rot_o[i] = a.xa + i * rd * 2;
            };
            if (d.taps != 0 and l >= first_tap) {
                h.tap = a.taps + (l - first_tap) * D * 2;
                h.tap_ld = slab.taps * D;
            }
            if (!glue.hcOk(&h)) return s.refuse(.hc_site);
            try s.go(.hc_site, k, .{ .x = glue.hcSiteGrid(R) }, glue.mix_block, 0, .{h});
            if (post) cur.* = h.xo;
        }
        {
            var v: [4]Item = undefined;
            var n: usize = 2;
            v[0] = .{ .w = &w.wqa, .xh = a.xa, .ldx = D, .y = a.qa, .ldy = 1280, .dt = .bf16 };
            v[1] = .{ .w = &w.wkv, .xh = a.xa + rd * 2, .ldx = D, .y = a.ykv, .ldy = 512, .dt = .bf16 };
            if (source) {
                v[2] = .{ .w = &w.cwkv, .xh = a.xa + 2 * rd * 2, .ldx = D, .y = a.ckv, .ldy = 512, .dt = if (ratio == 1) .bf16 else .f32 };
                n = 3;
                if (ratio == 2) {
                    v[3] = .{ .w = &w.cgate, .xh = a.xa + 3 * rd * 2, .ldx = D, .y = a.cgate, .ldy = 512, .dt = .f32 };
                    n = 4;
                }
            }
            try s.linears(k, R, v[0..n]);
        }
        if (lo) |lp| {
            const ad = &s.adapt.?;
            try s.loraA(k, ad.t[k], a.xA, D, D, lp.in_a, 32, @intCast(R), 1, 0, 0);
            try s.loraB(k, ad.t[k], 32, lp.wq_a_b, a.qa, 1280, 1280, 0, @intCast(R), 1, 0, 0, 0);
            try s.loraB(k, ad.t[k] + 64, 32, lp.wkv_b, a.ykv, 512, 512, 0, @intCast(R), 1, 0, 0, 0);
        }
        if (two and k > 0 and s.broken != .no_wait) try g.wait(s.stored[l]);
        const index = w.iwqb.T != 0;
        const keys: usize = if (ratio != 0) d.bucket / ratio else 0;
        // the top-k takes every key it scans: no query, no scores
        const all = index and l != cand_source and keys <= glue.index_k;
        const query = index and !all;
        {
            var n: glue.QKvNormArgs = .{ .x = a.qa, .w = w.qn, .out = a.qr, .s0 = w.wqb.suh, .h0 = a.xq, .y = a.ykv, .wk = w.kvn, .cos = cos, .sin = sin, .pos = a.gl("pos"), .ring = ring, .slots = a.gl("wslot"), .xs = 1280, .rows = R, .eps = eps };
            if (d.loop == 0 and s.st.pass_ring[0] != 0 and l >= slab.pass_core0 and l < slab.pass_core0 + slab.pass_layers) {
                n.kout = s.st.pass_ring[l - slab.pass_core0];
                n.pad0 = 1;
            }
            if (query) {
                n.s1 = w.iwqb.suh;
                n.h1 = a.xiq;
            }
            if (!glue.qKvNormOk(&n)) return s.refuse(.q_kv_norm);
            try s.goGrid(.q_kv_norm, k, glue.qKvNormGrid(R), .{n});
        }
        const early = s.broken == .early and source;
        if (two and k == 0 and early) {
            try s.stored[l].record(g.*);
            // held until the test has seen B's layer end (R1's flag is rank 1's own: unused on the card)
            var late = glue.pollSum(s.place(d, k), l, a.xd);
            late.flag = @intCast(slab.flagAt(.r1, k, l));
            late.bytes = 16;
            try s.poll(k, late);
        }
        // before the event: B's rows may pick these, and a pair cut by the boundary is compressed in B from A's raw row
        if (source) {
            try s.store(k, R, l, a.ckv, if (ratio == 2) a.cgate else 0, 512, w.cn, a.lat, 0);
            try s.rotate(k, R, a.lat, .bf16, &w.iwk, a.xik);
            try s.linears(k, R, &.{.{ .w = &w.iwk, .xh = a.xik, .ldx = 512, .y = a.ikp, .ldy = 128, .dt = .bf16 }});
            try s.store(k, R, l, a.ikp, 0, 128, w.ikn, a.ik, 2);
        }
        if (two and k == 0 and !early) try s.stored[l].record(g.*);
        {
            const v = [_]Item{
                .{ .w = &w.wqb, .xh = a.xq, .ldx = 1280, .y = a.q, .ldy = heads * 512, .dt = .bf16, .cos = if (lo != null) 0 else cos, .sin = if (lo != null) 0 else sin },
                .{ .w = &w.iwqb, .xh = a.xiq, .ldx = 1280, .y = a.iq, .ldy = 4096, .dt = .bf16 },
            };
            try s.linears(k, R, v[0..if (query) 2 else 1]);
        }
        if (lo) |lp| {
            const ad = &s.adapt.?;
            try s.loraProj(k, ad.t[k], a.qr, 1280, 1280, lp.wq_b_a, 16, lp.wq_b_b, a.q, heads * 512, heads * 512, 0, @intCast(R), 1, 0, 0, 0, 0, 0);
            const rh: glue.RopeHeadsArgs = .{ .x = a.q, .cos = cos, .sin = sin, .pos = a.gl("pos"), .rows = R, .h = heads, .hd = 512, .rd = 64, .flags = 0 };
            if (!glue.ropeHeadsOk(&rh)) return s.refuse(.rope_heads);
            try s.goGrid(.rope_heads, k, glue.ropeHeadsGrid(R, heads, 64), .{rh});
        }
        if (all) {
            const n: i32 = @intCast(keys);
            try s.go(.iota_vis, k, .{ .x = @intCast((keys + 255) / 256), .y = @intCast(R) }, 256, 0, .{ a.gl2("vis", ratio), a.top, n });
        } else if (query) {
            try s.choose(k, R, l, ratio, keys, cos, sin);
        }
        {
            var t: glue.AttnArgs = .{ .q = a.q, .ring = ring, .pos = a.gl("pos"), .rbase = a.gl("rbase"), .sink = w.sink, .scores = a.sc, .out = a.o, .cos = cos, .sin = sin, .suh = w.woa_suh, .xh = a.xo, .rows = R, .heads = heads, .ring_size = slab.ring_rows, .gh = 8, .flags = 1, .scale = 0.04419417382415922 };
            if (pool) |p| {
                t.codes = s.st.planes[p][0];
                t.scales = s.st.planes[p][1];
                t.idx = a.top;
                t.n_idx = if (keys < glue.index_k) @intCast(keys) else glue.index_k;
                t.cbase = a.gl2("cbase", ratio);
            }
            if (!glue.attnOk(&t, spanOf(d))) return s.refuse(.attn_score);
            try s.goGrid(.attn_score, k, glue.attnScoreGrid(R, heads, t.n_idx), .{t});
            try s.goGrid(.attn_value, k, glue.attnValueGrid(R, heads), .{t});
        }
        if (lo) |lp| {
            const ad = &s.adapt.?;
            var v: [8]Item = undefined;
            for (&w.woa, 0..) |*wo, i| {
                v[i] = .{ .w = wo, .xh = a.xo + i * d.count[k] * 8192, .ldx = 4096, .y = a.u + i * 2048, .ldy = 8192, .dt = .bf16 };
            }
            try s.linears(k, R, &v);
            try s.loraProj(k, ad.t[k], a.o, 32768, 4096, lp.wo_a_a, 16, lp.wo_a_b, a.u, 8192, 1024, 0, @intCast(R), 8, 4096, 65536, @as(u64, @intCast(R)) * 16, 16384, 1024);
            try s.rotate(k, R, a.u, .bf16, &w.wob, a.xb);
            try s.linears(k, R, &.{.{ .w = &w.wob, .xh = a.xb, .ldx = 8192, .y = a.at, .ldy = D, .dt = .f32 }});
            try s.loraProj(k, ad.t[k], a.u, 8192, 8192, lp.wo_b_a, 16, lp.wo_b_b, a.at, D, D, 1, @intCast(R), 1, 0, 0, 0, 0, 0);
        } else {
            var p: glue.PairArgs = .{};
            var grid: i32 = 0;
            var z = a.Z;
            var cn = a.cn;
            for (&w.woa, 0..) |*v, i| {
                const q = p.add(&grid, &z, R, v.*, a.xo + i * d.count[k] * 8192, 4096, a.u + i * 2048, 8192, .bf16, cn);
                q.rsuh = w.wob.suh;
                q.rxh = a.xb;
                q.ldr = 8192;
                q.roff = @intCast(i * 1024);
                cn += @intCast(@divExact(v.N, 128) * 4);
            }
            _ = p.add(&grid, &z, R, w.wob, a.xb, 8192, a.at, D, .f32, cn);
            const kernel: Kernel = if (w.wob.K2 == 8) .glinear_pair_k8 else if (w.wob.K2 == 10) .glinear_pair_k10 else .glinear_pair_k12;
            if (grid <= 0 or (w.wob.K2 != 8 and w.wob.K2 != 10 and w.wob.K2 != 12) or !glue.pairOk(&p) or z - a.Z > z_bytes) return s.refuse(kernel);
            try s.go(kernel, k, .{ .x = @intCast(grid) }, glue.dense_block, glue.denseSmem(R), .{ p, a.ctl });
        }
        // the ffn site's critical path, the router, out
        var h = hc(a, R, w.fnw, a.xF);
        h.@"fn" = w.fn_f;
        h.scale = w.sc_f;
        h.base = w.ba_f;
        h.pre_in = a.pre[1];
        h.pre_out = a.pre[0];
        h.x = cur.*;
        h.xo = a.other(cur.*);
        h.np = 1;
        h.g[0] = a.at;
        h.rot_s = .{ w.w1.suh, w.w3.suh, 0, 0 };
        h.rot_o = .{ a.xs, a.xs + rd * 2, 0, 0 };
        if (!glue.hcOk(&h)) return s.refuse(.hc_row);
        try s.go(.hc_row, k, .{ .x = glue.hcRowGrid(R) }, glue.mix_block, 0, .{h});
        cur.* = h.xo;
        const gate_w = if (lo) |lp| (if (lp.gate != 0) lp.gate else w.gate) else w.gate;
        const gate_b = if (lo) |lp| (if (lp.bias != 0) lp.bias else w.bias) else w.bias;
        const t: glue.GateLogitsArgs = .{ .x = a.xF, .w = gate_w, .lg = a.lg, .xs = D, .rows = R };
        if (!glue.gateLogitsOk(&t)) return s.refuse(.gate_logits);
        try s.go(.gate_logits, k, .{ .x = 384, .y = @intCast(@divTrunc(R + 3, 4)) }, glue.gate_logits_block, 0, .{t});
        const r: glue.RoutePartsArgs = .{ .s = a.lg, .bias = gate_b, .pick = a.pick, .wts = a.wts, .scale = 1.5, .shared_id = 384, .ne = 384, .topk = slab.slots, .slots = slab.slots };
        if (!glue.routePartsOk(&r)) return s.refuse(.route_parts);
        try s.go(.route_parts, k, .{ .x = @intCast(R) }, glue.route_parts_block, 0, .{r});
        try s.publish(k, glue.publishX(s.place(d, k), si, a.xF, a.pick, a.wts));
        if (d.taps != 0 and l == layers - 1) try s.publish(k, glue.publishTaps(s.place(d, k), a.taps));
        // what the experts' time covers: the next coefficients and the shared expert
        h.x = cur.*;
        h.np = 0;
        h.g[0] = 0;
        if (!glue.hcOk(&h)) return s.refuse(.hc_coef);
        try s.go(.hc_coef, k, .{ .x = glue.hcCoefGrid(R) }, glue.mix_block, 0, .{h});
        try s.linears(k, R, &.{
            .{ .w = &w.w1, .xh = a.xs, .ldx = D, .y = a.g, .ldy = 2304, .dt = .f32 },
            .{ .w = &w.w3, .xh = a.xs + rd * 2, .ldx = D, .y = a.uu, .ldy = 2304, .dt = .f32 },
        });
        if (lo) |lp| {
            const ad = &s.adapt.?;
            try s.loraA(k, ad.t[k], a.xF, D, D, lp.sh_a, 32, @intCast(R), 1, 0, 0);
            try s.loraB(k, ad.t[k], 32, lp.w1_b, a.g, 2304, 2304, 1, @intCast(R), 1, 0, 0, 0);
            try s.loraB(k, ad.t[k] + 64, 32, lp.w3_b, a.uu, 2304, 2304, 1, @intCast(R), 1, 0, 0, 0);
            const m: glue.SwigluArgs = .{ .g = a.g, .u = a.uu, .suh = w.w2.suh, .h = ad.out[k], .ld = 2304, .ldh = 2304, .width = 2304, .rows = R, .limit = 10 };
            if (!glue.swigluOk(&m)) return s.refuse(.swiglu);
            try s.go(.swiglu, k, .{ .x = glue.swigluPlainGrid(R, 2304) }, glue.swiglu_block, 0, .{m});
            try s.rotate(k, R, ad.out[k], .bf16, &w.w2, a.xd);
            try s.linears(k, R, &.{.{ .w = &w.w2, .xh = a.xd, .ldx = 2304, .y = a.G + rd * 4, .ldy = D, .dt = .f32 }});
            try s.loraProj(k, ad.t[k], ad.out[k], 2304, 2304, lp.w2_a, 16, lp.w2_b, a.G + rd * 4, D, D, 1, @intCast(R), 1, 0, 0, 0, 0, 0);
        } else {
            const m: glue.SwigluArgs = .{ .g = a.g, .u = a.uu, .suh = w.w2.suh, .h = a.xd, .ld = 2304, .ldh = 2304, .width = 2304, .rows = R, .limit = 10 };
            if (!glue.swigluOk(&m)) return s.refuse(.swiglu_rot);
            try s.go(.swiglu_rot, k, .{ .x = glue.swigluGrid(R, 2304) }, glue.swiglu_block, 0, .{m});
            try s.linears(k, R, &.{.{ .w = &w.w2, .xh = a.xd, .ldx = 2304, .y = a.G + rd * 4, .ldy = D, .dt = .f32 }});
        }
    }

    /// An index layer's 512 ids a row, chosen among its pool's `keys` scanned rows by their scores.
    fn choose(s: *Sched, k: usize, R: i32, l: usize, ratio: usize, keys: usize, cos: u64, sin: u64) Error!void {
        const w = &s.w.layers[l];
        const a = &s.grp[k];
        const p = poolOf(l).?;
        const q: glue.RopeQdArgs = .{ .x = a.iq, .out = a.iq4, .cos = cos, .sin = sin, .pos = a.gl("pos"), .rows = R };
        if (!glue.ropeQdOk(&q)) return s.refuse(.rope_qd);
        try s.goGrid(.rope_qd, k, glue.ropeQdGrid(R), .{q});
        try s.go(.index_wts, k, .{ .x = @intCast(R), .y = 4 }, 256, 0, .{ a.xA, @as(i64, D), w.wproj, a.iw, @as(f32, 0.015625) });
        const among = l > cand_source and keys > glue.index_pool * 8; // the pool of layer 20 holds fewer than every block
        const n: i32 = @intCast(keys);
        const i: glue.IndexArgs = .{
            .q = a.iq4,
            .k = s.st.planes[p][2],
            .ks = s.st.planes[p][3],
            .w = a.iw,
            .vis = a.gl2("vis", ratio),
            .base = a.gl2("cbase", ratio),
            .out = a.score,
            .tmax = a.tmax,
            .bmax = if (l == cand_source) a.bmax else 0,
            .cblk = if (among) a.cblk else 0,
            .err = s.own(k) + @offsetOf(Own, "err"),
            .rows = R,
            .n = n,
            .rb = if (n <= 16384) 1 else if (n <= 65536) 2 else 4,
        };
        if (!glue.indexOk(&i, if (among) 0 else 4)) return s.refuse(if (among) .index_cand else .index_score_t2);
        if (among) {
            try s.go(.index_cand, k, .{ .x = 64, .y = @intCast(R) }, 128, 0, .{i});
        } else {
            try s.go(.index_score_t2, k, .{ .x = @min(2 * s.sms, @as(u32, @intCast((keys + 255) / 256))), .y = @intCast(@divTrunc(R + i.rb - 1, i.rb)) }, 128, 0, .{i});
        }
        const t: glue.IndexSelectArgs = .{ .score = a.score, .tmax = a.tmax, .bmax = i.bmax, .vis = i.vis, .cblk = i.cblk, .out = a.top, .pool = if (l == cand_source) a.cblk else 0, .rows = R, .n = n, .k = glue.index_k };
        if (!glue.indexSelectOk(&t)) return s.refuse(.index_select);
        try s.go(.index_select, k, .{ .x = @intCast(if (t.pool != 0) 2 * R else R) }, 1024, 0, .{t});
    }

    /// The last post, collapse, norm, both vocabulary halves, and what the round's head mode asks of the logits.
    fn headLaunches(s: *Sched, d: *const Desc, k: usize, cur: u64, mode: slab.HeadOut) Error!void {
        const a = &s.grp[k];
        const R: i32 = @intCast(d.count[k]);
        var h = hc(a, R, s.w.norm, a.xN);
        h.x = cur;
        h.xo = a.other(cur);
        h.np = 2;
        h.g = .{ a.G, a.G + @as(u64, d.count[k]) * D * 4, 0, 0 };
        h.pre_in = a.pre[0];
        h.rot_s[0] = s.w.head.suh;
        h.rot_o[0] = a.xh;
        if (!glue.hcOk(&h)) return s.refuse(.hc_row);
        try s.go(.hc_row, k, .{ .x = glue.hcRowGrid(R) }, glue.mix_block, 0, .{h});
        try s.linears(k, R, &.{.{ .w = &s.w.head, .xh = a.xh, .ldx = D, .y = a.logits, .ldy = vocab, .dt = .f32 }});
        const tiles: cuda.Dim3 = .{ .x = glue.headTiles(vocab), .y = @intCast(R) };
        const out = switch (mode) {
            .full => a.logits,
            .argmax => out: {
                const t: glue.HeadArgmaxArgs = .{ .logits = a.logits, .out = a.tok, .scratch = a.amax, .ld = vocab, .n = vocab, .rows = R };
                if (!glue.headArgmaxOk(&t)) return s.refuse(.head_argmax);
                try s.go(.head_argmax, k, tiles, glue.argmax_block, 0, .{t});
                break :out a.tok;
            },
            .candidates => out: {
                const t: glue.HeadTopkArgs = .{ .logits = a.logits, .out = a.cand, .scratch = a.topk, .ld = vocab, .stride = slab.cand_stride, .n = vocab, .rows = R, .want = @intCast(d.want), .first = 1 };
                if (!glue.headTopkOk(&t)) return s.refuse(.head_topk);
                try s.go(.head_topk, k, tiles, glue.topk_block, 0, .{t});
                break :out a.cand;
            },
        };
        try s.publish(k, glue.publishHead(s.place(d, k), mode, out));
        // after the flag: the iGPU need not wait for it, the host takes no token before check()
        const f: glue.HeadFiniteArgs = .{ .logits = a.logits, .out = s.own(k) + @offsetOf(Own, "odd"), .ld = vocab, .n = vocab, .rows = R };
        if (!glue.headFiniteOk(&f)) return s.refuse(.head_finite);
        try s.go(.head_finite, k, tiles, glue.finite_block, 0, .{f});
    }
};

/// The most consecutive positions of one stream in the round: its groups may overlap.
fn spanOf(d: *const Desc) i32 {
    var most: i64 = 1;
    var first: usize = 0;
    for (0..d.rows) |i| {
        if (d.slot[i] != d.slot[first]) first = i;
        most = @max(most, d.pos[i] - d.pos[first] + 1);
    }
    return @intCast(most);
}
