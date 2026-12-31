//! tf-dsv41-card-round: the card of card.zig alone, on made-up rounds. Without arguments it prints its usage.
const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41");
const host = @import("round_host.zig");
const check = @import("round_check.zig").check;
const slab = dsv41.card.slab;
const cardz = dsv41.card_cuda;
const cache = cardz.cache;
const sched = cardz.sched;
const Io = std.Io;
const Case = host.Case;
const Host = host.Host;
const Opts = host.Opts;
const Part = host.Part;
const file = host.file;
const most = host.most;

/// What lies on the card for good, read back: the weights and the RoPE tables against their files.
fn readBack(h: *Host, o: *const Opts) !bool {
    var why: cache.Why = .{};
    var f = try cache.File.open(h.a, h.io, o.weights, .{}, &why);
    defer f.close(h.io);
    try h.c.ctx.makeCurrent();
    const buf = try h.a.alloc(u8, 64 << 20);
    defer h.a.free(buf);
    var bad: usize = 0;
    for (f.tensors) |*t| {
        const want = f.bytesOf(t);
        var at: usize = 0;
        while (at < want.len) {
            const n = @min(buf.len, want.len - at);
            try h.c.weights.download(@as(usize, @intCast(t.offset)) + at, buf[0..n]);
            if (!cardz.same(buf[0..n], want[at..][0..n])) {
                bad += 1;
                const k = std.mem.indexOfDiff(u8, buf[0..n], want[at..][0..n]).?;
                var many: usize = 0;
                for (buf[0..n], want[at..][0..n]) |x, y| many += @intFromBool(x != y);
                const first = buf[k];
                try h.c.weights.download(@as(usize, @intCast(t.offset)) + at, buf[0..n]);
                std.debug.print("on the card {s} is not the file's: {d} bytes, the first at {d}: 0x{x:0>2}, the file has 0x{x:0>2}; read again 0x{x:0>2}, {s}\n", .{ t.name, many, at + k, first, want[at + k], buf[k], if (std.mem.eql(u8, buf[0..n], want[at..][0..n])) "all right: the first read was wrong, not the card" else "still wrong: on the card" });
            }
            at += n;
        }
    }
    const step = h.c.rope.len / 4;
    const rows = (h.c.context + most + 1) * 128;
    for ([_][]const u8{ "rope-plain-cos.f32", "rope-plain-sin.f32", "rope-compressed-cos.f32", "rope-compressed-sin.f32" }, 0..) |name, i| {
        const all = try file(h.a, h.io, o.tables, name);
        defer h.a.free(all);
        var at: usize = 0;
        while (at < rows) {
            const n = @min(buf.len, rows - at);
            try h.c.rope.download(i * step + at, buf[0..n]);
            if (!cardz.same(buf[0..n], all[at..][0..n])) {
                bad += 1;
                std.debug.print("on the card {s} is not the file's, bytes {d} to {d}\n", .{ name, at, at + n });
            }
            at += n;
        }
    }
    return bad == 0;
}

/// KIND: timeout, peer, gpu, refused, round, index, nan, inf, engram0, engram1. Each must end in an error, then close.
fn fault(h: *Host, kind: []const u8) !bool {
    const parts: []const Part = &.{.{ .n = 5 }};
    try h.run(&.{ .parts = parts }, null);
    const eql = std.mem.eql;
    const t = h.now();
    const want_ms: f64 = @floatFromInt(h.c.s.wait_ns / 1_000_000);
    if (eql(u8, kind, "timeout") or eql(u8, kind, "peer")) h.answer = false;
    const rows: ?usize = if (eql(u8, kind, "engram0")) 0 else if (eql(u8, kind, "engram1")) 1 else null;
    h.withheld = rows;
    var other: ?std.Thread = null;
    if (eql(u8, kind, "peer")) other = try std.Thread.spawn(.{}, struct {
        fn f(x: *Host) void {
            x.pause(50_000);
            x.mem.fail(.link, .{ .why = .peer, .at = .r1, .group = 0, .step = 0 });
        }
    }.f, .{h});
    if (eql(u8, kind, "gpu")) h.c.s.w.layers[7].wqb.T = 0x1000; // an address nothing is mapped at
    if (eql(u8, kind, "refused")) h.c.s.w.layers[7].wqb.svh += 1;
    var other_case = h.case.*;
    if (eql(u8, kind, "round")) {
        other_case.pos0 += h.c.context;
        h.case = &other_case;
    }
    // the index kernel's err word of group B, set by hand: that the kernel sets it is its own test's business
    if (eql(u8, kind, "index")) {
        try h.c.ctx.makeCurrent();
        try h.c.status.upload(@offsetOf(sched.Status, "own") + @sizeOf(sched.Own), std.mem.asBytes(&@as(u32, 1)));
    }
    if (eql(u8, kind, "nan") or eql(u8, kind, "inf")) { // the embedding of the last row alone
        const emb = try h.a.dupe(u8, other_case.emb);
        for (std.mem.bytesAsSlice(u16, emb[4 * slab.x_row ..][0..slab.x_row])) |*x| x.* = if (kind[0] == 'n') 0x7fc0 else 0x7f80;
        other_case.emb = emb;
        h.case = &other_case;
    }
    const got = h.runOnly(&.{ .parts = parts }, null);
    if (other) |x| x.join();
    const ms = h.since(t) / 1e3;
    if (got) |_| {
        std.debug.print("fault {s}: the round ended WITHOUT an error\n", .{kind});
        return false;
    } else |err| std.debug.print("fault {s}: {t} after {d:.0} ms (wait limit {d:.0} ms)\n", .{ kind, err, ms, want_ms });
    // what the host saw is on the host's line, what a kernel saw on the card's
    const by_host = rows == null and !eql(u8, kind, "timeout") and !eql(u8, kind, "peer");
    if (by_host != (h.mem.fault(.host) != null) or (by_host and !eql(u8, kind, "gpu") and if (h.mem.fault(.card)) |f| f.why != .stopped else false)) {
        std.debug.print("fault {s}: on the wrong line\n", .{kind});
        return false;
    }
    if (rows) |j| {
        const f = h.mem.fault(.card) orelse return false;
        if (f.at != .engram or f.step != sched.engram_at[j]) {
            std.debug.print("fault {s}: the card's line names {t}, step {d}\n", .{ kind, f.at, f.step });
            return false;
        }
    }
    const again = h.card.check();
    const turn = h.c.turn.load(.acquire);
    const next = h.runOnly(&.{ .parts = parts }, null);
    if (h.c.turn.load(.acquire) != turn) {
        std.debug.print("fault {s}: the round after it was queued\n", .{kind});
        return false;
    }
    if (again) |_| return false else |err| std.debug.print("check again: {t}\n", .{err});
    if (next) |_| return false else |err| std.debug.print("a round after it: {t}\n", .{err});
    return true;
}

pub fn main(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    var o: Opts = .{};
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (!std.mem.startsWith(u8, args[i], "--")) {
            if (o.mode.len == 0) o.mode = args[i] else o.kind = args[i];
            continue;
        }
        const known = inline for (@typeInfo(Opts).@"struct".field_names) |f| {
            if (std.mem.eql(u8, args[i][2..], f) and i + 1 < args.len) {
                i += 1;
                @field(o, f) = args[i];
                break true;
            }
        } else false;
        if (!known) {
            std.debug.print("unknown option {s}\n", .{args[i]});
            return 2;
        }
    }
    const eql = std.mem.eql;
    const with_case = eql(u8, o.mode, "check") or eql(u8, o.mode, "fault") or eql(u8, o.mode, "stuck");
    if (o.weights.len == 0 or o.tables.len == 0 or !(with_case or eql(u8, o.mode, "memory") or eql(u8, o.mode, "weights"))) {
        std.debug.print("usage: tf-dsv41-card-round check|memory|stuck|weights N|fault KIND --weights FILE --tables DIR [--kernels DIR] [--lib LIBCUDA] [--streams N] [--pool N] [--context N] [--wait-ms N]\n", .{});
        return 2;
    }
    const case: Case = if (with_case) try .make(a) else undefined;
    var h = Host.open(a, init.gpa, io, &o, &case, eql(u8, o.mode, "memory")) catch |err| {
        std.debug.print("open: {t}\n", .{err});
        return 1;
    };
    var good = true;
    if (eql(u8, o.mode, "check")) good = try check(&h);
    if (eql(u8, o.mode, "weights")) for (0..try std.fmt.parseInt(usize, o.kind, 10)) |_| {
        good = try readBack(&h, &o) and good;
    };
    if (eql(u8, o.mode, "fault")) good = try fault(&h, o.kind);
    if (eql(u8, o.mode, "stuck")) { // (a kernel waits 600 s: the process must end with status 3 long before)
        h.answer = false;
        h.c.s.wait_ns = 600 * std.time.ns_per_s;
        h.runOnly(&.{ .parts = &.{.{ .n = 5 }} }, null) catch {};
        std.debug.print("FAIL stuck: the driver's wait came back\n", .{});
        good = false;
    }
    if (eql(u8, o.mode, "memory")) {
        try h.c.ctx.makeCurrent();
        const m = try h.c.ctx.memInfo();
        std.debug.print("open; {d} MiB of buffers; the card has {d} MiB free of {d}\n", .{ cuda.usage(false).device >> 20, m.free >> 20, m.total >> 20 });
    }
    const t = h.now();
    h.close();
    std.debug.print("closed in {d:.0} ms\n", .{@as(f64, @floatFromInt(t.durationTo(Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e6});
    return if (good) 0 else 1;
}
