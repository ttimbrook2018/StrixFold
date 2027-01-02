//! slab.zig against the C header, and its rules: no overlap, the epoch, the row split, the messages, the state's bytes.
const std = @import("std");
const slab = @import("slab.zig");
const C = @import("card_slab_h");
const t = std.testing;

fn sameFields(comptime Z: type, comptime H: type) !void {
    try t.expectEqual(@sizeOf(H), @sizeOf(Z));
    const names = @typeInfo(Z).@"struct".field_names;
    try t.expectEqual(@typeInfo(H).@"struct".field_names.len, names.len);
    inline for (names) |n| {
        try t.expectEqual(@offsetOf(H, n), @offsetOf(Z, n));
        try t.expectEqual(@sizeOf(@FieldType(H, n)), @sizeOf(@FieldType(Z, n)));
    }
}

test "the C header's values are slab.zig's, every one" {
    const same = .{
        .{ C.TF_DS_CARD_SLAB_MAGIC, slab.magic },          .{ C.TF_DS_CARD_SLAB_VERSION, slab.version },
        .{ C.TF_DS_CARD_ROWS, slab.max_rows },             .{ C.TF_DS_CARD_GROUPS, slab.max_groups },
        .{ C.TF_DS_CARD_GROUP_ROWS, slab.max_group_rows }, .{ C.TF_DS_CARD_LAYERS, slab.layers },
        .{ C.TF_DS_CARD_MAX_STEPS, slab.max_steps },
        .{ C.TF_DS_CARD_D, slab.hidden },                  .{ C.TF_DS_CARD_SLOTS, slab.slots },
        .{ C.TF_DS_CARD_TAPS, slab.taps },                 .{ C.TF_DS_CARD_ENGRAM_LAYERS, slab.engram_layers },
        .{ C.TF_DS_CARD_ENGRAM_K, slab.engram_k },         .{ C.TF_DS_CARD_VOCAB, slab.vocab },
        .{ C.TF_DS_CARD_CAND_STRIDE, slab.cand_stride },   .{ C.TF_DS_CARD_HEAD_OFF, slab.head_off },
        .{ C.TF_DS_CARD_FAULT_OFF, slab.fault_off },       .{ C.TF_DS_CARD_DESC_OFF, slab.desc_off },
        .{ C.TF_DS_CARD_FLAG_GROUP, slab.flag_group },     .{ C.TF_DS_CARD_FLAG_STEP, slab.flag_step },
        .{ C.TF_DS_CARD_PUB_OFF, slab.Flag.pub_x.off() },  .{ C.TF_DS_CARD_RET_OFF, slab.Flag.ret.off() },
        .{ C.TF_DS_CARD_R1_OFF, slab.Flag.r1.off() },      .{ C.TF_DS_CARD_TAPSF_OFF, slab.Flag.taps.off() },
        .{ C.TF_DS_CARD_HEADF_OFF, slab.Flag.head.off() }, .{ C.TF_DS_CARD_ENGRAMF_OFF, slab.Flag.engram.off() },
        .{ C.TF_DS_CARD_X_OFF, slab.x_off },               .{ C.TF_DS_CARD_PICK_OFF, slab.pick_off },
        .{ C.TF_DS_CARD_WTS_OFF, slab.wts_off },           .{ C.TF_DS_CARD_X_STEP, slab.x_step },
        .{ C.TF_DS_CARD_P0_OFF, slab.part0_off },          .{ C.TF_DS_CARD_P1_OFF, slab.part1_off },
        .{ C.TF_DS_CARD_SUM_OFF, slab.sum_off },           .{ C.TF_DS_CARD_P_STEP, slab.part_step },
        .{ C.TF_DS_CARD_EMB_OFF, slab.emb_off },           .{ C.TF_DS_CARD_ENGRAM_OFF, slab.engram_off },
        .{ C.TF_DS_CARD_ENGRAM_STEP, slab.engram_step },   .{ C.TF_DS_CARD_TAPS_OFF, slab.taps_off },
        .{ C.TF_DS_CARD_TOK_OFF, slab.tok_off },           .{ C.TF_DS_CARD_CAND_OFF, slab.cand_off },
        .{ C.TF_DS_CARD_LOGITS_OFF, slab.logits_off },     .{ C.TF_DS_CARD_STATE_OFF, slab.state_off },
        .{ C.TF_DS_CARD_STATE_STEP, slab.state_step },     .{ C.TF_DS_CARD_STATE_BUFS, slab.state_bufs },
        .{ C.TF_DS_CARD_SLAB_BYTES, slab.bytes },
    };
    inline for (same, 0..) |p, i| t.expectEqual(@as(u64, p[0]), @as(u64, p[1])) catch |e| {
        std.debug.print("pair {d} of the list differs\n", .{i});
        return e;
    };
    // a new constant in the header must be added above (BY_, WHY_ and AT_ are compared below)
    comptime var n: usize = 0;
    @setEvalBranchQuota(2_000_000);
    inline for (comptime std.meta.declarations(C)) |d| {
        const ours = comptime std.mem.startsWith(u8, d, "TF_DS_CARD_");
        const skip = comptime (std.mem.startsWith(u8, d, "TF_DS_CARD_BY_") or std.mem.startsWith(u8, d, "TF_DS_CARD_WHY_") or
            std.mem.startsWith(u8, d, "TF_DS_CARD_AT_") or std.mem.eql(u8, d, "TF_DS_CARD_SLAB_H") or std.mem.eql(u8, d, "TF_DS_CARD_SLAB_FN"));
        if (ours and !skip) n += 1;
    }
    try t.expectEqual(same.len, n);
    inline for (.{ .{ slab.By, "BY_" }, .{ slab.Why, "WHY_" }, .{ slab.At, "AT_" } }) |k| inline for (comptime std.enums.values(k[0])) |v| {
        const name = comptime blk: {
            const tag = if (std.mem.eql(u8, @tagName(v), "pub_x")) "pub" else @tagName(v);
            var b: [16]u8 = undefined;
            const u = std.ascii.upperString(&b, tag);
            break :blk "TF_DS_CARD_" ++ k[1] ++ u[0..u.len].*;
        };
        try t.expectEqual(@as(u32, @field(C, name)), @as(u32, @backingInt(v)));
    };
}

test "the C structs and functions are slab.zig's" {
    try sameFields(slab.Head, C.tf_ds_card_slab_head);
    try sameFields(slab.FaultLine, C.tf_ds_card_slab_fault);
    try sameFields(slab.Desc, C.tf_ds_card_slab_desc);
    const f: slab.Fault = .{ .why = .timeout, .at = .r1, .group = 1, .step = 39 };
    try t.expectEqual(C.tf_ds_card_fault(1, 3, 1, 39), @as(u32, @bitCast(f)));
    for ([_][2]u32{ .{ 0, 1 }, .{ 1, 1 }, .{ 0xffffffff, 0 }, .{ 0, 0xffffffff }, .{ 5, 0x80000005 }, .{ 0x7fffffff, 0x80000000 } }) |p|
        try t.expectEqual(C.tf_ds_card_reached(p[0], p[1]) != 0, slab.reached(p[0], p[1]));
    try t.expectEqual(C.tf_ds_card_flag_at(C.TF_DS_CARD_RET_OFF, 1, 39), slab.flagAt(.ret, 1, 39));
}

test "no two regions overlap, all lie in the slab, every row is aligned for the kernels" {
    const R = struct { off: usize, len: usize, al: usize };
    var r: [64]R = undefined;
    var n: usize = 0;
    const add = struct {
        fn f(all: *[64]R, k: *usize, off: usize, len: usize, al: usize) void {
            all[k.*] = .{ .off = off, .len = len, .al = al };
            k.* += 1;
        }
    }.f;
    add(&r, &n, slab.head_off, @sizeOf(slab.Head), 4096);
    add(&r, &n, slab.fault_off, 4 * @sizeOf(slab.FaultLine), 4096);
    add(&r, &n, slab.desc_off, @sizeOf(slab.Desc), 4096);
    for (std.enums.values(slab.Flag)) |f| for (0..slab.max_groups) |g| add(&r, &n, slab.flagAt(f, g, 0), f.count() * slab.flag_step, 4096);
    for (0..slab.max_groups) |g| {
        add(&r, &n, slab.x_off + g * slab.x_step, 8 * slab.x_row, 4096);
        add(&r, &n, slab.pick_off + g * slab.x_step, 8 * slab.pick_row, 16);
        add(&r, &n, slab.wts_off + g * slab.x_step, 8 * slab.pick_row, 16);
        for ([_]usize{ slab.part0_off, slab.part1_off, slab.sum_off }) |o| add(&r, &n, o + g * slab.part_step, 8 * slab.part_row, 4096);
    }
    add(&r, &n, slab.emb_off, 16 * slab.x_row, 4096);
    for (0..2) |j| add(&r, &n, slab.engram_off + j * slab.engram_step, 16 * slab.engram_row, 4096);
    add(&r, &n, slab.taps_off, 16 * slab.taps_row, 4096);
    add(&r, &n, slab.tok_off, 16 * 4, 4096);
    add(&r, &n, slab.cand_off, 16 * slab.cand_stride, 4096);
    add(&r, &n, slab.logits_off, 16 * slab.logits_row, 4096);
    for (0..slab.state_bufs) |b| add(&r, &n, slab.state_off + b * slab.state_step, slab.state_step, 4096);
    for (r[0..n], 0..) |a, i| {
        try t.expect(a.off % a.al == 0 and a.off + a.len <= slab.bytes);
        for (r[i + 1 .. n]) |b| try t.expect(a.off + a.len <= b.off or b.off + b.len <= a.off);
    }
    for ([_]usize{ slab.x_row, slab.part_row, slab.taps_row, slab.engram_row, slab.logits_row, slab.cand_stride }) |b| try t.expect(b % 16 == 0);
    try t.expect(slab.pick_row % 8 == 0 and slab.bytes % 4096 == 0);
}

test "the epoch rule holds across the wrap" {
    try t.expect(!slab.reached(0, 1)); // zeroed memory: before round 1
    var e: u32 = 0xfffffffd;
    for (0..8) |_| {
        const next = e +% 1;
        try t.expect(slab.reached(e, e) and !slab.reached(e, next) and slab.reached(next, e));
        e = next;
    }
    try t.expectEqual(@as(u32, 5), e);
}

fn descOf(rows: usize, epoch: u32) slab.Desc {
    const s = slab.split(rows);
    return .{ .epoch = epoch, .rows = @intCast(rows), .groups = s.groups, .start = s.start, .count = s.count, .head = 1, .streams = 1, .bucket = 1024 };
}

test "rounds through the wrap: no flag of an old round passes for a new one's, also in an idle group" {
    var s = try slab.Slab.map();
    defer s.unmap();
    s.init(0, 1000);
    const g1 = slab.flagAt(.pub_x, 1, 7);
    try t.expect(!s.isUp(g1, 1));
    // group 1 last raised long ago; publish() brings every flag along at each multiple of 2^30
    s.raise(g1, 5);
    var e: u32 = 0;
    for (0..5) |_| {
        e +%= 1 << 30;
        s.publish(descOf(1, e));
        try t.expect(!s.isUp(g1, e) and s.isUp(g1, e -% 1) and s.isUp(slab.desc_off, e));
    }
    s.setFlags(0xfffffffe);
    for ([_]u32{ 0xffffffff, 0, 1 }) |x| {
        s.publish(descOf(2, x));
        try t.expect(!s.isUp(g1, x));
        s.raise(g1, x);
        try t.expect(s.isUp(g1, x) and !s.isUp(g1, x +% 1));
    }
}

test "the split: A the first ceil(R / 2) rows, B the rest, one group at R = 1" {
    for (1..slab.max_rows + 1) |r| {
        const s = slab.split(r);
        try t.expectEqual(@as(u32, if (r == 1) 1 else 2), s.groups);
        try t.expectEqual(std.math.divCeil(usize, r, 2) catch unreachable, s.count[0]);
        try t.expectEqual(r, s.count[0] + s.count[1]);
        try t.expect(s.start[0] == 0 and s.start[1] == s.count[0]);
        try t.expect(s.count[0] <= slab.max_group_rows and (r == 1) == (s.count[1] == 0));
    }
}

test "the link's messages: their order, their flags, a round's bytes" {
    for (1..slab.max_rows + 1) |r| {
        const d = descOf(r, 1);
        var out: usize = 0;
        var i: usize = 0;
        while (slab.toRank1(&d, i)) |m| : (i += 1) {
            out += m.len();
            if (i >= 40 * d.groups) try t.expectEqual(slab.Kind.taps, m.site.kind) else {
                try t.expect(m.site.step == i / d.groups and m.site.group == i % d.groups);
                try t.expectEqual(slab.flagAt(.pub_x, m.site.group, m.site.step), m.flag);
            }
        }
        try t.expectEqual(41 * d.groups, i);
        try t.expectEqual(r * (40 * 10_288 + 30_720), out);
        var back: usize = 0;
        i = 0;
        var parts: usize = 0;
        while (slab.toRank0(&d, i)) |m| : (i += 1) {
            back += m.len();
            if (m.site.kind == .engram) {
                const j: usize = if (i == 0) 0 else 1;
                try t.expect(m.site.step == slab.engram_at[j] and m.flag == slab.flagAt(.engram, 0, j) and m.parts[0].off == slab.engram_off + j * slab.engram_step);
                try t.expectEqual(if (j == 0) 0 else 13 * d.groups, parts); // (before layer 13's first partial)
                continue;
            }
            try t.expect(m.site.step == parts / d.groups and m.site.group == parts % d.groups);
            try t.expectEqual(slab.flagAt(.r1, m.site.group, m.site.step), m.flag);
            parts += 1;
        }
        try t.expectEqual(40 * d.groups, parts);
        try t.expectEqual(parts + 2, i);
        try t.expectEqual(r * (40 * 20_480 + 2 * slab.engram_row), back);
    }
    const d = descOf(5, 1);
    const m = slab.toRank1(&d, 81).?; // the taps of B: rows 3 and 4 of the round
    try t.expectEqual(slab.taps_off + 3 * slab.taps_row, m.parts[0].off);
    try t.expectEqual(@as(usize, 2 * slab.taps_row), m.parts[0].len);
}

test "faults: a line a writer, the first of a writer stays" {
    var s = try slab.Slab.map();
    defer s.unmap();
    s.init(0, 1000);
    try t.expect(!s.failed() and s.fault(.link) == null);
    const f: slab.Fault = .{ .why = .peer, .at = .r1, .group = 1, .step = 12 };
    s.fail(.link, f);
    s.fail(.link, .{ .why = .closed });
    s.fail(.host, .{ .why = .driver });
    try t.expect(s.failed() and s.fault(.card) == null);
    try t.expectEqual(f, s.fault(.link).?);
    try t.expectEqual(slab.Why.driver, s.fault(.host).?.why);
    s.init(0, 1000);
    try t.expect(!s.failed());
}

test "the state's bytes: a slot image and a piece of pool rows fit a staging buffer" {
    try t.expectEqual(@as(usize, 6_684_672), slab.image_bytes);
    try t.expectEqual(@as(usize, 8_454_144), slab.image_bytes_pass);
    try t.expectEqual(@as(usize, 6_684_672), slab.imageBytes(0));
    try t.expectEqual(@as(usize, 8_454_144), slab.imageBytes(slab.pass_layers));
    try t.expect(slab.image_bytes <= slab.state_step);
    try t.expect(slab.image_bytes_pass <= slab.state_step);
    var sp: [slab.pool_spans]slab.PoolSpan = undefined;
    const n = try slab.poolSpans(2048, 0, slab.piece_positions, &sp);
    try t.expectEqual(@as(usize, 890 * slab.piece_positions), n);
    try t.expect(n <= slab.state_step);
    // to = 7: ratio 2 has three whole pairs, ratio 1 seven rows; the open pair is the raw stores'
    _ = try slab.poolSpans(4096, 2, 7, &sp);
    try t.expectEqual(slab.PoolSpan{ .pool = 0, .plane = 0, .first = 2049, .n = 2, .off = 0, .len = 512 }, sp[0]);
    try t.expectEqual(@as(usize, 4098), sp[12].first);
    try t.expectEqual(@as(usize, 5), sp[12].n);
    // pieces one after the other are the whole, also when a later one starts at the pair left open
    _ = try slab.poolSpans(4096, 6, 8, &sp);
    try t.expect(sp[0].first == 2051 and sp[0].n == 1);
    try t.expectError(error.BadPiece, slab.poolSpans(0, 1, 4, &sp));
    try t.expectError(error.BadPiece, slab.poolSpans(0, 0, slab.piece_positions + 1, &sp));
}
