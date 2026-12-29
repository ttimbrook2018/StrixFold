//! tf-dsv41-hip-loop-test --kit DIR [--receipt PATH]: R5-A's six loop-adapter kernels on the GPU.

const std = @import("std");
const gpu = @import("gpu");
const dsv41 = @import("dsv41");
const hip_load = dsv41.hip_load;
const support = @import("loop_test_support.zig");
const fixture_checks = @import("loop_check_fixtures.zig");
const misc_checks = @import("loop_check_misc.zig");

const Receipt = support.Receipt;
const Env = support.Env;
const Case = support.Case;
const fixturesPresent = support.fixturesPresent;
const verifyManifest = support.verifyManifest;
const verifyLoopCdManifest = support.verifyLoopCdManifest;
const checkEntry = fixture_checks.checkEntry;
const checkEntryFast = fixture_checks.checkEntryFast;
const checkLoopCd = fixture_checks.checkLoopCd;
const checkLora = fixture_checks.checkLora;
const checkWoa = fixture_checks.checkWoa;
const checkRowLocal = fixture_checks.checkRowLocal;
const checkLoraF32 = misc_checks.checkLoraF32;
const checkPromptAdd = misc_checks.checkPromptAdd;
const checkResident = misc_checks.checkResident;

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(gpa);
    var kit_dir: ?[]const u8 = null;
    var receipt_path: ?[]const u8 = null;
    var i: usize = 1;
    while (i + 1 < args.len) : (i += 2) {
        if (std.mem.eql(u8, args[i], "--kit")) kit_dir = args[i + 1];
        if (std.mem.eql(u8, args[i], "--receipt")) receipt_path = args[i + 1];
    }
    if (kit_dir == null) {
        std.debug.print("usage: tf-dsv41-hip-loop-test --kit DIR [--receipt PATH]\n", .{});
        return 2;
    }
    var d = try gpu.Driver.open();
    defer d.close();
    var ctx = try gpu.Context.init(&d, 0);
    defer ctx.deinit();
    const caps = try ctx.caps();
    const kit = try gpu.Kit.open(gpa, io, &d, kit_dir.?, caps.archName(), .{ .profile = true, .drafts = true });
    defer kit.deinit();
    var s = try gpu.Stream.init(&d, true);
    defer s.deinit();
    const k = try hip_load.loop(kit);
    const xk = try hip_load.exl3Experts(kit);
    std.debug.print("kit {s}: {d} objects, {d} kernels, manifest sha256 {s}, strict {}; loop kernels bound\n", .{ kit_dir.?, kit.m.objects.len, kit.m.kernels.len, &kit.manifest_sha256, kit.strict });
    var e: Env = .{ .gpa = gpa, .io = io, .d = &d, .s = s, .k = k, .xk = xk };
    var r: Receipt = .{ .gpa = gpa };
    const fixtures = fixturesPresent(gpa, io);
    if (!fixtures) std.debug.print("loop fixtures absent: skipping fixture-backed cases; running synthetic lora_f32 and prompt_add only\n", .{});
    if (fixtures) {
        const manifest_case: Case = .{ .name = "pr3_cases", .rows = 0, .kind = .entry };
        try r.run("fixture_manifest", verifyManifest, .{ &e, manifest_case });
        const loopcd_manifest_case: Case = .{ .name = "pr7_cases", .rows = 0, .kind = .entry };
        try r.run("loopcd_fixture_manifest", verifyLoopCdManifest, .{ &e, loopcd_manifest_case });
    }
    const cases = [_]Case{
        .{ .name = "entry_t1", .rows = 1, .kind = .entry },
        .{ .name = "entry_prefill", .rows = 5, .kind = .entry },
        .{ .name = "entry_chunk", .rows = 2048, .kind = .entry },
        .{ .name = "entry_t1", .rows = 1, .kind = .entry_fast },
        .{ .name = "entry_prefill", .rows = 5, .kind = .entry_fast },
        .{ .name = "entry_chunk", .rows = 2048, .kind = .entry_fast },
        .{ .name = "rep_t1", .rows = 1, .kind = .lora },
        .{ .name = "rep_prefill", .rows = 5, .kind = .lora },
        .{ .name = "rep_chunk", .rows = 2048, .kind = .lora },
        .{ .name = "col_t1", .rows = 1, .kind = .lora },
        .{ .name = "col_prefill", .rows = 5, .kind = .lora },
        .{ .name = "col_chunk", .rows = 2048, .kind = .lora },
        .{ .name = "woa_t1", .rows = 1, .kind = .woa },
        .{ .name = "woa_prefill", .rows = 5, .kind = .woa },
        .{ .name = "woa_chunk", .rows = 2048, .kind = .woa },
        .{ .name = "wob_t1", .rows = 1, .kind = .row_local },
        .{ .name = "wob_prefill", .rows = 5, .kind = .row_local },
        .{ .name = "wob_chunk", .rows = 2048, .kind = .row_local },
        .{ .name = "w2_t1", .rows = 1, .kind = .row_local },
        .{ .name = "w2_prefill", .rows = 5, .kind = .row_local },
        .{ .name = "w2_chunk", .rows = 2048, .kind = .row_local },
    };
    if (fixtures) {
        for (cases) |c| {
            switch (c.kind) {
                .entry => try r.run(c.name, checkEntry, .{ &e, c }),
                .entry_fast => {
                    var nb: [32]u8 = undefined;
                    const label = try std.fmt.bufPrint(&nb, "entry_fast_{s}", .{c.name["entry_".len..]});
                    try r.run(label, checkEntryFast, .{ &e, c });
                },
                .lora => try r.run(c.name, checkLora, .{ &e, c }),
                .woa => try r.run(c.name, checkWoa, .{ &e, c }),
                .row_local => try r.run(c.name, checkRowLocal, .{ &e, c }),
            }
        }
        const cd_cases = [_]Case{
            .{ .name = "loopcd_t1", .rows = 1, .kind = .entry },
            .{ .name = "loopcd_prefill", .rows = 5, .kind = .entry },
            .{ .name = "loopcd_chunk", .rows = 2048, .kind = .entry },
        };
        for (cd_cases) |c| try r.run(c.name, checkLoopCd, .{ &e, c });
    }
    const synthetic_case: Case = .{ .name = "lora_f32", .rows = 7, .kind = .lora };
    try r.run("lora_f32", checkLoraF32, .{ &e, synthetic_case });
    const prompt_case: Case = .{ .name = "prompt_add", .rows = 64, .kind = .entry };
    try r.run("prompt_add", checkPromptAdd, .{ &e, prompt_case });
    if (std.c.getenv("TF_DS_LOOP_TEST_ADAPTER") != null) {
        for (0..2) |rank| {
            const resident_case: Case = .{ .name = "resident", .rows = rank, .kind = .entry };
            var name_buf: [32]u8 = undefined;
            const name = try std.fmt.bufPrint(&name_buf, "resident_r5a_rank{d}", .{rank});
            try r.run(name, checkResident, .{ &e, resident_case });
        }
    }
    var unlaunched: usize = 0;
    for (kit.entries, 0..) |entry, j| {
        if (kit.strict and std.mem.startsWith(u8, entry.k.id, "loop.") and kit.launches(@intCast(j)) == 0) {
            std.debug.print("never launched: {s}\n", .{entry.k.id});
            unlaunched += 1;
        }
    }
    std.debug.print("{d} passed, {d} failed; loop kernels never launched: {d}{s}\n", .{ r.passed, r.failed, unlaunched, if (fixtures) "" else " (fixtures skipped)" });
    if (receipt_path) |p| {
        const text = try std.fmt.allocPrint(gpa, "{{\n  \"receipt\": \"tf-dsv41-hip-loop-test\",\n  \"schema\": 1,\n  \"arch\": \"{s}\",\n  \"kit\": \"{s}\",\n  \"kit_manifest_sha256\": \"{s}\",\n  \"strict\": {},\n  \"fixtures\": {},\n  \"loop_never_launched\": {d},\n  \"passed\": {d},\n  \"failed\": {d},\n  \"checks\": [\n{s}\n  ]\n}}\n", .{ caps.archName(), kit_dir.?, &kit.manifest_sha256, kit.strict, fixtures, unlaunched, r.passed, r.failed, r.checks.items });
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p, .data = text });
    }
    return if (r.failed == 0 and (!fixtures or unlaunched == 0)) 0 else 1;
}
