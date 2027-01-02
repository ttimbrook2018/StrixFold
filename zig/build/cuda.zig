//! The CUDA half of the root build: kernel fatbins with each Python extension's nvcc flags, the runtime, Nemotron, the CLI.

const std = @import("std");
const hip_dsv41_build = @import("hip_dsv41.zig");

/// Each .cu in zig/kernels/cuda (`src`, else `name`) with the flags its Python extension passes in `extra_cuda_cflags`.
const Kernel = struct { name: []const u8, flags: []const []const u8, src: ?[]const u8 = null, arch_specific: bool = false };

/// The torch-op replacements' qualification flags (runs/006): no contraction, no flush to zero.
const torch_ops = &[_][]const u8{ "-O3", "--fmad=false", "--ftz=false" };

const kernels = [_]Kernel{
    .{ .name = "gdn", .flags = &.{ "-O3", "--fmad=false" } }, // cuda/kernels/gdn.py, tensorfold_gdn_v2
    .{ .name = "probe", .flags = &.{"-O3"} },
    .{ .name = "qmm_group", .flags = &.{"-O3"} }, // cuda/kernels/qmm.py, tensorfold_qmm_v5
    .{ .name = "qmm_prefill", .flags = &.{"-O3"} },
    .{ .name = "experts", .flags = &.{"-O3"} }, // cuda/experts.py, tensorfold_experts_v7
    .{ .name = "experts_prefill", .flags = &.{"-O3"} },
    .{ .name = "experts_pack", .flags = &.{"-O3"} },
    .{ .name = "prefill_attention", .flags = &.{ "-O3", "--fmad=false" } }, // tensorfold_prefill_attention_v1
    .{ .name = "scan_rows", .flags = &.{ "-O3", "--fmad=false" } }, // nemotron_h/cuda/mamba.py
    .{ .name = "nemotron_ops", .flags = &.{"-O3"} }, // ours: Nemotron's layouts and the serial feed
    .{ .name = "lane_gemv", .flags = &.{"-O3"} }, // ours: qmm_group's arithmetic, a column tile's K slices in one CTA
    .{ .name = "sample", .flags = &.{ "-O3", "--fmad=false", "--ftz=false" } }, // ours: the Metal engine's keyed draws
    .{ .name = "torch_argmax", .src = "torch_ops/argmax", .flags = torch_ops },
    .{ .name = "torch_topk", .src = "torch_ops/topk", .flags = torch_ops },
    .{ .name = "torch_pointwise", .src = "torch_ops/pointwise", .flags = torch_ops },
    .{ .name = "torch_indexing", .src = "torch_ops/indexing", .flags = torch_ops },
    .{ .name = "torch_movement", .src = "torch_ops/movement", .flags = torch_ops },
    .{ .name = "torch_nemotron_constants", .src = "torch_ops/nemotron_constants", .flags = torch_ops },
    .{ .name = "dsv41_ops", .flags = torch_ops }, // ours: the DeepSeek-V4.1 casts torch_ops/ lacks
    .{ .name = "dsv41_torch", .flags = torch_ops }, // ours: DeepSeek-V4.1 torch arithmetic at torch's rounding points
    .{ .name = "dsv41_rdma", .src = "dsv41/rdma_gather", .flags = &.{"-O3"} }, // ours: the decode gathers' RDMA kernel pair
};

/// The DeepSeek-V4.1 card's kernels (zig/kernels/cuda/dsv41_card) and their flags: none of torch's defines.
const card_kernels = [_][]const u8{ "dense", "mix", "attn", "index", "route", "link", "fill_mix", "fill_gemm", "fill_attn", "fill_link", "loop" };
const card_flags = [_][]const u8{ "-O3", "--fmad=false", "--ftz=false", "-std=c++20" };

/// torch.utils.cpp_extension's own nvcc flags (torch 2.13): C++20 and which half/bf16 operators the headers define.
const torch_flags = [_][]const u8{
    "-D__CUDA_NO_HALF_OPERATORS__",
    "-D__CUDA_NO_HALF_CONVERSIONS__",
    "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-D__CUDA_NO_HALF2_OPERATORS__",
    "--expt-relaxed-constexpr",
    "-std=c++20",
};

fn nvccVersion(b: *std.Build, nvcc: []const u8) std.Build.LazyPath {
    const run = b.addSystemCommand(&.{ nvcc, "--version" });
    run.has_side_effects = true;
    return run.captureStdOut(.{});
}

/// The oldest nvcc release that takes -std=c++20.
const card_nvcc_least = 12;

/// Why this nvcc cannot build the card's kernels, or null.
fn cardNvccWrong(b: *std.Build, nvcc: []const u8) ?[]const u8 {
    var code: u8 = 0;
    const text = b.runAllowFail(&.{ nvcc, "--version" }, &code, .ignore) catch |err| return b.fmt("-Dcard-nvcc={s} does not run ({t})", .{ nvcc, err });
    const key = "release ";
    const at = (std.mem.indexOf(u8, text, key) orelse return b.fmt("-Dcard-nvcc={s}: its --version names no release, so it is no nvcc", .{nvcc})) + key.len;
    const release = text[at..std.mem.indexOfAnyPos(u8, text, at, ", \n") orelse text.len];
    const major = std.fmt.parseInt(u32, release[0 .. std.mem.indexOfScalar(u8, release, '.') orelse release.len], 10) catch 0;
    if (major >= card_nvcc_least) return null;
    return b.fmt("-Dcard-nvcc={s} is release {s}: the card's kernels need nvcc {d}.0 or later (-std=c++20)", .{ nvcc, release, card_nvcc_least });
}

/// What card/card.zig imports: the CUDA runtime without its kernels (libcuda is a dlopen), and the card's fatbins.
pub const Card = struct {
    cuda: *std.Build.Module,
    kernels: *std.Build.Module,

    pub fn addTo(c: Card, m: *std.Build.Module) void {
        m.addImport("cuda", c.cuda);
        m.addImport("card_kernels", c.kernels);
    }
};

/// The card's half of a build, from its own options (the other CUDA kernels are not built with it); null with neither.
pub fn cardOf(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) ?Card {
    const nvcc = b.option([]const u8, "card-nvcc", "nvcc for the DeepSeek-V4.1 card's kernels: the HIP server is then built with the card's half");
    const prebuilt = b.option([]const u8, "card-fatbins", "instead of -Dcard-nvcc: absolute directory of the card's prebuilt <name>.fatbin files");
    const sms = b.option([]const u8, "card-sm", "SASS targets of the card's kernels, comma separated (default 86,89: RTX 3080, RTX 4090)") orelse "86,89";
    const step = b.step("dsv41-card-fatbins", "The card's fatbins alone into zig-out/card-fatbins (-Dcard-fatbins takes that directory)");
    if (nvcc == null and prebuilt == null) {
        step.dependOn(&b.addFail("dsv41-card-fatbins needs a CUDA compiler: -Dcard-nvcc=/path/to/nvcc").step);
        return null;
    }
    if (nvcc != null and prebuilt != null) @panic("-Dcard-nvcc and -Dcard-fatbins: one of them");
    const files = b.addWriteFiles();
    if (nvcc) |tool| if (cardNvccWrong(b, tool)) |why| files.step.dependOn(&b.addFail(why).step); // ends whatever takes the kernels
    const version = if (nvcc) |tool| nvccVersion(b, tool) else null;
    var root: []const u8 = "";
    for (card_kernels) |name| {
        const file = b.fmt("{s}.fatbin", .{name});
        const image = if (nvcc) |tool|
            fatbinWith(b, tool, version.?, &card_flags, .{ .name = name, .src = b.fmt("dsv41_card/{s}", .{name}), .flags = &.{} }, sms)
        else
            b.graph.cwdRelativePath(b.pathJoin(&.{ prebuilt.?, file }));
        _ = files.addCopyFile(image, file);
        root = b.fmt("{s}pub const {s} align(16) = @embedFile(\"{s}\").*;\n", .{ root, name, file });
        step.dependOn(&b.addInstallFile(image, b.fmt("card-fatbins/{s}", .{file})).step);
    }
    return .{ .cuda = runtime(b, target, optimize, &.{}), .kernels = b.createModule(.{ .root_source_file = files.add("card_kernels.zig", root) }) };
}

/// The CUDA family's module with card/card.zig, for the card's tests. Its kernels are empty: a program reads fatbins.
fn withCard(b: *std.Build, dsv41: *std.Build.Module) *std.Build.Module {
    var root: []const u8 = "";
    for (card_kernels) |name| root = b.fmt("{s}pub const {s} align(16) = [0]u8{{}};\n", .{ root, name });
    dsv41.addImport("card_build", cardBuild(b, true));
    dsv41.addImport("card_kernels", b.createModule(.{ .root_source_file = b.addWriteFiles().add("card_kernels.zig", root) }));
    return dsv41;
}

/// `card_build` of a dsv41 module: whether it has `cuda` and `card_kernels` for card/card.zig.
pub fn cardBuild(b: *std.Build, on: bool) *std.Build.Module {
    const o = b.addOptions();
    o.addOption(bool, "on", on);
    return o.createModule();
}

/// core/stagger.zig, the segment schedule the Metal and CUDA runners share, as its own module (no imports).
fn stagger(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/core/stagger.zig"), .target = target, .optimize = optimize });
}

/// server/log_time.zig, the rank logs' line stamps, for tf-dsv41-lanes (the server imports the file itself).
fn logTime(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/server/log_time.zig"), .target = target, .optimize = optimize, .link_libc = true });
}

/// The runtime module for `target`; `with_kernels` false builds it host-only (empty images).
fn runtime(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, images: []const ?std.Build.LazyPath) *std.Build.Module {
    const options = b.addOptions();
    var with = images.len > 0;
    for (images) |i| with = with and i != null;
    options.addOption(bool, "with_kernels", with);
    const cuda = b.createModule(.{ .root_source_file = b.path("zig/src/cuda/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    cuda.addOptions("kernel_options", options);
    cuda.addImport("stagger", stagger(b, target, optimize));
    if (with) for (kernels, images) |k, image| cuda.addAnonymousImport(b.fmt("fatbin_{s}", .{k.name}), .{ .root_source_file = image.? });
    return cuda;
}

fn family(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, draft_ids: *std.Build.Module) struct { core: *std.Build.Module, lanes: *std.Build.Module, nemotron: *std.Build.Module, tokenizer: *std.Build.Module } {
    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    core.addImport("tokenizer", tokenizer);
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const nemotron = b.createModule(.{ .root_source_file = b.path("zig/src/families/nemotron/cuda.zig"), .target = target, .optimize = optimize, .link_libc = true });
    nemotron.addImport("cuda", cuda);
    nemotron.addImport("core", core);
    nemotron.addImport("lanes", lanes);
    nemotron.addImport("nemotron_draft_ids", draft_ids);
    return .{ .core = core, .lanes = lanes, .nemotron = nemotron, .tokenizer = tokenizer };
}

/// Linux targets: fatbins (-Dnvcc builds them, -Dfatbins embeds prebuilt ones), `tensorfold` and `tf-cuda-test`.
pub fn targets(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, draft_ids: *std.Build.Module, build_options: *std.Build.Step.Options) void {
    const nvcc = b.option([]const u8, "nvcc", "nvcc (or a wrapper) that builds the CUDA kernel fatbins");
    const prebuilt = b.option([]const u8, "fatbins", "absolute directory of prebuilt <name>.fatbin files to embed");
    const sms = b.option([]const u8, "sm", "SASS targets, comma separated (121; later 120,89)") orelse "121";
    // the compiler's version text is an input of every fatbin, so a new nvcc rebuilds them all
    const version: ?std.Build.LazyPath = if (prebuilt == null and nvcc != null) nvccVersion(b, nvcc.?) else null;
    var images: [kernels.len]?std.Build.LazyPath = @splat(null);
    const fatbin_step = b.step("fatbins", "Build and install the CUDA kernel fatbins alone");
    for (kernels, &images) |k, *image| {
        if (prebuilt) |dir| {
            image.* = b.graph.cwdRelativePath(b.pathJoin(&.{ dir, b.fmt("{s}.fatbin", .{k.name}) }));
        } else if (nvcc) |tool| {
            image.* = fatbin(b, tool, version.?, k, sms);
        }
        if (image.*) |file| fatbin_step.dependOn(&b.addInstallFile(file, b.fmt("fatbin/{s}.fatbin", .{k.name})).step);
    }
    const cuda = runtime(b, target, optimize, if (nvcc != null or prebuilt != null) &images else &.{});
    const mods = family(b, target, optimize, cuda, draft_ids);
    const cli = b.createModule(.{ .root_source_file = b.path("zig/src/cli/cuda_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    cli.addImport("cuda", cuda);
    cli.addImport("core", mods.core);
    cli.addImport("lanes", mods.lanes);
    cli.addImport("nemotron", mods.nemotron);
    b.installArtifact(b.addExecutable(.{ .name = "tensorfold", .root_module = cli }));
    const runner = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    runner.addImport("cuda", cuda);
    runner.addImport("lanes", mods.lanes);
    b.installArtifact(b.addExecutable(.{ .name = "tf-cuda-test", .root_module = runner }));
    // DeepSeek-V4.1 (our port): the TP split plan against the lane's rank cache index, no GPU
    const ds_check = b.createModule(.{ .root_source_file = b.path("zig/src/families/dsv41/check_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    ds_check.addImport("dsv41", engines(b, target, optimize, cuda, mods.lanes, mods.nemotron, mods.core).dsv41);
    b.installArtifact(b.addExecutable(.{ .name = "tf-dsv41-check", .root_module = ds_check }));
    // each rank's weight file (the lane's rank cache) from the checkpoint alone, no GPU and no Python
    const ds_rank_cache = b.createModule(.{ .root_source_file = b.path("zig/src/families/dsv41/rank_cache_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    ds_rank_cache.addImport("dsv41", ds_check.import_table.get("dsv41").?);
    b.installArtifact(b.addExecutable(.{ .name = "tf-dsv41-rank-cache", .root_module = ds_rank_cache }));
    const ds_load = b.createModule(.{ .root_source_file = b.path("zig/src/families/dsv41/load_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    ds_load.addImport("dsv41", ds_check.import_table.get("dsv41").?);
    ds_load.addImport("cuda", cuda);
    b.installArtifact(b.addExecutable(.{ .name = "tf-dsv41-load", .root_module = ds_load }));
    const ds_comm = b.createModule(.{ .root_source_file = b.path("zig/src/families/dsv41/comm_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    ds_comm.addImport("dsv41", ds_check.import_table.get("dsv41").?);
    ds_comm.addImport("cuda", cuda);
    b.installArtifact(b.addExecutable(.{ .name = "tf-dsv41-comm", .root_module = ds_comm }));
    const ds_layer = b.createModule(.{ .root_source_file = b.path("zig/src/families/dsv41/layer_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    ds_layer.addImport("dsv41", ds_check.import_table.get("dsv41").?);
    ds_layer.addImport("cuda", cuda);
    ds_layer.addImport("gpu", ds_check.import_table.get("dsv41").?.import_table.get("gpu").?);
    b.installArtifact(b.addExecutable(.{ .name = "tf-dsv41-layer", .root_module = ds_layer }));
    // the RDMA ring across real nodes (rdma.zig): rendezvous, gathers at each row count, every float checked
    const ds_rdma = b.createModule(.{ .root_source_file = b.path("zig/src/families/dsv41/rdma_bench_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    ds_rdma.addImport("dsv41", ds_check.import_table.get("dsv41").?);
    ds_rdma.addImport("cuda", cuda);
    b.installArtifact(b.addExecutable(.{ .name = "tf-dsv41-rdma-bench", .root_module = ds_rdma }));
    // the Engram reader's buffered, O_DIRECT and AIO paths on the real tables, every byte compared
    const ds_engram = b.createModule(.{ .root_source_file = b.path("zig/src/families/dsv41/engram_check_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    ds_engram.addImport("dsv41", ds_check.import_table.get("dsv41").?);
    b.installArtifact(b.addExecutable(.{ .name = "tf-dsv41-engram-check", .root_module = ds_engram }));
    // the vision tower's input of each image as the served lane makes it (picture.zig), by sha256 against the fixtures
    const ds_picture = b.createModule(.{ .root_source_file = b.path("zig/src/families/dsv41/picture_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    ds_picture.addImport("dsv41", ds_check.import_table.get("dsv41").?);
    b.installArtifact(b.addExecutable(.{ .name = "tf-dsv41-picture", .root_module = ds_picture }));
    // the vision tower on recorded patches, each step's bytes against the served lane's (vit.zig)
    const ds_vit = b.createModule(.{ .root_source_file = b.path("zig/src/families/dsv41/vit_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    ds_vit.addImport("dsv41", ds_check.import_table.get("dsv41").?);
    ds_vit.addImport("cuda", cuda);
    b.installArtifact(b.addExecutable(.{ .name = "tf-dsv41-vit", .root_module = ds_vit }));
    // the 2D split's decode-size exchanges over the RDMA rings on four nodes, word for word against Comm2D's layout
    const ds_ring2d = b.createModule(.{ .root_source_file = b.path("zig/src/families/dsv41/ring2d_check_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    ds_ring2d.addImport("dsv41", ds_check.import_table.get("dsv41").?);
    ds_ring2d.addImport("cuda", cuda);
    b.installArtifact(b.addExecutable(.{ .name = "tf-dsv41-ring2d-check", .root_module = ds_ring2d }));
    // the lane gate: TensorFold 1.0s round loop serving recorded requests through the ports Backend on both ranks
    const ds_lanes = b.createModule(.{ .root_source_file = b.path("zig/src/families/dsv41/lanes_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    ds_lanes.addImport("dsv41", ds_check.import_table.get("dsv41").?);
    ds_lanes.addImport("cuda", cuda);
    ds_lanes.addImport("gpu", ds_check.import_table.get("dsv41").?.import_table.get("gpu").?);
    ds_lanes.addImport("lanes", mods.lanes);
    ds_lanes.addImport("log_time", logTime(b, target, optimize));
    b.installArtifact(b.addExecutable(.{ .name = "tf-dsv41-lanes", .root_module = ds_lanes }));
    // the NVIDIA card of a decode round (card/card.zig) with a host thread in the iGPU's place
    const ds_card = b.createModule(.{ .root_source_file = b.path("zig/src/families/dsv41/card/round_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    ds_card.addImport("dsv41", withCard(b, engines(b, target, optimize, cuda, mods.lanes, mods.nemotron, mods.core).dsv41));
    ds_card.addImport("cuda", cuda);
    b.step("tf-dsv41-card-round", "Whole rounds through the card's scheduler, on made-up inputs: agreement, faults, memory, weights").dependOn(&b.addInstallArtifact(b.addExecutable(.{ .name = "tf-dsv41-card-round", .root_module = ds_card }), .{}).step);
    // the same for a prompt chunk (card/fill_card.zig)
    const ds_fill = b.createModule(.{ .root_source_file = b.path("zig/src/families/dsv41/card/fill_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    ds_fill.addImport("dsv41", ds_card.import_table.get("dsv41").?);
    ds_fill.addImport("cuda", cuda);
    b.step("tf-dsv41-card-fill", "Whole prompt chunks through the card's scheduler: cuts, faults, times").dependOn(&b.addInstallArtifact(b.addExecutable(.{ .name = "tf-dsv41-card-fill", .root_module = ds_fill }), .{}).step);
    _ = nativeServer(b, target, optimize, cuda, mods.lanes, mods.nemotron, mods.core, mods.tokenizer, build_options, true);
}

/// The CUDA engines a native server opens (native/cuda.zig), over the given runtime and families.
fn engines(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, lanes: *std.Build.Module, nemotron: *std.Build.Module, core: *std.Build.Module) struct { api: *std.Build.Module, engines: *std.Build.Module, dsv41: *std.Build.Module } {
    // DeepSeek-V4.1-Flash (our port): its module reads the runtime and the lane core, as Nemotron's does
    const dsv41 = b.createModule(.{ .root_source_file = b.path("zig/src/families/dsv41/dsv41.zig"), .target = target, .optimize = optimize, .link_libc = true });
    dsv41.addImport("cuda", cuda);
    dsv41.addImport("card_build", cardBuild(b, false));
    // the family's backend-neutral GPU module over this runtime (zig/src/gpu/cuda_facade.zig, tools/dsv41-hip/ADAPTER.md D1)
    const gpu = b.createModule(.{ .root_source_file = b.path("zig/src/gpu/cuda_facade.zig"), .target = target, .optimize = optimize, .link_libc = true });
    gpu.addImport("cuda", cuda);
    dsv41.addImport("gpu", gpu);
    dsv41.addImport("lanes", lanes);
    dsv41.addImport("core", core);
    // the RDMA ring's verbs (rdma.zig); `verbs` for rdma_proxy.zig re-exports fabric.verbs: fabric owns verbs.zig
    const fabric = b.createModule(.{ .root_source_file = b.path("zig/src/fabric/fabric.zig"), .target = target, .optimize = optimize, .link_libc = true });
    dsv41.addImport("fabric", fabric);
    const verbs_shim = b.addWriteFiles().add("verbs_shim.zig",
        \\/// Re-export of fabric.verbs for rdma_proxy.zig: one module owns verbs.zig, and that is fabric.
        \\const verbs = @import("fabric").verbs;
        \\pub const abi = verbs.abi;
        \\pub const Error = verbs.Error;
        \\pub const max_links = verbs.max_links;
        \\pub const deviceParts = verbs.deviceParts;
        \\pub const default_path = verbs.default_path;
        \\pub const Api = verbs.Api;
        \\pub const Verbs = verbs.Verbs;
        \\
    );
    dsv41.addImport("verbs", b.createModule(.{
        .root_source_file = verbs_shim,
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "fabric", .module = fabric }},
    }));
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/native/cuda.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "engine_api", .module = api }, .{ .name = "lanes", .module = lanes }, .{ .name = "nemotron", .module = nemotron }, .{ .name = "dsv41", .module = dsv41 } },
    });
    return .{ .api = api, .engines = mod, .dsv41 = dsv41 };
}

/// `zig build native`: tensorfold-native with the CUDA engines into zig-out/native/bin, as the Metal build makes it.
fn nativeServer(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, lanes: *std.Build.Module, nemotron: *std.Build.Module, core: *std.Build.Module, tokenizer: *std.Build.Module, build_options: *std.Build.Step.Options, install_native: bool) *std.Build.Step.Compile {
    const m = engines(b, target, optimize, cuda, lanes, nemotron, core);
    // the HTTP side keeps its safety checks; the engine below it runs at `optimize` (the tokenizer is the family's)
    const template = b.createModule(.{ .root_source_file = b.path("zig/src/core/template/template.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    const exe = b.addExecutable(.{ .name = "tensorfold-native", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/server/main.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "engine_api", .module = m.api }, .{ .name = "tokenizer", .module = tokenizer }, .{ .name = "template", .module = template }, .{ .name = "native_engines", .module = m.engines }, .{ .name = "checkpoint_cli", .module = b.createModule(.{ .root_source_file = b.path("zig/src/cli/cli.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{.{ .name = "native_engines", .module = m.engines }} }) } },
    }) });
    exe.root_module.addOptions("build_options", build_options);
    if (!install_native) {
        exe.root_module.strip = true;
        return exe;
    }
    const install = b.addInstallArtifact(exe, .{ .dest_dir = .{ .override = .{ .custom = "native/bin" } } });
    b.step("native", "tensorfold-native with the CUDA engines into zig-out/native/bin").dependOn(&install.step);
    return exe;
}

/// Host unit tests of the CUDA runtime, the backend-neutral core, the lane core, the engine API with its lane host and the
/// CUDA family (no GPU), on any host.
pub fn hostTests(b: *std.Build, draft_ids: *std.Build.Module, step: *std.Build.Step) void {
    const host = b.graph.host;
    const cuda = runtime(b, host, .debug, &.{});
    const mods = family(b, host, .debug, cuda, draft_ids);
    const eng = engines(b, host, .debug, cuda, mods.lanes, mods.nemotron, mods.core);
    for ([_]*std.Build.Module{ cuda, mods.core, mods.lanes, mods.nemotron, eng.api, eng.engines, eng.dsv41, stagger(b, host, .debug), logTime(b, host, .debug) }) |m| step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    // every dsv41 tool compiled (not run) against the kernel-less runtime, so a family change that breaks a CUDA-only
    // tool fails here too (the AMD hosts have no nvcc to build them for real)
    for ([_][]const u8{ "check_main", "rank_cache_main", "load_main", "comm_main", "layer_main", "rdma_bench_main", "engram_check_main", "picture_main", "vit_main", "ring2d_check_main", "lanes_main" }) |name| {
        const m = b.createModule(.{ .root_source_file = b.path(b.fmt("zig/src/families/dsv41/{s}.zig", .{name})), .target = host, .optimize = .debug, .link_libc = true });
        m.addImport("dsv41", eng.dsv41);
        m.addImport("cuda", cuda);
        m.addImport("lanes", mods.lanes);
        m.addImport("gpu", eng.dsv41.import_table.get("gpu").?);
        m.addImport("log_time", logTime(b, host, .debug));
        step.dependOn(&b.addExecutable(.{ .name = name, .root_module = m }).step);
    }
    // the card rounds' shared memory: slab.zig against the header the CUDA and HIP kernels include
    const slab = b.createModule(.{ .root_source_file = b.path("zig/src/families/dsv41/card/slab_test.zig"), .target = host, .optimize = .debug, .link_libc = true });
    slab.addImport("card_slab_h", b.addTranslateC(.{ .root_source_file = b.path("zig/kernels/dsv41_card_slab.h"), .target = host, .optimize = .debug }).createModule());
    const slab_tests = b.addRunArtifact(b.addTest(.{ .root_module = slab }));
    const card_step = b.step("test-dsv41-card", "The card's shared memory, rounds and prompt chunks: layout, C header, epoch and split rules (no GPU work)");
    card_step.dependOn(&slab_tests.step);
    step.dependOn(&slab_tests.step);
    const fill = b.createModule(.{ .root_source_file = b.path("zig/src/families/dsv41/card/fill_slab_test.zig"), .target = host, .optimize = .debug, .link_libc = true });
    fill.addImport("card_fill_slab_h", b.addTranslateC(.{ .root_source_file = b.path("zig/kernels/dsv41_card_fill_slab.h"), .target = host, .optimize = .debug }).createModule());
    const fill_tests = b.addRunArtifact(b.addTest(.{ .root_module = fill }));
    card_step.dependOn(&fill_tests.step);
    step.dependOn(&fill_tests.step);
    // Linux only, as the card is: futexes, sendmsg, TCP options
    if (host.result.os.tag == .linux) {
        // the card scheduler's argument structs and limits against the kernels' C headers
        const glue = b.createModule(.{ .root_source_file = b.path("zig/src/families/dsv41/card/glue_test.zig"), .target = host, .optimize = .debug, .link_libc = true });
        glue.addImport("dsv41", withCard(b, engines(b, host, .debug, cuda, mods.lanes, mods.nemotron, mods.core).dsv41));
        glue.addImport("cuda", cuda);
        glue.addImport("glue_h", b.addTranslateC(.{ .root_source_file = b.path("zig/src/families/dsv41/card/glue_test.h"), .target = host, .optimize = .debug }).createModule());
        glue.addCSourceFile(.{ .file = b.path("zig/src/families/dsv41/card/glue_test.c"), .flags = &.{"-std=c11"} });
        const glue_tests = b.addRunArtifact(b.addTest(.{ .root_module = glue }));
        b.step("test-dsv41-card-glue", "The card scheduler's structs, limits and builders against the kernels' C headers (no GPU work)").dependOn(&glue_tests.step);
        step.dependOn(&glue_tests.step);
        // the ranks' second connection over loopback, and its benchmark for two nodes
        const link = b.createModule(.{ .root_source_file = b.path("zig/src/families/dsv41/card_link_main.zig"), .target = host, .optimize = .safe, .link_libc = true });
        const link_tests = b.addRunArtifact(b.addTest(.{ .root_module = link }));
        card_step.dependOn(&link_tests.step);
        step.dependOn(&link_tests.step);
        b.step("dsv41-card-link", "tf-dsv41-card-link into zig-out/bin: the card link's checks and times, loopback or two nodes (no GPU)").dependOn(&b.addInstallArtifact(b.addExecutable(.{ .name = "tf-dsv41-card-link", .root_module = link }), .{}).step);
    }
    const cli = b.createModule(.{ .root_source_file = b.path("zig/src/cli/cuda_main.zig"), .target = host, .optimize = .debug, .link_libc = true });
    cli.addImport("cuda", cuda);
    cli.addImport("core", mods.core);
    cli.addImport("lanes", mods.lanes);
    cli.addImport("nemotron", mods.nemotron);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cli })).step);
    // the server's own unit tests (zig/src/server/root.zig), which the Metal build's test step runs: on this host too
    const template = b.createModule(.{ .root_source_file = b.path("zig/src/core/template/template.zig"), .target = host, .optimize = .debug, .link_libc = true });
    const server = b.createModule(.{
        .root_source_file = b.path("zig/src/server/root.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "engine_api", .module = eng.api }, .{ .name = "tokenizer", .module = mods.tokenizer }, .{ .name = "template", .module = template }, .{ .name = "dsv41_assets", .module = hip_dsv41_build.assetsModule(b) } },
    });
    b.step("test-server", "The server's unit tests on this host").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server })).step);
    // the frozen server parity goldens, checked by Zig driving fake_serve
    const fake_serve = b.addExecutable(.{ .name = "fake_serve", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/server/fake_serve.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "server", .module = server }, .{ .name = "engine_api", .module = eng.api }, .{ .name = "tokenizer", .module = mods.tokenizer }, .{ .name = "template", .module = template } },
    }) });
    const golden_check = b.addExecutable(.{ .name = "golden_check", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/server/golden_check.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
    }) });
    const golden_run = b.addRunArtifact(golden_check);
    golden_run.addArtifactArg(fake_serve);
    golden_run.addFileArg(b.path("zig/tests/server/golden/cases.json"));
    golden_run.addDirectoryArg(b.path("zig/tests/server/golden"));
    golden_run.addDirectoryArg(b.path("zig/tests/server/fixtures"));
    golden_run.setCwd(b.path("."));
    b.step("test-golden", "The frozen server parity goldens checked by a Zig step driving fake_serve").dependOn(&golden_run.step);
}

/// nvcc -fatbin with torch's flags, the kernel's own and one -gencode per SASS target, as the Python build passes them.
fn fatbin(b: *std.Build, nvcc: []const u8, version: std.Build.LazyPath, k: Kernel, sms: []const u8) std.Build.LazyPath {
    return fatbinWith(b, nvcc, version, &torch_flags, k, sms);
}

fn fatbinWith(b: *std.Build, nvcc: []const u8, version: std.Build.LazyPath, base: []const []const u8, k: Kernel, sms: []const u8) std.Build.LazyPath {
    const run = b.addSystemCommand(&.{ nvcc, "-fatbin" });
    run.addFileInput(version);
    run.addArgs(base);
    run.addArgs(k.flags);
    const a = if (k.arch_specific) "a" else "";
    var it = std.mem.tokenizeScalar(u8, sms, ',');
    while (it.next()) |sm| run.addArg(b.fmt("-gencode=arch=compute_{s}{s},code=sm_{s}{s}", .{ sm, a, sm, a }));
    run.addArgs(&.{ "-MD", "-MF" });
    _ = run.addDepFileOutputArg2(b.fmt("{s}.d", .{k.name}), .{});
    run.addArg("-o");
    const out = run.addOutputFileArg(b.fmt("{s}.fatbin", .{k.name}));
    run.addFileArg(b.path(b.fmt("zig/kernels/cuda/{s}.cu", .{k.src orelse k.name})));
    return out;
}

/// Cross-build a release server, embedding the same fatbins on either host CPU.
pub fn distServer(b: *std.Build, target: std.Build.ResolvedTarget, draft_ids: *std.Build.Module, build_options: *std.Build.Step.Options, prebuilt: ?[]const u8) *std.Build.Step.Compile {
    var images: [kernels.len]?std.Build.LazyPath = @splat(null);
    if (prebuilt) |dir| for (kernels, &images) |k, *image| {
        image.* = b.graph.cwdRelativePath(b.pathJoin(&.{ dir, b.fmt("{s}.fatbin", .{k.name}) }));
    };
    const cuda = runtime(b, target, .fast, if (prebuilt != null) &images else &.{});
    const mods = family(b, target, .fast, cuda, draft_ids);
    return nativeServer(b, target, .fast, cuda, mods.lanes, mods.nemotron, mods.core, mods.tokenizer, build_options, false);
}

/// Validate the complete named input set, including images unused by today's server.
pub fn checkDistFatbins(b: *std.Build, dir: []const u8) *std.Build.Step {
    const check = b.addSystemCommand(&.{ "sh", "-c", "for file do [ -f \"$file\" ] && [ -s \"$file\" ] || { echo \"missing or empty CUDA fatbin: $file\" >&2; exit 1; }; done", "check-fatbins" });
    for (kernels) |k| check.addFileArg(b.graph.cwdRelativePath(b.pathJoin(&.{ dir, b.fmt("{s}.fatbin", .{k.name}) })));
    return &check.step;
}
