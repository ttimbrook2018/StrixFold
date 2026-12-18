//! The resident LoRA view shared by prompt execution and loop_resident.zig (PR 5). The types live here so prompt.zig
//! never imports the resident allocator; loop_resident.zig re-exports them and fills them from the adapter.
const std = @import("std");
const loop_ops = @import("loop_ops.zig");
const weights = @import("weights.zig");

/// A device LoRA pair, this rank's slice: f32 A [k, 16], B [16, n].
pub const Pair = struct { a: u64, b: u64, k: u32, n: u32 };

/// The fused BF16 operands of one layer: transposed A^T [n_cols, k] (unscaled) and pre-scaled B^T [n, rank] bf16
/// (loop_lora.fusedFromEnv: hipBLAS GemmEx / GemmStridedBatchedEx).
pub const Fused = struct {
    in_a: u64 = 0,
    wq_a_b: u64 = 0,
    wkv_b: u64 = 0,
    wq_b: Pair = .{ .a = 0, .b = 0, .k = 0, .n = 0 },
    wo_a_a: u64 = 0,
    wo_a_b: u64 = 0,
    wo_b: Pair = .{ .a = 0, .b = 0, .k = 0, .n = 0 },
    sh_a: u64 = 0,
    w1_b: u64 = 0,
    w3_b: u64 = 0,
    w2: Pair = .{ .a = 0, .b = 0, .k = 0, .n = 0 },
};

/// Rows from which the fused BF16 GEMMs beat the fp32 loop kernels on gfx1151 (measured): decode windows (<= 16 rows)
/// run the fp32 kernels (6-8% faster there), prompt chunks (>= 64 rows) the hipBLAS GEMMs (+6% prefill).
pub const fused_min_rows: usize = 64;

/// One core/coda layer's resident adapter. wq_a and wkv share one packed lora_a; so do shared w1 and w3.
pub const Layer = struct {
    in_a: u64, // f32 [D, 32] = [wq_a.A | wkv.A] (zero when fused: unused)
    wq_a_b: u64,
    wkv_b: u64,
    wq_b: Pair, // A [q_rank, 16] whole, B [16, local heads * head_dim]; .a/.b zero when fused, .k/.n kept
    wo_a_a: u64, // [local groups][group_in, 16]
    wo_a_b: u64, // [local groups][16, o_rank]
    wo_b: Pair, // A [local groups * o_rank, 16], B [16, D]
    sh_a: u64, // f32 [D, 32] = [w1.A | w3.A]
    w1_b: u64,
    w3_b: u64,
    w2: Pair, // A [inter / world, 16], B [16, D]
    sh_gate: weights.Linear = undefined, // the base shared expert's views, in exl3_linear's strips layout
    sh_up: weights.Linear = undefined,
    sh_down: weights.Linear = undefined,
    /// the fused BF16 operands (uploaded when fusedFromEnv(); zero when LORA_FP32=1). They serve hipBLAS on prompt
    /// chunks and the loop kernels' bf16_t mode on decode windows, so the fp32 copies are not uploaded when fused.
    fused: Fused = .{},
};

/// The kernels and scratch a loop visit needs (loop_resident.Loop's fields, borrowed for one call).
pub const Ctx = struct {
    k: loop_ops.Kernels,
    scale: f32,
    t: u64,
    sh_g: u64,
    sh_u: u64,
    sh_hh: u64,
    sh_out: u64,
    e_mid: u64,
    e_stat: u64,
    // fp32 [rows, il] scratch for the shared expert's gate/up when the chunk's own fp32 buffers are absent (HIP: ch.pm/
    // ch.pa are 0 in_place); 0 when the chunk has them.
    sh_tmp_g: u64 = 0,
    sh_tmp_u: u64 = 0,
    // the shared expert's split-K counters (two grouped slots each: int32 [2 * 8 * N/128], zeroed at upload, left
    // zero by each launch); prompt.Chunk.init's table holds only the checkpoint's own linears.
    sh_cnt_g: u64 = 0,
    sh_cnt_u: u64 = 0,
    sh_cnt_d: u64 = 0,
    /// true: the fused BF16 path (pre-scaled bf16 A^T/B^T copies through hipBLAS GemmEx / GemmStridedBatchedEx on
    /// prompt chunks, the loop kernels' bf16_t mode on decode windows); false: fp32 operands and kernels (the
    /// reference arithmetic, TF_DS_LORA_FP32=1).
    fused: bool = false,
    /// true: decode windows read the bf16_t operands (TF_DS_LORA_DECODE_BF16=1); default false (fp32_t decode).
    decode_bf16: bool = false,
};

/// TF_DS_LORA_FP32: "1"/"true" keeps the fp32 loop kernels; default: the fused BF16 Tensor-Core path.
pub fn fusedFromEnv() bool {
    const v = std.c.getenv("TF_DS_LORA_FP32") orelse return true;
    const s = std.mem.span(v);
    if (s.len == 0) return true;
    return !(std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true"));
}

/// TF_DS_LORA_DECODE_BF16: "1"/"true" lets decode windows read the fused transposed bf16 operands too. Default off:
/// the 1214-loop adapter files are F32, and rounding them to bf16 for decode dropped Agentic19 at serving params
/// from 17/19 (fp32 decode) to 13/19; prompt chunks still use the fused BF16 GEMMs when fusedFromEnv().
pub fn decodeBf16FromEnv() bool {
    const v = std.c.getenv("TF_DS_LORA_DECODE_BF16") orelse return false;
    const s = std.mem.span(v);
    if (s.len == 0) return false;
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}
