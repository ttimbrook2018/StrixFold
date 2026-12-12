//! The resident LoRA view shared by prompt execution and loop_resident.zig (PR 5). The types live here so prompt.zig
//! never imports the resident allocator; loop_resident.zig re-exports them and fills them from the adapter.
const loop_ops = @import("loop_ops.zig");
const weights = @import("weights.zig");

/// A device LoRA pair, this rank's slice: f32 A [k, 16], B [16, n].
pub const Pair = struct { a: u64, b: u64, k: u32, n: u32 };

/// One core/coda layer's resident adapter. wq_a and wkv share one packed lora_a; so do shared w1 and w3.
pub const Layer = struct {
    in_a: u64, // f32 [D, 32] = [wq_a.A | wkv.A]
    wq_a_b: u64,
    wkv_b: u64,
    wq_b: Pair, // A [q_rank, 16] whole, B [16, local heads * head_dim]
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
};