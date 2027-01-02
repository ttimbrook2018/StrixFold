// loop.cu's argument structs, grids and limits: the R5-A loop-adapter kernels on the card.
// The HIP reference is zig/kernels/hip/dsv41/loop.hip (the same arithmetic, the same reduction
// order); the launchers are glue.zig's loop* functions. README.md, "The loop".
#ifndef TF_DS_CARD_LOOP_H
#define TF_DS_CARD_LOOP_H
#include <stdint.h>

#define TF_DS_CARD_LOOP_MAX_D 5120       // the model's hidden width, the most an entry kernel takes
#define TF_DS_CARD_LOOP_ENTRY_RANK 128   // the entry's rank (the manifest's entry rank)
#define TF_DS_CARD_LOOP_LORA_RANK 16     // the LoRA's rank (the manifest's LoRA rank)
#define TF_DS_CARD_LOOP_LORA_A_COLS 2    // output columns a lora_a workgroup computes
#define TF_DS_CARD_LOOP_LORA_B_ROWS 8    // rows a lora_b workgroup tiles
#define TF_DS_CARD_LOOP_BLOCK 256        // threads a block, the 256-thread kernels
#define TF_DS_CARD_LOOP_ENTRY_BLOCK 128  // threads a block, the 128-thread kernels
#define TF_DS_CARD_LOOP_WAVES 8          // warps a 256-thread block

// lora_a: t[g][r][c] = sum_k f32(x[r, g*x_gstride + k]) * A[g][k][c], c < C (16 or 32).
// x_kind 0 reads bf16 x, 1 fp32; a_kind 0 reads fp32 A[g][k][c], 1 the fused bf16 A^T[g][c][k],
// 2 the fused fp32 A^T[g][c][k]. A row's arithmetic depends on k and C alone.
typedef struct {
    uint64_t x, a, t;          // device addresses
    uint64_t ldx, x_gstride, a_gstride;
    uint32_t k, c, r, g;       // k the input width, c 16 or 32, r the rows, g the groups
    uint32_t x_kind, a_kind, pad0;
} tf_ds_card_loop_lora_a_args; // 80 B

// lora_b: v = scale * sum_{i<16} fmaf(t[g][r][i], B[g][i][n]) in i order. b_kind 0 reads fp32
// B[g][i][n], 1 the fused pre-scaled bf16 B^T[g][n][i] (v = the sum directly). out_kind 0 (bf16,
// the oracle's rounding): out = bf16(f32(out) + f32(bf16(v))); 1 (fp32): out = out + v;
// 2 (bf16, a row-parallel rank's narrowed local delta): out = bf16(v).
typedef struct {
    uint64_t t, b, out;
    uint64_t t_gstride, b_gstride, o_gstride;
    uint64_t ldo;                // the output's row stride
    uint32_t t_ld, n, r, g;
    uint32_t out_kind, b_kind, pad0;
    float scale;
} tf_ds_card_loop_lora_b_args; // 88 B

// entry_mid: per row-stream (rs = rows * hc), af/sf f32, ra/rs = sqrt(sum squares / D + 1e-6),
// ns = sf/rs, na = af/ra, rn the ns RMS, q = ra/rn; mid[c] = sum_k fmaf(ns[k], A[k][c]) then
// sum_k fmaf(na[k], A[D+k][c]) in one accumulator; stat = (ra, rs, rn, q). D <= 5120.
typedef struct {
    uint64_t anchor, s, a, mid, stat;
    uint32_t rs, d, pad0;
} tf_ds_card_loop_entry_mid_args; // 56 B

// entry_out: out = bf16(af + tanh(gs) * (s_hat - af) + gm * delta), delta = sum_c fmaf(mid[c],
// B[c][n]) in c order, s_hat = (s/rs)*q. Grid (rows*hc, ceil(D/256)); out never aliases anchor or s.
typedef struct {
    uint64_t anchor, s, stat, mid, b, gs, gm, out;
    uint32_t r, hc, d, pad0;
} tf_ds_card_loop_entry_out_args; // 80 B

// loop_cd: LoopCD-Hidden, one block per row-stream. pushed = fmaf(omega, final - ref, final);
// scale = rms(final)/rms(pushed); out = bf16(pushed * scale). out may alias final, not ref.
typedef struct {
    uint64_t final, ref, out;
    uint32_t rs, d, pad0;
    float omega;
} tf_ds_card_loop_cd_args; // 40 B

// reduce_add: out = bf16(f32(base) + f32(bf16(f32(delta0) + f32(delta1)))). Grid-stride.
typedef struct {
    uint64_t base, delta0, delta1, out;
    uint64_t count;
} tf_ds_card_loop_reduce_add_args; // 40 B

// The grids, from the structs (a launcher takes them; the structs may not change).
static inline uint32_t tf_ds_card_loop_lora_a_grid_x(const tf_ds_card_loop_lora_a_args* a) { return (a->r + 3) / 4; }
static inline uint32_t tf_ds_card_loop_lora_a_grid_z(const tf_ds_card_loop_lora_a_args* a) { return a->c / TF_DS_CARD_LOOP_LORA_A_COLS; }
static inline uint32_t tf_ds_card_loop_lora_b_grid_x(const tf_ds_card_loop_lora_b_args* a) { return (a->n + 255) / 256; }
static inline uint32_t tf_ds_card_loop_lora_b_grid_y(const tf_ds_card_loop_lora_b_args* a) { return (a->r + TF_DS_CARD_LOOP_LORA_B_ROWS - 1) / TF_DS_CARD_LOOP_LORA_B_ROWS; }
static inline uint32_t tf_ds_card_loop_entry_out_grid_y(const tf_ds_card_loop_entry_out_args* a) { return (a->d + 255) / 256; }
static inline uint32_t tf_ds_card_loop_reduce_add_grid(const tf_ds_card_loop_reduce_add_args* a) {
    uint64_t g = (a->count + 255) / 256;
    return (uint32_t)(g > 65535 ? 65535 : g);
}

// 1 when the limits hold, else 0: do not launch (glue.zig's loop*Ok twins; sched_test's Fake consults them).
static inline int tf_ds_card_loop_addr_ok(uint64_t v) { return v != 0 && v % 4 == 0; }
static inline int tf_ds_card_loop_lora_a_ok(const tf_ds_card_loop_lora_a_args* a) {
    return tf_ds_card_loop_addr_ok(a->x) && tf_ds_card_loop_addr_ok(a->a) && tf_ds_card_loop_addr_ok(a->t) && a->k > 0 && (a->c == 16 || a->c == 32) &&
        a->r > 0 && a->g > 0 && a->g <= 65535 && a->x_kind <= 1 && a->a_kind <= 2;
}
static inline int tf_ds_card_loop_lora_b_ok(const tf_ds_card_loop_lora_b_args* a) {
    return tf_ds_card_loop_addr_ok(a->t) && tf_ds_card_loop_addr_ok(a->b) && tf_ds_card_loop_addr_ok(a->out) && a->n > 0 && a->r > 0 && a->g > 0 &&
        a->g <= 65535 && a->t_ld >= 16 && a->out_kind <= 2 && a->b_kind <= 1;
}
static inline int tf_ds_card_loop_entry_mid_ok(const tf_ds_card_loop_entry_mid_args* a) {
    return tf_ds_card_loop_addr_ok(a->anchor) && tf_ds_card_loop_addr_ok(a->s) && tf_ds_card_loop_addr_ok(a->a) && tf_ds_card_loop_addr_ok(a->mid) &&
        tf_ds_card_loop_addr_ok(a->stat) && a->rs > 0 && a->d > 0 && a->d <= TF_DS_CARD_LOOP_MAX_D;
}
static inline int tf_ds_card_loop_entry_out_ok(const tf_ds_card_loop_entry_out_args* a) {
    return tf_ds_card_loop_addr_ok(a->anchor) && tf_ds_card_loop_addr_ok(a->s) && tf_ds_card_loop_addr_ok(a->stat) && tf_ds_card_loop_addr_ok(a->mid) &&
        tf_ds_card_loop_addr_ok(a->b) && tf_ds_card_loop_addr_ok(a->gs) && tf_ds_card_loop_addr_ok(a->gm) && tf_ds_card_loop_addr_ok(a->out) &&
        a->r > 0 && a->hc > 0 && a->d > 0 && a->d <= TF_DS_CARD_LOOP_MAX_D && a->out != a->anchor && a->out != a->s;
}
static inline int tf_ds_card_loop_cd_ok(const tf_ds_card_loop_cd_args* a) {
    return tf_ds_card_loop_addr_ok(a->final) && tf_ds_card_loop_addr_ok(a->ref) && tf_ds_card_loop_addr_ok(a->out) && a->rs > 0 && a->d > 0 &&
        a->d <= TF_DS_CARD_LOOP_MAX_D && a->out != a->ref;
}
static inline int tf_ds_card_loop_reduce_add_ok(const tf_ds_card_loop_reduce_add_args* a) {
    return tf_ds_card_loop_addr_ok(a->base) && tf_ds_card_loop_addr_ok(a->delta0) && tf_ds_card_loop_addr_ok(a->delta1) &&
        tf_ds_card_loop_addr_ok(a->out) && a->count > 0;
}

#endif
