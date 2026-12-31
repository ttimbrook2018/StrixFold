/* The iGPU's half of a decode round on the card (card/igpu.zig launches them on the engine's stream; card/slab.zig has the
 * shared memory, its order rules and who writes what). For each layer and row group:
 *   take   waits for PUB (rank 0: the card's flag; rank 1: the link receiver's), copies x, pick and wts to the device;
 *   give   rank 0: waits for R1, stores own + part 1 (rank 0's half first, in fp32, as coll.collect_add2_bf16 adds the
 *          two halves; the card rounds to bf16), raises RET;
 *   give1  rank 1: stores its half as part 1 for the link, raises R1;
 * and after the last layer, for each group:
 *   tail   waits for TAPS and, on rank 0, HEAD; copies the group's rows to where a HIP round leaves them.
 * The epoch, the rows and the wait's limit come from the slab, so a launch's arguments are the same every round. The waits
 * and flags are card_wait.h's. A wait that expires writes the iGPU's fault line, and so does one
 * that another's fault ends (STOPPED); with any line set a kernel returns without touching its data. A block a row, 256 threads. */
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "../../dsv41_card_slab.h"
#include "card_wait.h"

namespace {

constexpr uint32_t D = TF_DS_CARD_D, SLOTS = TF_DS_CARD_SLOTS, T = 256;

// `bytes` a multiple of 16, by the block's threads
__device__ __forceinline__ void card_copy(void* dst, const void* src, uint32_t bytes) {
    uint4* d = reinterpret_cast<uint4*>(dst);
    const uint4* s = reinterpret_cast<const uint4*>(src);
    for (uint32_t i = threadIdx.x; i < bytes / 16; i += T) d[i] = s[i];
}

}  // namespace

/* x bf16 [R, 5120], pick int32 [R, 6], wts fp32 [R, 6]: exl3_experts.decode's inputs. Grid: the group's rows. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_take(uint8_t* slab, uint32_t group, uint32_t step, uint2* x, int32_t* pick, float* wts) {
    __shared__ int go;
    const uint32_t r = blockIdx.x, t = threadIdx.x;
    if (t == 0) go = card_wait(slab, CARD_RELAXED(&card_desc(slab)->epoch), TF_DS_CARD_PUB_OFF, TF_DS_CARD_AT_PUB, group, step);
    __syncthreads();
    if (!go) return;
    const uint8_t* s = slab + (uint64_t)group * TF_DS_CARD_X_STEP;
    constexpr uint32_t W = D / 4, C = W / T; // (8 bytes a load: every thread the same five)
    const uint2* sx = reinterpret_cast<const uint2*>(s + TF_DS_CARD_X_OFF) + r * W + t;
    uint2 v[C];
#pragma unroll
    for (uint32_t c = 0; c < C; ++c) v[c] = sx[c * T];
    if (t < SLOTS) {
        pick[r * SLOTS + t] = reinterpret_cast<const int32_t*>(s + TF_DS_CARD_PICK_OFF)[r * SLOTS + t];
        wts[r * SLOTS + t] = reinterpret_cast<const float*>(s + TF_DS_CARD_WTS_OFF)[r * SLOTS + t];
    }
#pragma unroll
    for (uint32_t c = 0; c < C; ++c) x[r * W + c * T + t] = v[c];
}

/* own fp32 [R, 5120]: rank 0's routed experts. Grid: the group's rows. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_give(uint8_t* slab, uint32_t group, uint32_t step, const float4* own) {
    __shared__ int go;
    __shared__ uint32_t epoch;
    const uint32_t t = threadIdx.x;
    constexpr uint32_t W = D / 4, C = W / T;
    const uint64_t at = (uint64_t)blockIdx.x * W + t;
    float4 a[C], b[C];
#pragma unroll
    for (uint32_t c = 0; c < C; ++c) a[c] = own[at + c * T]; // (before the wait: it hides their latency)
    if (t == 0) {
        epoch = CARD_RELAXED(&card_desc(slab)->epoch);
        go = card_wait(slab, epoch, TF_DS_CARD_R1_OFF, TF_DS_CARD_AT_R1, group, step);
    }
    __syncthreads();
    if (go) {
        const float4* p1 = reinterpret_cast<const float4*>(slab + TF_DS_CARD_P1_OFF + (uint64_t)group * TF_DS_CARD_P_STEP) + at;
        float4* sum = reinterpret_cast<float4*>(slab + TF_DS_CARD_SUM_OFF + (uint64_t)group * TF_DS_CARD_P_STEP) + at;
#pragma unroll
        for (uint32_t c = 0; c < C; ++c) b[c] = p1[c * T];
#pragma unroll
        for (uint32_t c = 0; c < C; ++c) sum[c * T] = make_float4(a[c].x + b[c].x, a[c].y + b[c].y, a[c].z + b[c].z, a[c].w + b[c].w);
    }
    card_raise(slab, TF_DS_CARD_RET_OFF, group, step, epoch, go != 0);
}

/* own fp32 [R, 5120]: rank 1's routed experts. Grid: the group's rows. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_give1(uint8_t* slab, uint32_t group, uint32_t step, const float4* own) {
    __shared__ int go;
    __shared__ uint32_t epoch;
    if (threadIdx.x == 0) {
        epoch = CARD_RELAXED(&card_desc(slab)->epoch);
        go = !card_faulted(slab);
    }
    __syncthreads();
    constexpr uint32_t row = D * 4;
    if (go) card_copy(slab + TF_DS_CARD_P1_OFF + (uint64_t)group * TF_DS_CARD_P_STEP + blockIdx.x * row, reinterpret_cast<const uint8_t*>(own) + (uint64_t)blockIdx.x * row, row);
    card_raise(slab, TF_DS_CARD_R1_OFF, group, step, epoch, go != 0);
}

/* The round's rows [R]: taps bf16 [R, 3, 5120]; rank 0: tok u32 [R] (head 1), logits fp32 [R, vocab] (head 0) or cand, the
 * gather [2, R] of 528-byte rows (head 3): rank 0's block the card's lists, rank 1's no flag and no candidate; rank 1: both
 * blocks' flags 0 (verify reads them there too). Grid: the group's rows. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_tail(uint8_t* slab, uint32_t group, uint8_t* taps, uint32_t* tok, uint8_t* cand, uint8_t* logits) {
    __shared__ int go;
    __shared__ uint32_t row, rows, head, rank, want_taps;
    const uint32_t t = threadIdx.x;
    if (t == 0) {
        const tf_ds_card_slab_desc* d = card_desc(slab);
        const uint32_t epoch = CARD_RELAXED(&d->epoch);
        row = CARD_RELAXED(&d->start[group]) + blockIdx.x;
        rows = CARD_RELAXED(&d->rows);
        head = CARD_RELAXED(&d->head);
        want_taps = CARD_RELAXED(&d->taps);
        rank = CARD_RELAXED(&reinterpret_cast<const tf_ds_card_slab_head*>(slab)->rank);
        go = (want_taps == 0 ? !card_faulted(slab) : card_wait(slab, epoch, TF_DS_CARD_TAPSF_OFF, TF_DS_CARD_AT_TAPS, group, 0)) &&
             (rank != 0 || card_wait(slab, epoch, TF_DS_CARD_HEADF_OFF, TF_DS_CARD_AT_HEAD, group, 0));
    }
    __syncthreads();
    if (!go) return;
    const uint64_t r = row;
    constexpr uint32_t taps_row = TF_DS_CARD_TAPS * D * 2, stride = TF_DS_CARD_CAND_STRIDE, logits_row = TF_DS_CARD_VOCAB * 4;
    if (want_taps != 0) card_copy(taps + r * taps_row, slab + TF_DS_CARD_TAPS_OFF + r * taps_row, taps_row);
    if (head == 3) {
        uint32_t* c0 = reinterpret_cast<uint32_t*>(cand + r * stride);
        uint32_t* c1 = reinterpret_cast<uint32_t*>(cand + (rows + r) * stride);
        if (rank == 0) {
            card_copy(c0, slab + TF_DS_CARD_CAND_OFF + r * stride, stride);
            // the flag, 64 pairs (-inf, no id), 8 bytes of padding
            if (t < stride / 4) c1[t] = t < 2 || t >= stride / 4 - 2 ? 0u : t % 2 == 0 ? 0xff800000u : 0xffffffffu;
        } else if (t < 2) c0[t] = c1[t] = 0;
    } else if (rank == 0 && head == 1) {
        if (t == 0) tok[r] = reinterpret_cast<const uint32_t*>(slab + TF_DS_CARD_TOK_OFF)[r];
    } else if (rank == 0) {
        card_copy(logits + r * logits_row, slab + TF_DS_CARD_LOGITS_OFF + r * logits_row, logits_row);
    }
}
