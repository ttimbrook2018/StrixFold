// The R5-A loop-adapter kernels on the card: the entry transform, the projection LoRA deltas,
// the row-local reduction and LoopCD. The HIP reference is zig/kernels/hip/dsv41/loop.hip: the
// same arithmetic, the same explicit FP32 FMA accumulation (-ffp-contract=off is the build's
// --fmad=false) with per-lane strided FMA + warp-shuffle reduction and BF16 boundaries, so a
// row's result depends on that row's inputs only, not on the grid. loop.h holds the argument
// structs and the grids; glue.zig's loop* functions launch them. The __global__ kernels take
// that struct by value (the card's convention, as route.cu's kernels): the driver copies it
// into the parameter buffer. A const-ref parameter would be a .param .u64 .ptr the device
// dereferences as a global address, which no host-side struct can satisfy.
#include "loop.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>

typedef __nv_bfloat16 tf_ds_card_loop_bf16;

__device__ __forceinline__ float loop_bf16_float(tf_ds_card_loop_bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ tf_ds_card_loop_bf16 loop_bf16_round(float v) { return __float2bfloat16(v); }

__device__ __forceinline__ float loop_load(const void* x, uint32_t kind, int64_t i) {
    return kind == 0 ? loop_bf16_float(reinterpret_cast<const tf_ds_card_loop_bf16*>(x)[i])
                     : reinterpret_cast<const float*>(x)[i];
}

// Every lane ends with the same sum; callers use the wave result or its lane 0.
__device__ __forceinline__ float loop_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float loop_block_sum128(float v, float* red) {
    v = loop_warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    const float s = __fadd_rn(__fadd_rn(__fadd_rn(red[0], red[1]), red[2]), red[3]);
    __syncthreads();
    return s;
}

// lora_a: a tile is four rows, 256 threads; lane t accumulates k = t, t + 256, ... in order with
// fmaf, the 32 lanes reduce by xor shuffles 16..1, the eight warps are summed in wave order.
// The grid's z splits the C output columns into tiles of two.
template <int C>
__device__ __forceinline__ void loop_lora_a_body(const tf_ds_card_loop_lora_a_args& a) {
    __shared__ float red[8][4 * TF_DS_CARD_LOOP_LORA_A_COLS];
    const int32_t g = blockIdx.y;
    const int32_t col0 = blockIdx.z * TF_DS_CARD_LOOP_LORA_A_COLS;
    const int32_t r0 = blockIdx.x * 4;
    const int32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const tf_ds_card_loop_bf16* at = reinterpret_cast<const tf_ds_card_loop_bf16*>(a.a) + (int64_t)g * a.a_gstride;
    const float* af = reinterpret_cast<const float*>(a.a) + (int64_t)g * a.a_gstride;
    float acc[4][TF_DS_CARD_LOOP_LORA_A_COLS];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int c = 0; c < TF_DS_CARD_LOOP_LORA_A_COLS; ++c) acc[i][c] = 0.0f;
    for (int32_t k = tid; k < (int32_t)a.k; k += 256) {
        float xv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            xv[i] = (r0 + i < (int32_t)a.r) ? loop_load(reinterpret_cast<const void*>(a.x), a.x_kind, (int64_t)(r0 + i) * a.ldx + (int64_t)g * a.x_gstride + k) : 0.0f;
#pragma unroll
        for (int c = 0; c < TF_DS_CARD_LOOP_LORA_A_COLS; ++c) {
            const int32_t col = col0 + c;
            const float av = a.a_kind == 1 ? loop_bf16_float(at[(int64_t)col * a.k + k])
                                           : (a.a_kind == 2 ? af[(int64_t)col * a.k + k] : af[(int64_t)k * C + col]);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i][c] = __fmaf_rn(xv[i], av, acc[i][c]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int c = 0; c < TF_DS_CARD_LOOP_LORA_A_COLS; ++c) {
            const float v = loop_warp_sum(acc[i][c]);
            if (lane == 0) red[warp][i * TF_DS_CARD_LOOP_LORA_A_COLS + c] = v;
        }
    __syncthreads();
    if (tid < 4 * TF_DS_CARD_LOOP_LORA_A_COLS) {
        const int i = tid / TF_DS_CARD_LOOP_LORA_A_COLS;
        const int c = tid % TF_DS_CARD_LOOP_LORA_A_COLS;
        if (r0 + i < (int32_t)a.r) {
            float s = red[0][tid];
#pragma unroll
            for (int w = 1; w < 8; ++w) s = __fadd_rn(s, red[w][tid]);
            reinterpret_cast<float*>(a.t)[((int64_t)g * a.r + r0 + i) * C + (col0 + c)] = s;
        }
    }
}

extern "C" __global__ void __launch_bounds__(TF_DS_CARD_LOOP_BLOCK) tf_ds_card_loop_lora_a(const tf_ds_card_loop_lora_a_args a) {
    if (a.c == 32) loop_lora_a_body<32>(a);
    else loop_lora_a_body<16>(a);
}

// lora_b: rows are independent; t is read once into shared memory, B once per output column.
extern "C" __global__ void __launch_bounds__(TF_DS_CARD_LOOP_BLOCK) tf_ds_card_loop_lora_b(const tf_ds_card_loop_lora_b_args a) {
    __shared__ float ts[TF_DS_CARD_LOOP_LORA_B_ROWS][TF_DS_CARD_LOOP_LORA_RANK];
    const int32_t r0 = blockIdx.y * TF_DS_CARD_LOOP_LORA_B_ROWS;
    const int32_t g = blockIdx.z;
    const int32_t rm = ((int32_t)a.r - r0 < TF_DS_CARD_LOOP_LORA_B_ROWS) ? ((int32_t)a.r - r0) : TF_DS_CARD_LOOP_LORA_B_ROWS;
    if (threadIdx.x < rm * TF_DS_CARD_LOOP_LORA_RANK) {
        const int32_t j = threadIdx.x / TF_DS_CARD_LOOP_LORA_RANK;
        const int32_t i = threadIdx.x % TF_DS_CARD_LOOP_LORA_RANK;
        ts[j][i] = reinterpret_cast<const float*>(a.t)[(int64_t)g * a.t_gstride + (int64_t)(r0 + j) * a.t_ld + i];
    }
    __syncthreads();
    const int32_t n = blockIdx.x * 256 + threadIdx.x;
    if (n >= (int32_t)a.n) return;
    const tf_ds_card_loop_bf16* br = reinterpret_cast<const tf_ds_card_loop_bf16*>(a.b) + (int64_t)g * a.b_gstride + (int64_t)n * TF_DS_CARD_LOOP_LORA_RANK;
    const float* bf = reinterpret_cast<const float*>(a.b) + (int64_t)g * a.b_gstride + n;
    float z[TF_DS_CARD_LOOP_LORA_B_ROWS];
#pragma unroll
    for (int j = 0; j < TF_DS_CARD_LOOP_LORA_B_ROWS; ++j) z[j] = 0.0f;
#pragma unroll
    for (int i = 0; i < TF_DS_CARD_LOOP_LORA_RANK; ++i) {
        const float bi = a.b_kind == 1 ? loop_bf16_float(br[i]) : bf[(int64_t)i * a.n];
#pragma unroll
        for (int j = 0; j < TF_DS_CARD_LOOP_LORA_B_ROWS; ++j) {
            if (j < rm) z[j] = __fmaf_rn(ts[j][i], bi, z[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < TF_DS_CARD_LOOP_LORA_B_ROWS; ++j) {
        if (j >= rm) break;
        const float v = a.b_kind == 1 ? z[j] : __fmul_rn(z[j], a.scale);
        const int64_t o = (int64_t)g * a.o_gstride + (int64_t)(r0 + j) * a.ldo + n;
        if (a.out_kind == 0) {
            tf_ds_card_loop_bf16* ob = reinterpret_cast<tf_ds_card_loop_bf16*>(a.out);
            const float d = loop_bf16_float(loop_bf16_round(v));
            ob[o] = loop_bf16_round(__fadd_rn(loop_bf16_float(ob[o]), d));
        } else if (a.out_kind == 1) {
            float* of = reinterpret_cast<float*>(a.out);
            of[o] = __fadd_rn(of[o], v);
        } else {
            tf_ds_card_loop_bf16* ob = reinterpret_cast<tf_ds_card_loop_bf16*>(a.out);
            ob[o] = loop_bf16_round(v);
        }
    }
}

// entry_mid: per row-stream, the normalization + stats of the anchor and s, and the mid GEMM
// over the concatenated [ns | na] rows (the entry_apply concatenation order).
extern "C" __global__ void __launch_bounds__(TF_DS_CARD_LOOP_ENTRY_BLOCK) tf_ds_card_loop_entry_mid(const tf_ds_card_loop_entry_mid_args a) {
    __shared__ float af[TF_DS_CARD_LOOP_MAX_D];
    __shared__ float sf[TF_DS_CARD_LOOP_MAX_D];
    __shared__ float red[4];
    const int64_t row = blockIdx.x;
    const int32_t tid = threadIdx.x;
    const tf_ds_card_loop_bf16* ar = reinterpret_cast<const tf_ds_card_loop_bf16*>(a.anchor) + row * a.d;
    const tf_ds_card_loop_bf16* sr = reinterpret_cast<const tf_ds_card_loop_bf16*>(a.s) + row * a.d;
    float sa = 0.0f, ss = 0.0f;
    for (int32_t k = tid; k < (int32_t)a.d; k += 128) {
        const float av = loop_bf16_float(ar[k]);
        const float v = loop_bf16_float(sr[k]);
        af[k] = av;
        sf[k] = v;
        sa = __fmaf_rn(av, av, sa);
        ss = __fmaf_rn(v, v, ss);
    }
    const float fd = (float)a.d;
    const float ra = __fsqrt_rn(__fadd_rn(__fdiv_rn(loop_block_sum128(sa, red), fd), 1e-6f));
    const float rs = __fsqrt_rn(__fadd_rn(__fdiv_rn(loop_block_sum128(ss, red), fd), 1e-6f));
    float sn = 0.0f;
    for (int32_t k = tid; k < (int32_t)a.d; k += 128) {
        const float ns = __fdiv_rn(sf[k], rs);
        sf[k] = ns;
        af[k] = __fdiv_rn(af[k], ra);
        sn = __fmaf_rn(ns, ns, sn);
    }
    const float rn = __fsqrt_rn(__fadd_rn(__fdiv_rn(loop_block_sum128(sn, red), fd), 1e-6f));
    float acc = 0.0f;
    for (int32_t k = 0; k < (int32_t)a.d; ++k) acc = __fmaf_rn(sf[k], reinterpret_cast<const float*>(a.a)[(int64_t)k * TF_DS_CARD_LOOP_ENTRY_RANK + tid], acc);
    for (int32_t k = 0; k < (int32_t)a.d; ++k)
        acc = __fmaf_rn(af[k], reinterpret_cast<const float*>(a.a)[(int64_t)(a.d + k) * TF_DS_CARD_LOOP_ENTRY_RANK + tid], acc);
    reinterpret_cast<float*>(a.mid)[row * TF_DS_CARD_LOOP_ENTRY_RANK + tid] = acc;
    if (tid == 0) {
        float* st = reinterpret_cast<float*>(a.stat) + row * 4;
        st[0] = ra;
        st[1] = rs;
        st[2] = rn;
        st[3] = __fdiv_rn(ra, rn);
    }
}

// entry_out: the epilogue, torch's evaluation order: out = bf16(af + tanh(gs)*(s_hat - af) + gm*delta).
extern "C" __global__ void __launch_bounds__(TF_DS_CARD_LOOP_BLOCK) tf_ds_card_loop_entry_out(const tf_ds_card_loop_entry_out_args a) {
    __shared__ float m[TF_DS_CARD_LOOP_ENTRY_RANK];
    const int64_t row = blockIdx.x;
    const int32_t j = row % a.hc;
    const int32_t n = blockIdx.y * 256 + threadIdx.x;
    if (threadIdx.x < TF_DS_CARD_LOOP_ENTRY_RANK) m[threadIdx.x] = reinterpret_cast<const float*>(a.mid)[row * TF_DS_CARD_LOOP_ENTRY_RANK + threadIdx.x];
    __syncthreads();
    if (n >= (int32_t)a.d) return;
    float delta = 0.0f;
#pragma unroll
    for (int c = 0; c < TF_DS_CARD_LOOP_ENTRY_RANK; ++c) delta = __fmaf_rn(m[c], reinterpret_cast<const float*>(a.b)[(int64_t)c * a.d + n], delta);
    const float rs = reinterpret_cast<const float*>(a.stat)[row * 4 + 1];
    const float q = reinterpret_cast<const float*>(a.stat)[row * 4 + 3];
    const float av = loop_bf16_float(reinterpret_cast<const tf_ds_card_loop_bf16*>(a.anchor)[row * a.d + n]);
    const float ns = __fdiv_rn(loop_bf16_float(reinterpret_cast<const tf_ds_card_loop_bf16*>(a.s)[row * a.d + n]), rs);
    const float s_hat = __fmul_rn(ns, q);
    const float t1 = __fsub_rn(s_hat, av);
    const float t2 = __fmul_rn(tanhf(reinterpret_cast<const float*>(a.gs)[(int64_t)j * a.d + n]), t1);
    const float t3 = __fadd_rn(av, t2);
    const float t4 = __fmul_rn(reinterpret_cast<const float*>(a.gm)[(int64_t)j * a.d + n], delta);
    reinterpret_cast<tf_ds_card_loop_bf16*>(a.out)[row * a.d + n] = loop_bf16_round(__fadd_rn(t3, t4));
}

// loop_cd: LoopCD-Hidden, one 128-thread block per row-stream. out may alias final, not ref.
extern "C" __global__ void __launch_bounds__(TF_DS_CARD_LOOP_ENTRY_BLOCK) tf_ds_card_loop_cd(const tf_ds_card_loop_cd_args a) {
    __shared__ float pushed[TF_DS_CARD_LOOP_MAX_D];
    __shared__ float red[4];
    const int64_t row = blockIdx.x;
    const int32_t tid = threadIdx.x;
    const tf_ds_card_loop_bf16* fr = reinterpret_cast<const tf_ds_card_loop_bf16*>(a.final) + row * a.d;
    const tf_ds_card_loop_bf16* rr = reinterpret_cast<const tf_ds_card_loop_bf16*>(a.ref) + row * a.d;
    tf_ds_card_loop_bf16* orow = reinterpret_cast<tf_ds_card_loop_bf16*>(a.out) + row * a.d;
    float sf = 0.0f, sp = 0.0f;
    for (int32_t k = tid; k < (int32_t)a.d; k += 128) {
        const float mf = loop_bf16_float(fr[k]);
        const float rf = loop_bf16_float(rr[k]);
        const float p = __fmaf_rn(a.omega, __fsub_rn(mf, rf), mf);
        pushed[k] = p;
        sf = __fmaf_rn(mf, mf, sf);
        sp = __fmaf_rn(p, p, sp);
    }
    const float fd = (float)a.d;
    const float rms_f = __fsqrt_rn(__fadd_rn(__fdiv_rn(loop_block_sum128(sf, red), fd), 1e-6f));
    const float rms_p = __fsqrt_rn(__fadd_rn(__fdiv_rn(loop_block_sum128(sp, red), fd), 1e-6f));
    const float scale = __fdiv_rn(rms_f, rms_p);
    for (int32_t k = tid; k < (int32_t)a.d; k += 128)
        orow[k] = loop_bf16_round(__fmul_rn(pushed[k], scale));
}

// reduce_add: both local deltas are already narrowed, their sum narrows, then the reduced base
// is added with the final BF16 rounding.
extern "C" __global__ void __launch_bounds__(TF_DS_CARD_LOOP_BLOCK) tf_ds_card_loop_reduce_add(const tf_ds_card_loop_reduce_add_args a) {
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < a.count;
         i += (uint64_t)gridDim.x * blockDim.x) {
        const float d = __fadd_rn(loop_bf16_float(reinterpret_cast<const tf_ds_card_loop_bf16*>(a.delta0)[i]),
                                  loop_bf16_float(reinterpret_cast<const tf_ds_card_loop_bf16*>(a.delta1)[i]));
        const float narrowed = loop_bf16_float(loop_bf16_round(d));
        reinterpret_cast<tf_ds_card_loop_bf16*>(a.out)[i] = loop_bf16_round(__fadd_rn(loop_bf16_float(reinterpret_cast<const tf_ds_card_loop_bf16*>(a.base)[i]), narrowed));
    }
}
