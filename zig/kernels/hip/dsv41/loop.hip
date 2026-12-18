/* R5-A's loop-adapter kernels on gfx1151 (PR 3, ADAPTER.md section 6): the entry anchor/prior transform and the
 * projection LoRA deltas. The entry geometry and reduction order are Kalibrated-Loop's dsv41_loop.cu (pinned
 * 68179767eee7f6a32ffd9c116a86dbd5b761965c), with the PR contract's explicit FMA: each product is fused into its
 * accumulator in increasing input order (-ffp-contract=off makes fmaf the only fused operation). FP32 accumulators
 * throughout; the only narrowings are the documented BF16 boundaries.
 *
 * loop.lora_a: t[g][r][c] = sum_k f32(x[r, g*x_gstride + k]) * A[g][k][c] for c < C (16 or 32). A tile is four rows,
 * 256 threads: lane t accumulates k = t, t + 256, ... in order with fmaf, the 32 lanes reduce by xor shuffles
 * 16..1, and the eight warps are summed in wave order. A row's arithmetic depends on k and C alone, not on the
 * tile's row count or its place in it. The grid's z dimension splits the C output columns into tiles of two (8 or
 * 16 workgroups per row tile): small decode row counts fill more CUs, each column's reduction is unchanged.
 * a_kind 0 reads the reference fp32 A[g][k][c]; a_kind 1 reads the fused path's transposed bf16 A^T[g][c][k]
 * (unscaled; the same buffer hipBLAS reads), converting each weight to f32 before the fma. lora_b's rows are
 * independent.
 *
 * loop.lora_b: v = scale * sum_{i<16} fmaf(t[g][r][i], B[g][i][n]) in i order. b_kind 0 reads the reference fp32
 * B[g][i][n]; b_kind 1 reads the fused path's transposed, pre-scaled bf16 B^T[g][n][i] (scale folded into the bf16
 * upload; for R5-A's scale 2.0 the scaling is exact) and uses v = sum directly. out_kind 0 (bf16, the oracle's
 * rounding): out = bf16(f32(out) + f32(bf16(v))); out_kind 1 (fp32, trainer/partial): out = out + v; out_kind 2
 * (bf16, a row-parallel rank's narrowed local delta): out = bf16(v). The third form feeds loop.reduce_add, so
 * row-parallel wo_b and shared w2 reduce bf16 local deltas before adding the reduced base projection.
 *
 * loop.reduce_add: out = bf16(f32(base) + f32(bf16(f32(delta0) + f32(delta1)))): both local deltas are already
 * narrowed, their sum narrows, then the reduced base is added with the final BF16 rounding.
 *
 * loop.entry_mid: per row-stream, af/sf as f32, ra/rs = sqrt(sum squares / D + 1e-6) with the 128-thread strided
 * fmaf partials reduced by xor shuffles and then the four waves in order. ns = sf/rs, na = af/ra, rn is ns's RMS,
 * q = ra/rn. mid[c] = sum_{k<D} fmaf(ns[k], A[k][c]) then sum_{k<D} fmaf(na[k], A[D+k][c]) in one accumulator
 * (the entry_apply concatenation order), and stat = (ra, rs, rn, q). D <= 5120; af/sf are 40 KB of static shared.
 *
 * loop.entry_out: out = bf16(af + tanh(gs) * (s_hat - af) + gm * delta), torch's evaluation order, with
 * delta = sum_{c<128} fmaf(mid[c], B[c][n]) in c order and s_hat = (s/rs)*q. Grid (rows*hc, ceil(D/256)), 256
 * threads; out never aliases anchor or s.
 *
 * loop.cd: LoopCD-Hidden (PR 7), one 128-thread block per row-stream. pushed = fmaf(omega, final - ref, final);
 * scale = rms(final)/rms(pushed); out = bf16(pushed * scale). The two sums use the entry kernel's 128-thread
 * xor/wave order. out may alias final; ref must stay separate.
 */
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>
#include "abi.h"

typedef __hip_bfloat16 tf_ds_loop_bf16;

#define TF_DS_LOOP_MAX_D 5120
#define TF_DS_LOOP_ENTRY_RANK 128
#define TF_DS_LOOP_LORA_RANK 16

__device__ __forceinline__ float tf_ds_loop_bf16_float(tf_ds_loop_bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ tf_ds_loop_bf16 tf_ds_loop_bf16_round(float v) { return __float2bfloat16(v); }

__device__ __forceinline__ float tf_ds_loop_load(const void* x, int32_t kind, int64_t i) {
    return kind == 0 ? tf_ds_loop_bf16_float(reinterpret_cast<const tf_ds_loop_bf16*>(x)[i])
                     : reinterpret_cast<const float*>(x)[i];
}

// Every lane ends with the same sum; callers use the wave result or its lane 0.
__device__ __forceinline__ float tf_ds_loop_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor(v, off));
    return v;
}

#define TF_DS_LOOP_LORA_A_COLS 2

template <int C>
__device__ __forceinline__ void tf_ds_loop_lora_a_body(const void* x, int64_t ldx, int32_t x_kind, const void* A,
                                                       int32_t a_kind, int32_t K, float* t, int32_t R,
                                                       int64_t x_gstride, int64_t a_gstride) {
    __shared__ float red[8][4 * TF_DS_LOOP_LORA_A_COLS];
    const int32_t g = blockIdx.y;
    const int32_t col0 = blockIdx.z * TF_DS_LOOP_LORA_A_COLS;
    const int32_t r0 = blockIdx.x * 4;
    const int32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const tf_ds_loop_bf16* at = reinterpret_cast<const tf_ds_loop_bf16*>(A) + (int64_t)g * a_gstride;
    const float* af = reinterpret_cast<const float*>(A) + (int64_t)g * a_gstride;
    float acc[4][TF_DS_LOOP_LORA_A_COLS];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int c = 0; c < TF_DS_LOOP_LORA_A_COLS; ++c) acc[i][c] = 0.0f;
    for (int32_t k = tid; k < K; k += 256) {
        float xv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            xv[i] = (r0 + i < R) ? tf_ds_loop_load(x, x_kind, (int64_t)(r0 + i) * ldx + (int64_t)g * x_gstride + k) : 0.0f;
#pragma unroll
        for (int c = 0; c < TF_DS_LOOP_LORA_A_COLS; ++c) {
            const int32_t col = col0 + c;
            const float av = a_kind == 1 ? tf_ds_loop_bf16_float(at[(int64_t)col * K + k])
                                         : (a_kind == 2 ? af[(int64_t)col * K + k] : af[(int64_t)k * C + col]);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i][c] = __fmaf_rn(xv[i], av, acc[i][c]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int c = 0; c < TF_DS_LOOP_LORA_A_COLS; ++c) {
            const float v = tf_ds_loop_warp_sum(acc[i][c]);
            if (lane == 0) red[warp][i * TF_DS_LOOP_LORA_A_COLS + c] = v;
        }
    __syncthreads();
    if (tid < 4 * TF_DS_LOOP_LORA_A_COLS) {
        const int i = tid / TF_DS_LOOP_LORA_A_COLS;
        const int c = tid % TF_DS_LOOP_LORA_A_COLS;
        if (r0 + i < R) {
            float s = red[0][tid];
#pragma unroll
            for (int w = 1; w < 8; ++w) s = __fadd_rn(s, red[w][tid]);
            t[((int64_t)g * R + r0 + i) * C + (col0 + c)] = s;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_loop_lora_a(const void* x, int64_t ldx, int32_t x_kind,
                                                                     const void* A, int32_t K, int32_t C, float* t,
                                                                     int32_t R, int32_t G, int64_t x_gstride,
                                                                     int64_t a_gstride, int32_t a_kind) {
    (void)G;
    if (C == 32) tf_ds_loop_lora_a_body<32>(x, ldx, x_kind, A, a_kind, K, t, R, x_gstride, a_gstride);
    else tf_ds_loop_lora_a_body<16>(x, ldx, x_kind, A, a_kind, K, t, R, x_gstride, a_gstride);
}

#define TF_DS_LOOP_LORA_B_ROWS 8

extern "C" __global__ void __launch_bounds__(256) tf_ds_loop_lora_b(const float* t, int32_t t_ld, const void* B,
                                                                     int32_t N, float scale, void* out, int64_t ldo,
                                                                     int32_t out_kind, int32_t R, int32_t G,
                                                                     int64_t t_gstride, int64_t b_gstride,
                                                                     int64_t o_gstride, int32_t b_kind) {
    (void)G;
    __shared__ float ts[TF_DS_LOOP_LORA_B_ROWS][TF_DS_LOOP_LORA_RANK];
    const int32_t r0 = blockIdx.y * TF_DS_LOOP_LORA_B_ROWS;
    const int32_t g = blockIdx.z;
    const int32_t rm = (R - r0 < TF_DS_LOOP_LORA_B_ROWS) ? (R - r0) : TF_DS_LOOP_LORA_B_ROWS;
    if (threadIdx.x < rm * TF_DS_LOOP_LORA_RANK) {
        const int32_t j = threadIdx.x / TF_DS_LOOP_LORA_RANK;
        const int32_t i = threadIdx.x % TF_DS_LOOP_LORA_RANK;
        ts[j][i] = t[(int64_t)g * t_gstride + (int64_t)(r0 + j) * t_ld + i];
    }
    __syncthreads();
    const int32_t n = blockIdx.x * 256 + threadIdx.x;
    if (n >= N) return;
    const tf_ds_loop_bf16* br = reinterpret_cast<const tf_ds_loop_bf16*>(B) + (int64_t)g * b_gstride +
                                (int64_t)n * TF_DS_LOOP_LORA_RANK;
    const float* bf = reinterpret_cast<const float*>(B) + (int64_t)g * b_gstride + n;
    float z[TF_DS_LOOP_LORA_B_ROWS];
#pragma unroll
    for (int j = 0; j < TF_DS_LOOP_LORA_B_ROWS; ++j) z[j] = 0.0f;
#pragma unroll
    for (int i = 0; i < TF_DS_LOOP_LORA_RANK; ++i) {
        const float bi = b_kind == 1 ? tf_ds_loop_bf16_float(br[i]) : bf[(int64_t)i * N];
#pragma unroll
        for (int j = 0; j < TF_DS_LOOP_LORA_B_ROWS; ++j) {
            if (j < rm) z[j] = __fmaf_rn(ts[j][i], bi, z[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < TF_DS_LOOP_LORA_B_ROWS; ++j) {
        if (j >= rm) break;
        const float v = b_kind == 1 ? z[j] : __fmul_rn(z[j], scale);
        const int64_t o = (int64_t)g * o_gstride + (int64_t)(r0 + j) * ldo + n;
        if (out_kind == 0) {
            tf_ds_loop_bf16* ob = reinterpret_cast<tf_ds_loop_bf16*>(out);
            const float d = tf_ds_loop_bf16_float(tf_ds_loop_bf16_round(v));
            ob[o] = tf_ds_loop_bf16_round(__fadd_rn(tf_ds_loop_bf16_float(ob[o]), d));
        } else if (out_kind == 1) {
            float* of = reinterpret_cast<float*>(out);
            of[o] = __fadd_rn(of[o], v);
        } else {
            tf_ds_loop_bf16* ob = reinterpret_cast<tf_ds_loop_bf16*>(out);
            ob[o] = tf_ds_loop_bf16_round(v);
        }
    }
}

__device__ __forceinline__ float tf_ds_loop_block_sum128(float v, float* red) {
    v = tf_ds_loop_warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    const float s = __fadd_rn(__fadd_rn(__fadd_rn(red[0], red[1]), red[2]), red[3]);
    __syncthreads();
    return s;
}

extern "C" __global__ void __launch_bounds__(128) tf_ds_loop_entry_mid(const tf_ds_loop_bf16* anchor,
                                                                        const tf_ds_loop_bf16* s, const float* A,
                                                                        float* mid, float* stat, int32_t RS, int32_t D) {
    __shared__ float af[TF_DS_LOOP_MAX_D];
    __shared__ float sf[TF_DS_LOOP_MAX_D];
    __shared__ float red[4];
    (void)RS;
    const int64_t row = blockIdx.x;
    const int32_t tid = threadIdx.x;
    const tf_ds_loop_bf16* ar = anchor + row * D;
    const tf_ds_loop_bf16* sr = s + row * D;
    float sa = 0.0f, ss = 0.0f;
    for (int32_t k = tid; k < D; k += 128) {
        const float a = tf_ds_loop_bf16_float(ar[k]);
        const float v = tf_ds_loop_bf16_float(sr[k]);
        af[k] = a;
        sf[k] = v;
        sa = __fmaf_rn(a, a, sa);
        ss = __fmaf_rn(v, v, ss);
    }
    const float fd = (float)D;
    const float ra = __fsqrt_rn(__fadd_rn(__fdiv_rn(tf_ds_loop_block_sum128(sa, red), fd), 1e-6f));
    const float rs = __fsqrt_rn(__fadd_rn(__fdiv_rn(tf_ds_loop_block_sum128(ss, red), fd), 1e-6f));
    float sn = 0.0f;
    for (int32_t k = tid; k < D; k += 128) {
        const float ns = __fdiv_rn(sf[k], rs);
        sf[k] = ns;
        af[k] = __fdiv_rn(af[k], ra);
        sn = __fmaf_rn(ns, ns, sn);
    }
    const float rn = __fsqrt_rn(__fadd_rn(__fdiv_rn(tf_ds_loop_block_sum128(sn, red), fd), 1e-6f));
    float acc = 0.0f;
    for (int32_t k = 0; k < D; ++k) acc = __fmaf_rn(sf[k], A[(int64_t)k * TF_DS_LOOP_ENTRY_RANK + tid], acc);
    for (int32_t k = 0; k < D; ++k)
        acc = __fmaf_rn(af[k], A[(int64_t)(D + k) * TF_DS_LOOP_ENTRY_RANK + tid], acc);
    mid[row * TF_DS_LOOP_ENTRY_RANK + tid] = acc;
    if (tid == 0) {
        float* st = stat + row * 4;
        st[0] = ra;
        st[1] = rs;
        st[2] = rn;
        st[3] = __fdiv_rn(ra, rn);
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_loop_entry_out(const tf_ds_loop_bf16* anchor,
                                                                        const tf_ds_loop_bf16* s, const float* stat,
                                                                        const float* mid, const float* B, const float* gs,
                                                                        const float* gm, tf_ds_loop_bf16* out, int32_t R,
                                                                        int32_t hc, int32_t D) {
    __shared__ float m[TF_DS_LOOP_ENTRY_RANK];
    (void)R;
    const int64_t row = blockIdx.x;
    const int32_t j = row % hc;
    const int32_t n = blockIdx.y * 256 + threadIdx.x;
    if (threadIdx.x < TF_DS_LOOP_ENTRY_RANK) m[threadIdx.x] = mid[row * TF_DS_LOOP_ENTRY_RANK + threadIdx.x];
    __syncthreads();
    if (n >= D) return;
    float delta = 0.0f;
#pragma unroll
    for (int c = 0; c < TF_DS_LOOP_ENTRY_RANK; ++c) delta = __fmaf_rn(m[c], B[(int64_t)c * D + n], delta);
    const float rs = stat[row * 4 + 1];
    const float q = stat[row * 4 + 3];
    const float a = tf_ds_loop_bf16_float(anchor[row * D + n]);
    const float ns = __fdiv_rn(tf_ds_loop_bf16_float(s[row * D + n]), rs);
    const float s_hat = __fmul_rn(ns, q);
    const float t1 = __fsub_rn(s_hat, a);
    const float t2 = __fmul_rn(tanhf(gs[(int64_t)j * D + n]), t1);
    const float t3 = __fadd_rn(a, t2);
    const float t4 = __fmul_rn(gm[(int64_t)j * D + n], delta);
    out[row * D + n] = tf_ds_loop_bf16_round(__fadd_rn(t3, t4));
}

// entry_prep: the per-row-stream normalization + stats of entry_mid, writing the normalized [ns | na] fp32 rows
// (2D floats a row) for the hipBLAS Sgemm path on prompt chunks. Same 128-thread reductions as entry_mid.
extern "C" __global__ void __launch_bounds__(128) tf_ds_loop_entry_prep(const tf_ds_loop_bf16* anchor,
                                                                         const tf_ds_loop_bf16* s, float* xout, float* stat,
                                                                         int32_t RS, int32_t D) {
    __shared__ float af[TF_DS_LOOP_MAX_D];
    __shared__ float sf[TF_DS_LOOP_MAX_D];
    __shared__ float red[4];
    (void)RS;
    const int64_t row = blockIdx.x;
    const int32_t tid = threadIdx.x;
    const tf_ds_loop_bf16* ar = anchor + row * D;
    const tf_ds_loop_bf16* sr = s + row * D;
    float sa = 0.0f, ss = 0.0f;
    for (int32_t k = tid; k < D; k += 128) {
        const float a = tf_ds_loop_bf16_float(ar[k]);
        const float v = tf_ds_loop_bf16_float(sr[k]);
        af[k] = a;
        sf[k] = v;
        sa = __fmaf_rn(a, a, sa);
        ss = __fmaf_rn(v, v, ss);
    }
    const float fd = (float)D;
    const float ra = __fsqrt_rn(__fadd_rn(__fdiv_rn(tf_ds_loop_block_sum128(sa, red), fd), 1e-6f));
    const float rs = __fsqrt_rn(__fadd_rn(__fdiv_rn(tf_ds_loop_block_sum128(ss, red), fd), 1e-6f));
    float sn = 0.0f;
    float* xr = xout + row * (int64_t)2 * D;
    for (int32_t k = tid; k < D; k += 128) {
        const float ns = __fdiv_rn(sf[k], rs);
        sf[k] = ns;
        af[k] = __fdiv_rn(af[k], ra);
        sn = __fmaf_rn(ns, ns, sn);
        xr[k] = ns;
        xr[D + k] = af[k];
    }
    const float rn = __fsqrt_rn(__fadd_rn(__fdiv_rn(tf_ds_loop_block_sum128(sn, red), fd), 1e-6f));
    if (tid == 0) {
        float* st = stat + row * 4;
        st[0] = ra;
        st[1] = rs;
        st[2] = rn;
        st[3] = __fdiv_rn(ra, rn);
    }
}

// entry_apply: entry_out's epilogue with the delta precomputed by the Sgemm (delta [row, D] fp32).
extern "C" __global__ void __launch_bounds__(256) tf_ds_loop_entry_apply(const tf_ds_loop_bf16* anchor,
                                                                          const tf_ds_loop_bf16* s, const float* stat,
                                                                          const float* delta, const float* gs,
                                                                          const float* gm, tf_ds_loop_bf16* out,
                                                                          int32_t RS, int32_t hc, int32_t D) {
    (void)RS;
    const int64_t row = blockIdx.x;
    const int32_t j = row % hc;
    const int32_t n = blockIdx.y * 256 + threadIdx.x;
    if (n >= D) return;
    const float rs = stat[row * 4 + 1];
    const float q = stat[row * 4 + 3];
    const float a = tf_ds_loop_bf16_float(anchor[row * D + n]);
    const float ns = __fdiv_rn(tf_ds_loop_bf16_float(s[row * D + n]), rs);
    const float s_hat = __fmul_rn(ns, q);
    const float t1 = __fsub_rn(s_hat, a);
    const float t2 = __fmul_rn(tanhf(gs[(int64_t)j * D + n]), t1);
    const float t3 = __fadd_rn(a, t2);
    const float t4 = __fmul_rn(gm[(int64_t)j * D + n], delta[row * D + n]);
    out[row * D + n] = tf_ds_loop_bf16_round(__fadd_rn(t3, t4));
}

extern "C" __global__ void __launch_bounds__(128) tf_ds_loop_cd(const tf_ds_loop_bf16* final,
                                                                  const tf_ds_loop_bf16* reference,
                                                                  tf_ds_loop_bf16* out, float omega,
                                                                  int32_t RS, int32_t D) {
    __shared__ float pushed[TF_DS_LOOP_MAX_D];
    __shared__ float red[4];
    (void)RS;
    const int64_t row = blockIdx.x;
    const int32_t tid = threadIdx.x;
    const tf_ds_loop_bf16* fr = final + row * D;
    const tf_ds_loop_bf16* rr = reference + row * D;
    tf_ds_loop_bf16* orow = out + row * D;
    float sf = 0.0f, sp = 0.0f;
    for (int32_t k = tid; k < D; k += 128) {
        const float mf = tf_ds_loop_bf16_float(fr[k]);
        const float rf = tf_ds_loop_bf16_float(rr[k]);
        const float p = __fmaf_rn(omega, __fsub_rn(mf, rf), mf);
        pushed[k] = p;
        sf = __fmaf_rn(mf, mf, sf);
        sp = __fmaf_rn(p, p, sp);
    }
    const float fd = (float)D;
    const float rms_f = __fsqrt_rn(__fadd_rn(__fdiv_rn(tf_ds_loop_block_sum128(sf, red), fd), 1e-6f));
    const float rms_p = __fsqrt_rn(__fadd_rn(__fdiv_rn(tf_ds_loop_block_sum128(sp, red), fd), 1e-6f));
    const float scale = __fdiv_rn(rms_f, rms_p);
    for (int32_t k = tid; k < D; k += 128)
        orow[k] = tf_ds_loop_bf16_round(__fmul_rn(pushed[k], scale));
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_loop_reduce_add(const tf_ds_loop_bf16* base,
                                                                         const tf_ds_loop_bf16* delta0,
                                                                         const tf_ds_loop_bf16* delta1,
                                                                         tf_ds_loop_bf16* out, uint64_t count) {
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (uint64_t)gridDim.x * blockDim.x) {
        const float d = __fadd_rn(tf_ds_loop_bf16_float(delta0[i]), tf_ds_loop_bf16_float(delta1[i]));
        const float narrowed = tf_ds_loop_bf16_float(tf_ds_loop_bf16_round(d));
        out[i] = tf_ds_loop_bf16_round(__fadd_rn(tf_ds_loop_bf16_float(base[i]), narrowed));
    }
}