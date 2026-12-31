// A prompt part's EXL3 linears on the card: trellis words decoded and multiplied in one kernel, no weight stored.

// A block makes 128 rows x 128 columns: a warp 64 x 32, its sums in registers over all of K, in tiles of 16 in order.

// The rows and words of the next k tiles come through a cp.async ring; a warp decodes into the operand's layout.

// The epilogue is the decode kernels': fp32 butterflies. A row's bits depend on neither M nor its place in a tile.

#include "fill.h"
#include "dense.cuh"

namespace {
using namespace tf_ds_card_dense;
constexpr int NT = TF_DS_CARD_FILL_BLOCK, MB = TF_DS_CARD_FILL_GEMM_RB;

// four 8 x 8 matrices of 16-bit values, each 128 contiguous bytes: lane 8 m + r names row r of matrix m
TF_FI void ldm(uint32_t (&d)[4], uint32_t p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(p) : "memory");
}

template <int K2>
TF_FI void fill_gemm(const tf_ds_exl3_gargs& args) {
    constexpr int TW = 4 * K2, WB = 8 * TW * 4, AB = MB * 32, SLOT = AB + WB, RING = 4;   // words a tile, bytes a k tile: W, A, both
    constexpr int SM = RING * SLOT > 64 * 128 * 4 ? RING * SLOT : 64 * 128 * 4;
    __shared__ __align__(128) unsigned char sm[SM];

    const int task = blockIdx.x;
    int li = 0;
#pragma unroll
    for (int q = 1; q < TF_DS_EXL3_GMAX; ++q)
        if (q < args.n && task >= args.l[q].first) li = q;
    const tf_ds_exl3_glayer& L = args.l[li];
    const int M = args.M, mt = (M + MB - 1) / MB, b = task - L.first;
    const int nb = b / mt, r0 = b % mt * MB, col0 = nb * 128;   // (the rows' tiles of a column block run side by side: one read of its words)
    if (nb >= L.N >> 7) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wi = warp >> 2, wj = warp & 3, g = lane >> 2, t4 = lane & 3;
    const int steps = L.K >> 4;
    const int64_t word_step = L.stride_k * 4;
    // staging: thread t brings row t / 2, half t % 2 of a k tile's rows, and 16 bytes of its words
    const int ar = tid >> 1, ah = tid & 1;
    const char* ap = (const char*)((const uint16_t*)L.xh + (size_t)min(r0 + ar, M - 1) * L.ldx + 8 * ah);
    const char* wp = (const char*)((const uint32_t*)L.T + nb * L.stride_nb + tid * 4);
    const bool words = tid * 16 < WB;
    const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm);
    const uint32_t a_to = base + (ar >> 4) * 512 + (ah * 2 + ((ar >> 3) & 1)) * 128 + (ar & 7) * 16, w_to = base + AB + tid * 16;
    const uint32_t a_at = base + wi * 4 * 512 + (lane >> 3) * 128 + (lane & 7) * 16;
    const LaneWords lw = lane_words<K2>(lane);
    const uint32_t w_at = base + AB + wj * 2 * TW * 4;
    const auto fetch = [&](int j) {
        const uint32_t s = (uint32_t)(j & (RING - 1)) * SLOT;
        if (j < steps) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(a_to + s), "l"(ap) : "memory");
            if (words) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(w_to + s), "l"(wp) : "memory");
        }
        ap += 32;
        wp += word_step;
        asm volatile("cp.async.commit_group;");
    };
#pragma unroll
    for (int j = 0; j < RING - 1; ++j) fetch(j);
    float acc[4][2][2][4] = {};   // [16 rows][weight tile][8 columns]
#pragma unroll 1
    for (int j = 0; j < steps; ++j) {
        asm volatile("cp.async.wait_group %0;" :: "n"(RING - 2) : "memory");
        __syncthreads();   // tile j is there; every warp is done with tile j - 1, whose slot the next one takes
        fetch(j + RING - 1);
        const uint32_t s = (uint32_t)(j & (RING - 1)) * SLOT;
        uint32_t w[2][4], a[4];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const uint32_t at = w_at + s + t * TW * 4;
            uint32_t v[8];
            lane_states<K2>(lds(at + lw.w0 * 4), lds(at + lw.w1 * 4), lds(at + lw.w2 * 4), lw, v);
#pragma unroll
            for (int q = 0; q < 4; ++q) w[t][q] = decode2(v[2 * q], v[2 * q + 1]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ldm(a, a_at + s + i * 512);
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                mma16816(acc[i][t][0], a, w[t]);
                mma16816(acc[i][t][1], a, w[t] + 2);
            }
        }
    }
    __syncthreads();
    // the epilogue, 64 rows at a time (128 x 128 sums do not fit): 16-row groups 2 p and 2 p + 1 of both halves
    float* red = reinterpret_cast<float*>(sm);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float (&v)[4] = acc[2 * p + i][t][h];
                    float* to = red + (wi * 32 + i * 16 + g) * 128 + wj * 32 + t * 16 + h * 8 + 2 * t4;
                    *reinterpret_cast<float2*>(to) = make_float2(v[0], v[1]);
                    *reinterpret_cast<float2*>(to + 8 * 128) = make_float2(v[2], v[3]);
                }
        __syncthreads();
        for (int lr = warp; lr < 64; lr += 8) {
            const int row = r0 + (lr >> 5) * 64 + p * 32 + (lr & 31);
            if (row >= M) continue;
            const float4 u = *reinterpret_cast<const float4*>(red + lr * 128 + 4 * lane);
            float v[4] = {u.x, u.y, u.z, u.w};
            finish(L, v, lane, row, col0);
        }
        __syncthreads();
    }
}
}  // namespace

#define TF_DS_CARD_FILL_GEMM(K2)                                                                                      \
    extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_fill_gemm_k##K2(const __grid_constant__ tf_ds_exl3_gargs args) { \
        fill_gemm<K2>(args);                                                                                          \
    }
TF_DS_CARD_FILL_GEMM(8)
TF_DS_CARD_FILL_GEMM(10)
TF_DS_CARD_FILL_GEMM(12)
TF_DS_CARD_FILL_GEMM(16)

// A warp a (row, 128 columns), 48 of them a row
extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_fill_engram_rot(const __grid_constant__ tf_ds_card_fill_engram_rot_args a) {
    const int row = blockIdx.x / 6, c = blockIdx.x % 6 * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, at = c * 128 + 4 * lane;
    const int rank = c / 24;
    float v[4], s[4];
    load4(a.x[rank], BF16, (size_t)row * 3072 + c % 24 * 128 + 4 * lane, v);
    load4(a.suh, F16, at, s);
    rot128_in(v, s, lane);
    store4(a.xh, F16, (size_t)row * 6144 + at, v);
}
