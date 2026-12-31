// The iGPU's waits, flags and fault line on the memory it shares with the card. card/slab.zig has the order rules.
#ifndef TF_DS_CARD_WAIT_H
#define TF_DS_CARD_WAIT_H
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "../../dsv41_card_slab.h"

// As coll.hip's waits: one guard load a block, acquire at system scope, then the block's barrier.
#define CARD_RELAXED(p) __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)

namespace {

constexpr uint32_t FAILED = 1u << 16;

// blocks done of the running launch that raises a flag, + FAILED for each that gave up; zero between launches
__device__ uint32_t tf_ds_card_blocks;

__device__ __forceinline__ const tf_ds_card_slab_desc* card_desc(const uint8_t* slab) {
    return reinterpret_cast<const tf_ds_card_slab_desc*>(slab + TF_DS_CARD_DESC_OFF);
}

__device__ __forceinline__ bool card_faulted(const uint8_t* slab) {
    const tf_ds_card_slab_fault* f = reinterpret_cast<const tf_ds_card_slab_fault*>(slab + TF_DS_CARD_FAULT_OFF);
    return (CARD_RELAXED(&f[0].why) | CARD_RELAXED(&f[1].why) | CARD_RELAXED(&f[2].why) | CARD_RELAXED(&f[3].why)) != 0;
}

// The iGPU's line; its first fault stays. Blocks that give up together may write different ones: the last is read.
__device__ __forceinline__ void card_fault(uint8_t* slab, uint32_t why, uint32_t epoch, uint32_t at, uint32_t group, uint32_t step) {
    tf_ds_card_slab_fault* f = reinterpret_cast<tf_ds_card_slab_fault*>(slab + TF_DS_CARD_FAULT_OFF) + (TF_DS_CARD_BY_IGPU - 1);
    if (CARD_RELAXED(&f->why) != 0) return;
    __hip_atomic_store(&f->epoch, epoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(&f->why, tf_ds_card_fault(why, at, group, step), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// One thread a block: whether the flag reached the epoch before the limit and any fault; if not, the line says so.

// index: the flag's place in its page (a round: the step). often false: for all but one of a launch's many blocks.
__device__ __forceinline__ bool card_wait(uint8_t* slab, uint32_t epoch, uint32_t off, uint32_t at, uint32_t group, uint32_t step, uint32_t index, bool often) {
    const uint32_t* flag = reinterpret_cast<const uint32_t*>(slab + tf_ds_card_flag_at(off, group, index));
    if (card_faulted(slab)) {
        if (!tf_ds_card_reached(CARD_RELAXED(flag), epoch)) card_fault(slab, TF_DS_CARD_WHY_STOPPED, epoch, at, group, step);
        return false;
    }
    const uint64_t ticks = CARD_RELAXED(&reinterpret_cast<const tf_ds_card_slab_head*>(slab)->wait_ns) / 10;
    const uint64_t start = wall_clock64();
    for (uint32_t n = 1;; ++n) {
        if (tf_ds_card_reached(__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM), epoch)) return true;
        if (n % 16 == 0 && card_faulted(slab)) {
            card_fault(slab, TF_DS_CARD_WHY_STOPPED, epoch, at, group, step);
            return false;
        }
        if (wall_clock64() - start >= ticks) {
            card_fault(slab, TF_DS_CARD_WHY_TIMEOUT, epoch, at, group, step);
            return false;
        }
        if (often) __builtin_amdgcn_s_sleep(1);
        else __builtin_amdgcn_s_sleep(64);
    }
}

__device__ __forceinline__ bool card_wait(uint8_t* slab, uint32_t epoch, uint32_t off, uint32_t at, uint32_t group, uint32_t layer) {
    return card_wait(slab, epoch, off, at, group, layer, layer, true);
}

// Every block, all threads, after its last use of the slab: the last block raises the flag, unless one gave up.
__device__ __forceinline__ void card_raise(uint8_t* slab, uint32_t off, uint32_t group, uint32_t layer, uint32_t epoch, bool ok) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x != 0) return;
    const uint32_t add = ok ? 1u : 1u + FAILED;
    const uint32_t n = __hip_atomic_fetch_add(&tf_ds_card_blocks, add, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + add;
    if (n % FAILED != gridDim.x) return;
    __hip_atomic_store(&tf_ds_card_blocks, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (n >= FAILED) return;
    __hip_atomic_store(reinterpret_cast<uint32_t*>(slab + tf_ds_card_flag_at(off, group, layer)), epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

}  // namespace
#endif
