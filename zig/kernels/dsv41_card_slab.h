// The card's shared host memory (the slab): offsets, flags, fault codes, the round descriptor. Plain C.
#ifndef TF_DS_CARD_SLAB_H
#define TF_DS_CARD_SLAB_H
#include <stddef.h>
#include <stdint.h>

#define TF_DS_CARD_SLAB_MAGIC 0x42534344u // "DCSB"
#define TF_DS_CARD_SLAB_VERSION 1u

// shapes
#define TF_DS_CARD_ROWS 16      // rows a round at most (ROUND_ROWS)
#define TF_DS_CARD_GROUPS 2     // row groups a round
#define TF_DS_CARD_GROUP_ROWS 8 // rows a group at most
#define TF_DS_CARD_LAYERS 40
#define TF_DS_CARD_MAX_STEPS 52 // stock 40, the loop schedule 52 (prelude 24 + core 12 x2 + coda 4)
#define TF_DS_CARD_D 5120
#define TF_DS_CARD_SLOTS 6 // routed experts a row: pick and wts are [R, 6], without the shared expert
#define TF_DS_CARD_TAPS 3
#define TF_DS_CARD_ENGRAM_LAYERS 2
#define TF_DS_CARD_ENGRAM_K 6144 // both ranks' columns: rank 0's 3072, then rank 1's
#define TF_DS_CARD_VOCAB 129280
#define TF_DS_CARD_CAND_STRIDE 528

// pages written once or rarely
#define TF_DS_CARD_HEAD_OFF 0x0
#define TF_DS_CARD_FAULT_OFF 0x1000 // four lines of 64 B, one a writer (TF_DS_CARD_BY_* - 1)
#define TF_DS_CARD_DESC_OFF 0x2000

// flags: u32 at OFF + group * 4096 + index * 64; the value is the round's epoch
#define TF_DS_CARD_FLAG_GROUP 4096
#define TF_DS_CARD_FLAG_STEP 64
#define TF_DS_CARD_PUB_OFF 0x3000    // [group][step]  x, pick, wts are there
#define TF_DS_CARD_RET_OFF 0x5000    // [group][step]  sum is there
#define TF_DS_CARD_R1_OFF 0x7000     // [group][step]  part 1 is there
#define TF_DS_CARD_TAPSF_OFF 0x9000  // [group][0]      the group's taps are there
#define TF_DS_CARD_HEADF_OFF 0xB000  // [group][0]      the group's head output is there
#define TF_DS_CARD_ENGRAMF_OFF 0xD000 // [0][j]         Engram layer j's rows (all groups') are there

// data by group: OFF + group * STEP; row r is the group's row
#define TF_DS_CARD_X_OFF 0x10000 // bf16 [R, 5120]
#define TF_DS_CARD_PICK_OFF 0x24000 // int32 [R, 6]
#define TF_DS_CARD_WTS_OFF 0x24100  // fp32 [R, 6]
#define TF_DS_CARD_X_STEP 0x15000   // of x, pick and wts
#define TF_DS_CARD_P0_OFF 0x40000   // fp32 [R, 5120]  rank 0's routed partial (checks only)
#define TF_DS_CARD_P1_OFF 0x90000   // fp32 [R, 5120]  rank 1's
#define TF_DS_CARD_SUM_OFF 0xE0000  // fp32 [R, 5120]  rank 0's + rank 1's
#define TF_DS_CARD_P_STEP 0x28000

// data by round: row r is the round's row (a group's rows start at desc.start[g])
#define TF_DS_CARD_EMB_OFF 0x130000    // bf16 [16, 5120]
#define TF_DS_CARD_ENGRAM_OFF 0x158000 // bf16 [2][16, 6144]
#define TF_DS_CARD_ENGRAM_STEP 0x30000
#define TF_DS_CARD_TAPS_OFF 0x1B8000   // bf16 [16, 3, 5120]
#define TF_DS_CARD_TOK_OFF 0x230000    // u32 [16]
#define TF_DS_CARD_CAND_OFF 0x231000   // [16] rows of 528 B, token ids of the whole vocabulary
#define TF_DS_CARD_LOGITS_OFF 0x240000 // fp32 [16, 129280]

// the state's staging: two buffers, filled and drained by host-ordered copies (no flags)
#define TF_DS_CARD_STATE_OFF 0xA30000
#define TF_DS_CARD_STATE_STEP 0x1000000
#define TF_DS_CARD_STATE_BUFS 2
#define TF_DS_CARD_SLAB_BYTES 0x2A30000

// who gave up (a fault line's index + 1)
#define TF_DS_CARD_BY_HOST 1
#define TF_DS_CARD_BY_IGPU 2
#define TF_DS_CARD_BY_CARD 3
#define TF_DS_CARD_BY_LINK 4
// why
#define TF_DS_CARD_WHY_TIMEOUT 1
#define TF_DS_CARD_WHY_DRIVER 2
#define TF_DS_CARD_WHY_PEER 3
#define TF_DS_CARD_WHY_MISMATCH 4
#define TF_DS_CARD_WHY_DATA 5
#define TF_DS_CARD_WHY_CLOSED 6
#define TF_DS_CARD_WHY_STOPPED 7 // a wait ended by another writer's fault: `at` is the flag it had not got
// at what: the flag waited for
#define TF_DS_CARD_AT_NONE 0
#define TF_DS_CARD_AT_PUB 1
#define TF_DS_CARD_AT_RET 2
#define TF_DS_CARD_AT_R1 3
#define TF_DS_CARD_AT_TAPS 4
#define TF_DS_CARD_AT_HEAD 5
#define TF_DS_CARD_AT_ENGRAM 6
#define TF_DS_CARD_AT_STATE 7

#if defined(__CUDACC__) || defined(__HIPCC__)
#define TF_DS_CARD_SLAB_FN static inline __attribute__((unused)) __host__ __device__
#else
#define TF_DS_CARD_SLAB_FN static inline
#endif

// a fault word: never 0
TF_DS_CARD_SLAB_FN uint32_t tf_ds_card_fault(uint32_t why, uint32_t at, uint32_t group, uint32_t step) {
    return why | at << 8 | group << 16 | step << 24;
}
// whether a flag holds epoch `want` or a later one, across the wrap
TF_DS_CARD_SLAB_FN int tf_ds_card_reached(uint32_t flag, uint32_t want) { return (int32_t)(flag - want) >= 0; }
TF_DS_CARD_SLAB_FN uint64_t tf_ds_card_flag_at(uint32_t off, uint32_t group, uint32_t index) {
    return (uint64_t)off + (uint64_t)group * TF_DS_CARD_FLAG_GROUP + (uint64_t)index * TF_DS_CARD_FLAG_STEP;
}

// TF_DS_CARD_HEAD_OFF, written once by the host before either driver's kernels run
typedef struct {
    uint32_t magic, version;
    uint64_t bytes;
    uint64_t wait_ns; // the limit of every wait, in ns (HIP's wall_clock64 ticks are 10 ns)
    uint32_t rank, pad0;
} tf_ds_card_slab_head;

// TF_DS_CARD_FAULT_OFF + 64 * (by - 1): epoch first, then why (release); a writer's first fault stays
typedef struct {
    uint32_t why; // 0, or tf_ds_card_fault()
    uint32_t epoch;
    uint32_t pad[14];
} tf_ds_card_slab_fault;

// TF_DS_CARD_DESC_OFF: the round, written by each rank's host while no earlier round runs; epoch last (release)
typedef struct {
    uint32_t epoch;
    uint32_t rows, groups;
    uint32_t start[TF_DS_CARD_GROUPS], count[TF_DS_CARD_GROUPS]; // a group's rows: start .. start + count - 1
    uint32_t head;    // 0 the full logits, 1 the greedy tokens, 3 the candidates (round.HeadMode)
    uint32_t want;    // candidates a row (head 3), else 0
    uint32_t taps;    // 1: the drafter's taps are wanted
    uint32_t engram;  // Engram layers whose rows the host lands: 2, or 0 (a test without them)
    uint32_t streams; // windows in the round
    uint32_t bucket;  // positions the index scores, of ratio 1 (round.bucketFor)
    uint32_t steps;   // the schedule length: TF_DS_CARD_LAYERS (stock) or TF_DS_CARD_MAX_STEPS (loop)
    uint32_t loop;    // 0: the stock schedule; 1: the loop schedule (core twice)
    uint32_t pad0[1];
    int64_t id[TF_DS_CARD_ROWS], pos[TF_DS_CARD_ROWS]; // a row's token and its position in its stream
    int64_t slot[TF_DS_CARD_ROWS];                     // its stream's ring and raw stores
    int64_t base[TF_DS_CARD_ROWS], end[TF_DS_CARD_ROWS]; // its stream's extent in the pool, positions
} tf_ds_card_slab_desc;

#if defined(__cplusplus)
static_assert(sizeof(tf_ds_card_slab_head) == 32 && sizeof(tf_ds_card_slab_fault) == 64, "slab head");
static_assert(sizeof(tf_ds_card_slab_desc) == 704 && offsetof(tf_ds_card_slab_desc, id) == 64, "slab desc");
#endif
#endif
