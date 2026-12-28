# Tuning the two boxes

What we changed on two Ryzen AI Max+ 395 boxes linked by two USB4 cables, and what each change measured. This page covers
the settings we have measured. [serve.conf](../tools/dsv41-hip/serve.conf) explains every setting beside its key.

## The link

- **Two cables, two jobs.** `thunderbolt0` carries the engine's control and per-token traffic, and `thunderbolt1` the
  bulk copies and the stripe. With bulk copies on the per-token cable, a reply's p95 step time rose to 41–165 ms, with
  one at 2.4 s.
- **MTU 1500, not the 65520 maximum.** On thunderbolt_net the big MTU lost packets under bulk load:

  | MTU | One-way bulk | Packets missed |
  |---:|---:|---:|
  | 65520 | 28.0 Gb/s | 4.7% |
  | 9000 | 30.9 Gb/s | 0.22% |
  | 1500 | 31.0 Gb/s | 0.04% |

  At MTU 1500 a striped 2,048-row prompt chunk went from 942 ms to 512 ms, and DwarfStar's prompt reading rose 13%
  (from 264 and 255 tok/s to 292 and 296 at 8,159 tokens). Set it on both boxes' network profiles so it survives a
  reboot.
- **A fast link can still lose packets.** With AMD's host-to-host setting on, a pair of Minisforum MS-S1 MAXes (Linux
  7.2.7, MTU 1500) lost 582–975 of every million packets with both cables busy both ways. `thunderbolt_net` uses rings of
  256 frames. With 1,024 these counts stayed at 0 in seven 6-second runs (one of them limited to 22 Gb/s), and a cable
  carried 22.7 Gb/s each way on average instead of 18.3. With the small ring at 16 Gb/s a cable nothing was
  lost either, so a slower link has no use for this. To see whether you lose packets, compare the counts before and
  after some traffic, on both boxes:

  ```bash
  grep . /sys/class/net/thunderbolt*/statistics/rx_{missed,length}_errors
  ```

  The size is fixed in the driver. [tbnet-ring](https://github.com/dturini12/tbnet-ring) has the one-line patch
  and scripts to build, install and undo it. It is optional and tested only on that pair, and you build it again after
  every kernel update. What it does to StrixFold's own speed isn't measured.
- **Split the traffic over both cables.** A second proxy thread and a 16 KiB stripe (`COLL_PROXY_STRIPE_KIB=16`) gave
  one chat +6.6% and four chats +8.9%, with identical output.
- **Both directions share the bandwidth.** Expect about 44.5 Gb/s in total, both directions together, not twice the
  one-way number.
- **One cable costs more than its bandwidth.** On a pair of Bosgame M5s, one cable (`TP_STRIPE` empty,
  `COLL_PROXY_STRIPE_KIB=0`) lost 6–7% decode and 14–16% prompt reading against two. Each cable gets its own proxy thread,
  and one thread moves about 1.6 GB/s.
- **Link speed barely matters.** Raising the M5 pair's links from 19 to 51 Gb/s (Gen 2 to Gen 3 plus AMD's host-to-host
  setting) gave +1–2% decode and +6% prompt reading. Decode is limited by latency on small exchanges, not bandwidth.
  Details: [BOSGAME-M5.md](BOSGAME-M5.md#the-usb4-links).
- **RDMA over USB4 hasn't beaten TCP.** On a pair of Minisforum MS-S1 MAXes, HIM0413 ran the whole pair over USB4 RDMA
  (`thunderbolt_ibverbs`, neuhaus/donnerkeule) in eight configurations
  ([#83](https://github.com/Shoestring-dev/StrixFold/issues/83)). TCP with the two-cable stripe stayed ahead on decode
  (code 63.8 against 57.3–58.1 tok/s); AMD's host-to-host setting brought RDMA's prompt reading level with TCP (1,420
  against 1,418 tok/s) but not its decode. RDMA over a network card is another matter: see
  [COMMUNITY-RESULTS.md](COMMUNITY-RESULTS.md).
- **A decode round sends 8 bytes a greedy row and at most 528 bytes a sampled row, not the head's logits.** By
  default (`HEAD_ARGMAX` empty or 1) each rank works from its own vocabulary half. A greedy row's half argmax is
  all-gathered as one (value, id) pair (8 bytes) and the ranks merge it with the same comparison `argmaxRows` makes
  over `[rank 0 half | rank 1 half]` (larger value, lower id on a tie, a NaN never larger, 0 when the row's first
  value is NaN). A sampled row with `top_k > 0` sends each half's top `top_k + 8` candidates (at most 64), a fixed
  528-byte row (a NaN flag, 64 (value, local id) pairs, padding); the host merges the two lists with the sampler's
  `before` order (larger value, lower global id) and feeds `sampleRow` exactly the candidates it would have taken from
  the full row. A round that mixes greedy and sampled streams sends the widest row's candidate count for every row;
  a greedy row uses its first candidate (the same token the 8-byte path gives). The head GEMM and every logit are
  unchanged: where the round used to all-gather R × 64,640 fp32 (258 KiB a rank at one row, 1.5 MiB at six, 4.1 MiB
  at sixteen), it now sends R × 8 bytes for greedy rows or R × 528 bytes for sampled rows.

  The full gather stays for: `temperature <= 0` rows with no sampled row in the round (the 8-byte argmax path),
  `top_k == 0` (the nucleus path, which `sampleRow` refuses), `top_k + 8 > 64` (the sampler's `TooManyCandidates`),
  grammar/constrained rows, probes (the layer harness), `LOGITS_SHA`/`ROUND_LOGITS_SHA`, and `TRACE_ROUNDS >= 2`.
  Today's sampler lets a NaN among a row's first `top_k + 8` values contaminate its candidate list; when rank 0's half
  holds such a NaN the round runs the full gather instead, so even that behavior is unchanged. `HEAD_ARGMAX=0` is the
  old full path. `HEAD_ARGMAX=check` runs both paths on every row and fails the round, with a log line naming the row
  and the differing token or candidate, if the halves' merge (greedy) or the candidate draw and set (sampled) differs
  from the full logits — the way to prove the paths exact on speed runs, since the SHA gates themselves force the full
  gather. It changes the handshake's plan text (`head_argmax=0|check`), so the two ranks must agree and sf-disk keeps
  the paths' caches apart. `tools/dsv41-hip/bench_sample.py` sends fixed-seed sampled requests (temperature 0.6,
  top_k 40) and can compare a server's replies byte for byte with a full-path or check-mode server while reporting
  tok/s.

## TCP retransmits

The engine's small per-token messages need a short retransmit floor, so a lost packet doesn't stall a reply. With the
same short floor (the kernel's `TCP_RTO_MIN_US` socket option at 8000) on a socket carrying 42 MB prompt exchanges,
three of five 8K prompt reads stalled: the receiver ended 3–7 MB short and hit its deadline. The fix is a short floor for
the small messages (`COLL_RTO_MIN_US=8000`) and a 200 ms floor during bulk phases.

## When a pair exits with `Timeout`

Two deadlines end a pair with the same `Timeout`, so the error alone doesn't say which one fired:

- `COLL_PROGRESS_MS` (2 s): an exchange whose bytes stopped moving.
- `COLL_GPU_WAIT_S` (10 s): a GPU wait inside a collective, such as the device waiting for a free slot or for the
  peer's block.

The rank log says which. Every wait or exchange longer than `COLL_GPU_WARN_S` (2 s by default) logs one line as it
ends, with the rank, the site, the bytes and how it ended. With no such line before the exit, it was the progress
deadline.

One report ([#98](https://github.com/Shoestring-dev/StrixFold/issues/98)) traced a `Timeout` deep into a 125K-token
prompt to a badly seated cable: one cable ran about 5% behind the other, and both warnings named it. Reseating both
ends fixed it, and 20 trials of 199K-token prompts then passed. In the same test, MTU 9000 cost 4–6 times as many
missed frames as 1500 but didn't end a pair on its own. `first_light.sh` now warns at start-up when a USB4 interface's
MTU isn't 1500.

## Power

The boxes serve at the default balanced power setting. The CPU's performance setting is faster: DwarfStar went from
13.3 to 14.7 tok/s. It costs more power, so it is off by default here.

- **Cool a Bosgame M5 before you give it more power.** Its stock fan curve lets the GPU sit at 84–88 °C at 85 W. With
  the fans driven harder (the EC's duty override), the same load gave 4% more output at 64–70 °C. Its performance mode
  with the stock fans was 9% slower, at 95–100 °C; with the faster fans a GPU still held 95 °C for 30 s within 91 s.
  Details: [BOSGAME-M5.md](BOSGAME-M5.md#cooling).

## Several chats

With drafting on, identical prompts decode in lockstep, and leftover drafts break that. Turning drafting off from six
chats at once (`DRAFT_BYPASS_AT=6`) raised eight chats from 97.8 to 108 tok/s, with the output unchanged.

A long new prompt beside chats that are answering is read in slices (`FILL_SLICE_MS`, 1,000 by default), with a round
for the others between slices. Beside three answering chats, a 100K prompt left them waiting at most 2 s at a time,
against 71 s when read whole, and itself took 76 s instead of 72. A shorter slice gives the others more rounds, down to
one chunk a slice (where 500 and 1,000 already are); 2,000 reads a little faster and makes them wait up to 3 s. 0 reads
every prompt whole.

`FILL_ROUNDS` sets how many of those rounds run between two slices; 1, the default, is a round a slice. A round is tens
of milliseconds beside a slice's 1,000, so at 1 the others move a little during a read and at 8 they keep most of their
speed, at the cost of the read's first token coming later by about that many rounds a slice (the read itself ends up
slightly slower too, since the pair does more work beside it). The prompt still reads its next slice after at most that
many rounds, so a long read always ends.

A request that arrives while such a prompt is being read waits for the whole read, minutes for a very long one.
`FILL_CUT_IN=4096` lets a waiting request with at most that many tokens to read, without images, go first: between two
slices its prompt is read whole and it starts answering, then the long read goes on. The tokens to read are the prompt
past the longest state the prompt cache resumes for it, so an agent's next turn on a long kept history counts only its
new tail; a turn whose state went stale, or is lost when its pass is placed, waits for the long read instead. One
request cuts in per round between two slices (one per slice while `FILL_ROUNDS` is 1), so the long read never stops, and
it needs a free stream slot and room in the pool like any request. The others wait for the short prompt's read on top of
the slice, so keep the size small. With it set, a long prompt is read in slices even when nothing else is answering, so
that a request can cut in. It is off by default and needs `FILL_SLICE_MS` above 0.

## Prompt reading and the drive

Prompt reading also reads each token's Engram rows from the tables on the drive, two 4 KiB page reads a row unless the
page cache has them, so a drive whose random reads slow down, or a box with little page cache left, makes it swing.
`ENGRAM_ROW_CACHE_MIB=512` keeps rows in memory dense (264 bytes a row against a page), so a text read again (a second
question on a long document, a turn whose kept state went) skips the drive: on a pair with DRAM-less drives a 25K
re-read took 14.0 s with it against 23.6 s without, the same logits either way. It costs that much host memory on each
rank and does little for a text read for the first time. Empty or 0: off.

## Pictures

Five settings for requests with images, all off by default; each leaves the output unchanged.

**Don't set `IMAGE_ROWS_CACHE_MIB` and `IMAGE_ROWS_BUDGET_MIB` together for now.** With both on, a request whose pictures
are partly in the cache can reserve memory ahead of an earlier one, and then neither goes on until a client gives up
([#136](https://github.com/Shoestring-dev/StrixFold/issues/136)). Either one alone can't stall this way.

- `FILL_IMAGES=1` reads a prompt with pictures in `FILL_SLICE_MS` slices like a text prompt, so the chats that are
  answering keep getting rounds while it is read, and a short request (`FILL_CUT_IN`) may cut in on it. Off, such a
  prompt is read whole and the others wait for it. It needs `FILL_SLICE_MS` above 0.
- `TOWER_SLICE_MS=200` lets the vision tower run only between the answering chats' rounds, about that long each
  time, instead of beside them: a round then waits for at most one tower block, not a whole picture (3-4 s). A
  picture takes a little longer to encode while others answer; with nothing answering the tower runs free.
- `IMAGE_ROWS_CACHE_MIB=64` keeps the tower's output for recent pictures in rank 0's RAM (about 10.5 MiB a
  full-size picture), so a turn that repeats a picture does not run the tower for it again.
- `IMAGE_ROWS_BUDGET_MIB=1280` bounds the tower output that rank 0's encoder holds for requests: an encode that would
  pass it waits, holding no memory, until earlier requests' rows are freed (one request alone, or one a prompt pass
  waits for, always runs). It bounds host memory when several screenshot-heavy requests arrive at once.
- `IMAGE_MEMO=65536` makes the server remember each picture's preparation by its bytes, and prepare a picture's
  payload only when the tower encodes it, which saves time and host memory on long screenshot histories.

## The loop adapter (depth 2)

`LOOP_DEPTH` unset or `1` runs the stock depth-1 path: no adapter files are read, no `loop=...` token is added to
the handshake plan text, and outputs are bit-exact with `main` for identical batch composition. Note that the binary
bumps `frame_protocol` from `9` to `10` (so mixed-version pairs refuse at start) and domain-separates sf-disk prompt
keys (`"stock"` vs `"loop"`) from pre-upgrade untagged keys so stale states are never cross-resumed.

`LOOP_DEPTH=2` is an opt-in R5-A recurrent-depth path (prefill and decode) and is **not bit-exact with `main` or
depth 1** — logits and replies differ. It requires `LOOP_ADAPTER=<absolute path>` (or `$HOME/...`) or `LOOP_ZERO=1`
for the zero-entry schedule. Both ranks must agree on all loop and LoRA precision settings (enforced in the rank
handshake) and run a two-rank pair. `serve.conf` uses short keys (`LOOP_DEPTH`, `LOOP_ADAPTER`, `LOOP_ZERO`,
`LOOP_CD_OMEGA`, `LOOP_MODE`, `LORA_FP32`, `LORA_DECODE_BF16`) and `serve_lib.sh` exports them to the engine as
`TF_DS_LOOP_DEPTH`, `TF_DS_LOOP_ADAPTER`, `TF_DS_LOOP_ZERO`, `TF_DS_LOOP_CD_OMEGA`, `TF_DS_LOOP_MODE` (rank 0 only,
lowercased, propagated per frame), `TF_DS_LORA_FP32`, and `TF_DS_LORA_DECODE_BF16`. The engine treats `TF_DS_LOOP_*`
as primary and retains `LOOP_*` / `DSV41_LOOP_*` as fallback aliases.

- `LOOP_MODE` (rank 0, propagated per frame; not in `planSuffix`) chooses the per-request policy: empty/always runs
  every request at depth 2, `off` never does, `think` loops only while a thinking request's think block is open and
  effort is not `none`/`minimal`/`low`/`medium`, `effort_think` loops that only at `high`/`xhigh`/`max` effort, and
  `auto`/`effort` choose always/off from thinking and effort. Under `LOOP_MODE=think` on a depth-2 model,
  non-looped requests do not write to sf-disk and mixed-mode replies that closed `</think>` are not written into
  shared reply states.
- `LOOP_CD_OMEGA` (any finite float32; `0` = off, `0.3` in the reference, `0.15` in the measured runs below) enables
  LoopCD-Hidden against the previous pass at depth 2; any nonzero value is refused at depth 1.
- `LORA_FP32=1` (`TF_DS_LORA_FP32=1`, handshake-verified) keeps the fp32 loop kernels (the reference arithmetic).
  Empty/0 is the hybrid (not bit-exact with fp32): prompt chunks of at least 64 rows use fused BF16 hipBLAS GEMMs
  and decode windows use fp32 loop kernels, measured 6-8% faster there on gfx1151.
- `LORA_DECODE_BF16=1` (`TF_DS_LORA_DECODE_BF16=1`, handshake-verified) selects the engine's `bf16_t` decode LoRA
  kernels on both ranks (opt-in, not bit-exact with fp32); refused at depth 1 and forwarded to both ranks at depth 2.

Measured paired evidence (cold caches, fixed sampling across arms, `GRAPHS=1`, `DRAFTS=1`, `LOOP_MODE=think`,
`LOOP_CD_OMEGA=0.15`; `stock` = upstream `fb3b84f3` + `allow_scratch` build `80c2a3cc`; `d2` runs span `e1db9ac8`
for greedy GSM8K/Agentic19, `7c1e7245` for Hard20 s42 + speed turns, and `c78cb65c` for Hard20 s43/s44 + 3-seed
GSM8K-300). Multi-seed pass/token/wall CIs use task-clustered 95% bootstrap (10,000 resamples over tasks); single-run
pass-rate CIs use Newcombe hybrid-score paired 95% CIs with exact two-sided McNemar `p` and one-sided 95%
Clopper-Pearson non-inferiority bounds against a 5 pp gate:

**Multi-seed sampled public benchmarks (`seeds 42, 43, 44`, `T=1.0`, `top_p=1.0`, `top_k=56`, `effort=high`, `c=4`):**

| Benchmark (trials) | `stock` | `d2` | Pass Δ (95% CI, McNemar p, gate) | Tokens (95% CI) | Mean wall / task (Δ s, % 95% CI) | Cap hits |
|---|---:|---:|---|---|---|---|
| GSM8K-300 (300×3 = 900) | 880/900 (97.8%) | 882/900 (98.0%) | +0.22pp [−0.56, +1.11], p=0.80 (NI ≤ 1.46pp) | −24.3% [−29.9%, −18.4%] (reason −35.0%) | 14.69 s -> 15.85 s (+1.16 s, +7.9% [−0.6%, +17.0%]) | 2 -> 0 |
| Hard20 / LCB v6 (20×3 = 60) | 52/60 (86.7%) | 51/60 (85.0%) | −1.67pp [−10.0, +6.67], p=1.00 (inconclusive) | −31.0% [−43.3%, −16.3%] | 272.4 s -> 251.9 s (−20.5 s, −7.5% [−22.7%, +9.9%]) | 2 -> 0 |

**Deterministic greedy benchmarks (`T=0`, single run):**

| Benchmark (`n`, `c`) | `stock` | `d1` | `d2` | Pass Δ (`stock->d2`, Newcombe 95% CI, McNemar p, gate) | Tokens | Mean wall / task (Δ s) |
|---|---:|---:|---:|---|---|---|
| GSM8K-300 (`n=300`, `c=1`) | 291/300 | 291/300 | 295/300 | +1.33pp [−0.14, +3.34], p=0.125 (NI ≤ 0.99pp, ns) | −13.1% | 4.34 s -> 4.68 s (+0.34 s, +7.8%) |
| Agentic19 (`n=19`, `c=16`) | 14/19 | 13/19 | 17/19 | +15.8pp [−7.32, +38.15], p=0.375 (inconclusive) | −55.5% | 2,536 s -> 1,484 s (−1,052 s, −41.5%) |
| GSM8K-100 slice (`n=100`⊂300, `c=1`) | 100/100 · 98/100 | 100/100 · 98/100 | 100/100 · 98/100 | 0pp, p=1.00 (subset of GSM8K-300; non-think · think) | 0% · −12.9% | — |

Key tradeoffs and caveats:
- **Per-token decode vs task wall time:** depth-2 runs two passes through the core layers while thinking, cutting
  per-token thinking decode rate (−24.4% on `math_think`, −15.1% on `code_think` below). On short GSM8K chains, the
  per-token cost outweighs the token reduction (+0.34 s greedy, +1.16 s sampled `c=4`, CI includes 0). On longer
  coding and multi-turn tasks, shorter reasoning chains offset the slower decode: Hard20 saves −20.5 s/task mean
  (pooled `p95` 717.2 s -> 685.6 s, `max` 1,135 s -> 933 s; note Hard20 wall ratio CI `[0.773, 1.099]` includes 1.0
  and seed-44 linear `p95` rose 523.6 s -> 822.6 s even as seed-44 `max` fell 1,023 s -> 842 s), and Agentic19
  saves −1,052 s/task (`sum(task wall_s)` 48,183 s -> 28,202 s at `c=16`, `p95` 3,722 s -> 2,402 s) while raising
  `finished_cleanly` from `9/19` to `16/19`.
- **Quality gate:** GSM8K-300 passes the 5 pp non-inferiority gate in both 3-seed sampled (`9W/7L`, NI ≤ 1.46 pp)
  and greedy (`4W/0L`, NI ≤ 0.99 pp, not statistically significant). Hard20 (`2W/3L`, `p=1.0`, CI `[−10.0, +6.67]`)
  and Agentic19 (`4W/1L`, `p=0.375`, CI `[−7.32, +38.15]`) are **inconclusive** under the 5 pp gate due to sample
  size; neither establishes superiority nor rules out a >5 pp swing.
- **Depth-1 parity:** the correctness gate passed 8/8 (prompt rows 63/64/65/127/128/2048, depth-2 non-thinking
  equality with depth 1, drafts on/off, fresh/resumed, thinking, concurrent, tool calls, cross-mode sf-disk cache).
  On sequential greedy GSM8K-300 (`300/300`) and seed-42 Hard20 (`18/20`, `6557.25` tok), `d1` matches `stock`; on
  concurrent `c=16` Agentic19, batch-composition float order causes a 1-task difference between `stock` and `d1`,
  so `d1` is not a substitute for an upstream baseline under concurrency.

Alternating turn-based speed on `7c1e7245` vs `stock` (`80c2a3cc`, `PROMPT_CACHE_GIB=0`, `FROZEN_TIMING=1`,
`DRAFTS=1`, `GRAPHS=1`, 2 cycles of `stock -> d1 -> d2`, 5 cold reps/turn non-thinking, 3 cold reps/turn greedy
high-effort thinking):

- Non-thinking (`code` / `prose` / `prefill` pooled medians, n=10 reps/arm; all 30 runs bit-identical across
  `stock`, `d1`, and `d2` under `LOOP_MODE=think`): `stock` `76.74 / 42.26 / 1018.5`, `d1` `76.77 / 42.33 / 1012.1`,
  `d2` `76.66 / 42.14 / 1026.8` tok/s.
- Thinking (`math_think` / `code_think` pooled medians, n=6 reps/arm; `d1` bit-identical to `stock`): `stock`
  `84.03` tok/s (`3.30 s`, 104/228 tok) and `61.58` tok/s (`8.20 s`, 349/485 tok); `d1` `84.06` tok/s (`3.30 s`)
  and `61.55` tok/s (`8.21 s`); `d2` `63.56` tok/s (−24.4% decode rate, `3.70 s`, 88/187 tok, −15.4% reasoning)
  and `52.31` tok/s (−15.1% decode rate, `6.35 s`, 194/310 tok, −44.4% reasoning, −22.6% wall time).
