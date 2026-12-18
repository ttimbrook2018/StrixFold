# Loop results and validation

Two labels matter when reading these numbers:

- **Production build (`20aee63e2447`)** — the loop build currently served on our two Strix Halo boxes (TP2 over USB4,
  gfx1151, `LOOP_DEPTH=2`, `LOOP_MODE=think`, `LOOP_CD_OMEGA=0.15`, adapter `mixture88-1214-loop-v2`).
- **Staging quality build (`344fe01ad` with cache fixes `a79be7e4d`)** — the build used for the Agentic19/Hard20 A/B
  quality runs before cutover. Stock comparisons used production stock `ffff794977cf`.

Raw artifacts live under `~/tfp/benchmarks/` on our hamilton (node1) box; the production perf gate is
`perf-gate-20261218T215403Z`, and live cutover run is `20261218T220609Z`.

## Production (`20aee63e2447`) — measured

- Kernel/GPU loop test: **27 passed, 0 failed**; loop kernels launched (`tf-dsv41-hip-loop-test`).
- Natural prefill-vs-decode parity (non-thinking / adaptive stock path): **185/188** positions matched, the same as stock.
- Startup bench (non-thinking, drafts on): **code 76.6 tok/s, prose 42.1 tok/s, prefill 1,370.7 tok/s** at 1,818 tokens.
- Looped thinking throughput (`bench_think`, 2,048/8,192 prompt tokens):
  - direct: prefill **1,148 / 4,743 tok/s**, decode **23.28 / 23.37 tok/s**
  - draft: prefill **1,165 / 4,736 tok/s**, decode **84.80 / 89.02 tok/s**
- Live service checks: `/health` 200 on direct and relay, `/v1/models` reports `capabilities.vision: true`; non-thinking
  `2+2 -> 4`; thinking `17 * 23 -> 391` (`reasoning_tokens=18`, ~43.7 tok/s); a text-only turn containing the literal image-placeholder token escaped and answered 200; 32x32 red PNG answered `Red`.

## Staging quality A/B (serving params: T=1.0, top_p=1.0, top_k=56, seed=42, effort high)

| Benchmark | Stock (`ffff794977cf`) | Loop staging | Difference |
|---|---:|---:|---|
| Agentic19, 8 turns, 32K cap, c=4 | 16/19, 248,539 tok, 3,533 s | 16/19, 116,368 tok, 2,467 s | equal score, **-53% tokens**, **0.70x wall** |
| LiveCodeBench Hard20 disjoint, 32K cap, c=4 | 13/20 (65%), 10,034 mean tok, 2 cap hits | 15/20 (75%), 6,399 mean tok, 0 cap hits | **+2 tasks**, **-36% tokens**, 0.918x wall |

These are single-run samples (19/20 tasks; small-task variance is real). An earlier staging build (`9cd509c61`) scored
17/19 on Agentic19 before the LoopCD reference fix. Greedy temp-0 thinking is not a usable quality signal: it can
ruminate and time out (8/19 in one run). Use sampled serving for evaluation.

## Correctness notes

- Depth-1 is bit-exact stock: 4/4 greedy token SHAs matched production stock (`a66a2c497661`, `710a1870df47`,
  `edc7f72f95c2`, `12e6552b5a07`).
- Prompt-cache mode tagging was verified at runtime: stock and loop snapshots coexist at the same prefix, a stock request
  refuses a looped snapshot and matches stock output exactly, a cut-in thinking request runs from 0 without
  `KeptStateLost`, and repeated stock/thinking requests resume their own snapshot (`cached=2048`).
- The 2048-row hipBLAS entry tile path (4 tiles/chunk) is numerically checked (`entry_chunk` mid rel 3.855e-6, out rel
  3.401e-3); adapter decode stays FP32 for quality, prompt LoRA uses BF16 hipBLAS.
- Caveat: prefill-vs-decode greedy output diverges at late ties (185/188 on natural prompts for stock and adaptive stock;
  always-loop fused was 172/188). This is prefill/decode kernel reduction order, not a failure of the loop schedule.
