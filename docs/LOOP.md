# Recurrent-depth loop for DeepSeek-V4.1-Flash-1214

This branch (`loop-on-pr96`) contains an opt-in recurrent-depth loop path for the 1214 EXL3 checkpoint on two Strix
Halo (gfx1151) boxes. It is off by default (`LOOP_DEPTH` unset/`1`); with `LOOP_DEPTH=2` and an R5-A adapter it runs layers
24-35 twice and the coda layers 36-39 once, with isolated pass-1 SWA state. `LOOP_MODE=think` runs the loop only while a
thinking request's think block is open and keeps stock T=1 execution for non-thinking requests.

## What you need

- DeepSeek-V4.1-Flash-1214 EXL3 bundle and the usual StrixFold inputs (`BUNDLE`, `MODEL_DIR`, `RANK_CACHE`, `DS_KIT`,
  `ENGRAM_DIR`, `TOKEN_MAP`). See `BUILD_AND_RUN.md` and `tools/dsv41-hip/serve.conf`.
- The R5-A loop adapter `mixture88/DeepSeek-V4.1-Flash-1214-Loop` (MIT, revision `5e234edc`, ~377 MB):
  `core [24,36]`, `coda [36,37]`, `passes 3`, `lora_rank 16`, `scale 2.0`, `entry_rank 128`.
  The adapter files are **F32**. Rounding them to BF16 for decode measurably hurts quality; this build uses FP32
  decode kernels and BF16 hipBLAS for prompt rows (hybrid LoRA).

## Settings

Start from the stock `serve-1214.conf` and add the loop and serving settings. The validated production config is
`~/tfp/run/conf/serve-1214-loop-think-prod-deploy.conf` on our boxes; the relevant keys are:

```ini
DEPLOY_DIR='$HOME/tfp/deploy/current'   # loop build (20aee63e2447 in our production)
LOOP_DEPTH=2
LOOP_ZERO=0
LOOP_ADAPTER=$HOME/models/tf-port/loop-adapters/mixture88-1214-loop-v2
LOOP_CD_OMEGA=0.15
LOOP_CD_REF=prev
LOOP_MODE=think
TOP_K_MAX=56
SEED_RANDOM=1
PROMPT_CACHE_GIB=1
PREFILL_SPLIT=256
PREFILL_SPLIT_LARGE=1
SHARED_OVERLAP=1
COPY_WIDTH=16
MODALITIES=text_image
ROUND_MS=54.5,64.09,72.43,79.22,84.73,90.49,95.24,99.99,104.74,109.49,114.24,118.99,123.74,128.49,133.24,137.99
```

`ROUND_MS` rows 1-6 are the loop-calibrated profile; rows 7-16 extend at +4.75 ms/row as in stock `serve-1214.conf`.
`LOOP_MODE=think` is the serving mode: non-thinking requests stay on the stock-fast path; thinking requests use depth 2.
Set `LOOP_MODE=always` only for benchmarking the loop on every request, and `LOOP_MODE=off` to force stock T=1.

## Checks and run

- `tools/dsv41-hip/zig_build.sh` builds host/native/GPU tests; `tf-dsv41-hip-loop-test --kit .../dsv41-kit` must pass
  27/27 (entry/LoRA/LoopCD kernels, including full 2048-row chunk cases).
- Depth-1 exactness: with `LOOP_DEPTH` unset/`1`, greedy outputs must match stock token SHAs.
- Serve with `TF_SERVE_CONF=<config> ./first_light.sh up` from the deployment's `tools/dsv41-hip`.
- Prefix cache keeps stock and loop snapshots separately by request mode; a looped thinking request never resumes a stock
  snapshot and vice versa.

## Caveats

- Use sampled serving (`TEMPERATURE=1`, `TOP_P=1`, `TOP_K=56`) for quality evaluation. Greedy/temp-0 thinking can fall
  into long rumination loops; with DSpark drafting enabled, greedy output can also vary with adaptive draft widths.
- The quality A/B numbers currently come from the pre-cutover staging build (`344fe01ad`/`a79be7e4d`), not the live
  `20aee63e2447` performance build; see `docs/LOOP-RESULTS.md`.
- Strix Halo HIP/ROCm only: no CUDA/NVIDIA fallback is required or supported by this port.
