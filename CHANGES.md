# Changes in this fork

This fork starts from Bertholomus AI's DeepSeek-V4.1 fork of TensorFold at commit 3ff3b2ac (18 Oct 2026). The changes
below were made since then by the StrixFold contributors, except those listed as ported at the end. They are released
under Apache-2.0 as upstream, except one Linux kernel module in `tools/m5-usb4/`, which is GPL-2.0.
Upstream's LICENSE and LICENSES/ are unchanged. NOTICE and THIRD_PARTY_NOTICES.md keep all of upstream's text: NOTICE
gains one section at its end, and THIRD_PARTY_NOTICES.md the sources of the vision tower's HIP kernels and its host
reference.

## What it adds, by feature

This covers `main` up to 21 December 2026. Rows without a name are ours. "Off" means off unless you set the key in
`serve.conf`. Smaller fixes are in `git log`.

| Feature | Key | Pull requests, and who |
|---|---|---|
| **Link** | | |
| RDMA between the boxes, over RoCE v2 | `TRANSPORT=rdma`, off | [#8](https://github.com/Shoestring-dev/StrixFold/pull/8) TheBeaninator |
| RDMA on Intel E810 cards, and over two cables at once | `RDMA_DEV0_2`, `RDMA_DEV1_2`, off | [#89](https://github.com/Shoestring-dev/StrixFold/pull/89), [#90](https://github.com/Shoestring-dev/StrixFold/pull/90) tibcsi0407 |
| Bulk RDMA for prompt reading | `COLL_BULK`, off | [#106](https://github.com/Shoestring-dev/StrixFold/pull/106) derekwheel, with Jose Mejia-Perez and Oren Aksakal |
| A lost or failed box ends the pair instead of hanging it | | [#33](https://github.com/Shoestring-dev/StrixFold/pull/33), [#54](https://github.com/Shoestring-dev/StrixFold/pull/54) TheBeaninator, [#49](https://github.com/Shoestring-dev/StrixFold/pull/49), [#51](https://github.com/Shoestring-dev/StrixFold/pull/51) dturini12, [#72](https://github.com/Shoestring-dev/StrixFold/pull/72) jabata, [#84](https://github.com/Shoestring-dev/StrixFold/pull/84) derekwheel |
| **Prompt states and context** | | |
| Prompt states on disk, on both boxes | `PROMPT_DISK_GIB`, off | [#15](https://github.com/Shoestring-dev/StrixFold/pull/15) dturini12 |
| Prompt states inside replies (not bit-exact) | `REPLY_STATES`, off | [#117](https://github.com/Shoestring-dev/StrixFold/pull/117) dturini12 |
| A shared pool larger than one request's context | `POOL` | [#20](https://github.com/Shoestring-dev/StrixFold/pull/20) dturini12 |
| A chat can mark its own shared prefix (`shared_messages`) | | [#13](https://github.com/Shoestring-dev/StrixFold/pull/13) TheBeaninator |
| **Several chats** | | |
| A long prompt is read in slices between other chats' rounds | `FILL_SLICE_MS` | [#31](https://github.com/Shoestring-dev/StrixFold/pull/31) |
| A short request can go between those slices | `FILL_CUT_IN`, off | [#40](https://github.com/Shoestring-dev/StrixFold/pull/40) dturini12, [#74](https://github.com/Shoestring-dev/StrixFold/pull/74) jabata |
| More decode rounds between slices | `FILL_ROUNDS`, `FILL_ROUNDS_AUTO`, off | [#132](https://github.com/Shoestring-dev/StrixFold/pull/132) derekwheel, with Oren Aksakal |
| A cap on waiting requests, answered with 429 and Retry-After | `QUEUE_MAX`, `QUEUE_MIB` | [#60](https://github.com/Shoestring-dev/StrixFold/pull/60) TheBeaninator |
| **Speed and memory** | | |
| The boxes exchange each half's best tokens, not the full logits | `HEAD_ARGMAX` | [#131](https://github.com/Shoestring-dev/StrixFold/pull/131) derekwheel, with Oren Aksakal |
| Faster prompt reading, decoding and start-up, and less memory for prompt reading | `EXPERTS_FUSED`, `ATTN_SIDE`, `LOAD_RING` | [#106](https://github.com/Shoestring-dev/StrixFold/pull/106), [#118](https://github.com/Shoestring-dev/StrixFold/pull/118), [#119](https://github.com/Shoestring-dev/StrixFold/pull/119), [#120](https://github.com/Shoestring-dev/StrixFold/pull/120) derekwheel, with Jose Mejia-Perez and Oren Aksakal |
| Engram rows kept in memory | `ENGRAM_ROW_CACHE_MIB`, off | [#80](https://github.com/Shoestring-dev/StrixFold/pull/80) jabata |
| 1214's dense prompt products through hipBLASLt | `HIPBLASLT`, off | [#114](https://github.com/Shoestring-dev/StrixFold/pull/114), [#116](https://github.com/Shoestring-dev/StrixFold/pull/116) |
| Drafts drawn with a sampled request's own noise | `DRAFT_TEMPERATURE`, off | [#23](https://github.com/Shoestring-dev/StrixFold/pull/23) dturini12 |
| **Models and images** | | |
| DeepSeek-V4.1-Flash-1214, from nixlab's and LibertAI's packs | `TFP_INPUT_LOCK` when preparing the inputs | [#101](https://github.com/Shoestring-dev/StrixFold/pull/101), [#103](https://github.com/Shoestring-dev/StrixFold/pull/103) dturini12, [#108](https://github.com/Shoestring-dev/StrixFold/pull/108) |
| EXL3 packs with odd bit widths (2.5 bpw), and 16-bit compressor projections | | [#129](https://github.com/Shoestring-dev/StrixFold/pull/129), [#130](https://github.com/Shoestring-dev/StrixFold/pull/130) jonathanbweeks |
| Image input on the GPU | `MODALITIES=text_image`, off | [#21](https://github.com/Shoestring-dev/StrixFold/pull/21), [#22](https://github.com/Shoestring-dev/StrixFold/pull/22), [#52](https://github.com/Shoestring-dev/StrixFold/pull/52), [#63](https://github.com/Shoestring-dev/StrixFold/pull/63) dturini12, with two server commits by aercanozcan |
| The uncensored fine-tune, served from the official pack | `EDIT`, off | [#30](https://github.com/Shoestring-dev/StrixFold/pull/30) |
| **Server** | | |
| The thinking loop guard, from `serve.conf` and for longer cycles | `LOOP_GUARD` | [#16](https://github.com/Shoestring-dev/StrixFold/pull/16), [#17](https://github.com/Shoestring-dev/StrixFold/pull/17) dturini12 |
| A `response_format` schema shown in the prompt | `SCHEMA_PROMPT`, off | [#67](https://github.com/Shoestring-dev/StrixFold/pull/67) dturini12 |
| Prompt cache and disk counters on `/metrics` | | [#87](https://github.com/Shoestring-dev/StrixFold/pull/87) jabata |
| A UTC time on each log line | `LOG_TIME`, off | [#76](https://github.com/Shoestring-dev/StrixFold/pull/76) dturini12 |
| **Set-up** | | |
| `strixfold doctor`, which says what a box still needs | | `tools/strixfold/` |
| Rootless Podman on Fedora | | [#36](https://github.com/Shoestring-dev/StrixFold/pull/36) derekwheel |
| Void Linux, and the Acemagic F9A | | [#92](https://github.com/Shoestring-dev/StrixFold/pull/92), [#93](https://github.com/Shoestring-dev/StrixFold/pull/93) enncoded |
| Two Framework Desktops on Ubuntu | | [#50](https://github.com/Shoestring-dev/StrixFold/pull/50) dineshr93 |

## Added files

| Path | What it is |
|---|---|
| `zig/src/gpu/hip/` | The AMD HIP backend: devices, memory, streams, events, graphs, staging and the kit loader |
| `zig/src/gpu/` (kernel, interface, manifest, staging, msgpack, kit_tool) | A backend-neutral GPU layer the CUDA and HIP paths share |
| `zig/src/native/hip.zig` | The native HIP entry point |
| `zig/kernels/hip/dsv41/` | Strix Halo (gfx1151) kernels: EXL3 weight matmul, sparse attention, top-k, routed experts, prompt reading, RoPE, norms |
| `zig/src/families/dsv41/` (new files) | The DeepSeek-V4.1 family's HIP paths: two-box collectives over TCP (`tcp_*.zig`) and RDMA (`rdma_*.zig`), the cable stripe, prompt states on disk (`disk*.zig`), the vision tower on HIP and its encoder, picture checks, the Engram row cache, the fast weight load, the drafting switch |
| `zig/src/core/lanes/`, `zig/src/core/prompt_disk*.zig`, `zig/src/core/tokenizer/memo*.zig` | Grammar lanes and picture keys, the disk store for prompt states, the tokenizer memo |
| `zig/tests/dsv41_hip/` | GPU smoke, ABI, glue, code-object and collectives tests |
| `zig/src/server/` (reply_dsv41, deepseek_schema, queue_cap, image_memo, cached_tokens, leave, tests) | DeepSeek-V4.1 reply handling and response schemas, the queue cap, the picture memo, the cached-token count, a clean exit on HIP, and their tests |
| `tools/dsv41-hip/` | Build, input preparation, serving scripts, output checks (gates, numerics, qualification), the benchmark, and the design notes (ADAPTER, COLLECTIVES-DESIGN, KERNELS, BUILD_AND_RUN, RESULTS) |
| `tools/dsv41-hip/` input tools (prepare_inputs.py, inventory_checkpoint.py, input_common.py, snapshot_files.py, source_lock.json, assets/) | The CPU input preparation `prepare_inputs.sh` and `verify_inputs.sh` run, vendored unchanged from the component kit at def87879; the chat template is Tech2wild's (MIT, see NOTICE) |
| `tools/dsv41-zig/inputs/`, `tools/dsv41-zig/kit/` | Token map and per-node input preparation, and kit packing |
| `docs/RESULTS.md`, `docs/TUNING.md`, `docs/img/` | Measured results with charts, and the two-box tuning notes |
| `tools/dsv41-hip/ctx_sweep.py` | Writing speed against context length, drafts on and off (RESULTS, Speed at long context) |
| `zig/src/server/log_time.zig` | `TF_LOG_TIME=1` (serve.conf `LOG_TIME=1`): each rank log line starts with its RFC 3339 UTC time |
| `docs/COMMUNITY-RESULTS.md`, `.github/ISSUE_TEMPLATE/` | Results from other people's hardware, and the issue form that collects them |
| `docs/DEEPSEEK-1214.md`, `tools/dsv41-hip/locks/`, `tools/dsv41-hip/assets/nixlab-1214-31507125/`, `tools/dsv41-hip/assets/nixlab-1214-307f7d7c/`, `tools/dsv41-hip/assets/libertai-1214-1968c029/` | DeepSeek-V4.1-Flash-1214: nixlab's and LibertAI's EXL3 packs' checkpoint locks (`TFP_INPUT_LOCK`) and the setup guide |
| `tools/dsv41-hip/make_edit.py`, `docs/UNCENSORED.md` | The edit file that serves the uncensored fine-tune from the official pack |
| `tools/dsv41-hip/bench_sample.py`, `tools/dsv41-hip/rdma_check.py` | Speed and reply checks for sampled requests; the RDMA start-up check |
| `tools/strixfold/`, `docs/AI-SETUP.md` | The doctor, which checks a box and only reads, and the set-up page for AI coding tools |
| `tools/look/`, `docs/LOOK-AT-IMAGE.md` | Pictures described by a small local vision model |
| `packaging/podman/`, `docs/FEDORA-PODMAN.md`, `docs/VOID-RUNIT.md` | StrixFold in a rootless Podman container |
| `docs/GETTING-STARTED.md`, `docs/HARDWARE.md`, `docs/BOSGAME-M5.md`, `docs/FRAMEWORK-DESKTOP.md`, `docs/ACEMAGIC-F9A.md`, `docs/AGENTS.md` | Set-up guides, the list of boxes, and running agents |
| `zig/kernels/hip/dsv41/loop.hip`, `zig/src/families/dsv41/loop_*.zig`, `tools/dsv41-hip/gen_pr{3,7}_*.py` | R5-A recurrent-depth loop (depth 2, LoopCD-Hidden, adaptive `LOOP_MODE=think`) and its HIP kernels, host tests, and fixture generators |
| `tools/m5-fans/` | A fan curve for the Bosgame M5 |
| `tools/m5-usb4/` | The Bosgame M5's optional USB4 host-to-host setting: a kernel module (GPL-2.0, its text in `COPYING`), a script and a service |
| `tools/ms-s1-usb4/` | The same setting for the front USB4 ports of a Minisforum MS-S1 MAX: a script and a service that use the `tools/m5-usb4/` module |
| `README.md`, `CHANGES.md`, `CONTRIBUTING.md`, `docs/README.md` | This fork's README, this file, its contributor guide and the index of the documents |

## Modified upstream files

| Path | Change |
|---|---|
| `build.zig`, `zig/build/cuda.zig` | Build steps for the HIP backend and its kernels |
| `zig/src/core/` (`engine_api.zig`, `lane_host.zig`, the prompt cache, the tokenizer), `lanes/*.zig` | The lane host and engine API work across both GPU backends; requests wait for room in the pool; long prompts read in slices; prompt states on disk |
| `zig/src/families/dsv41/*.zig` | The family runs on HIP as well as CUDA: weights, prompt and decode paths, sampling, drafting, checkpoints and the two-box link |
| `THIRD_PARTY_NOTICES.md` | The sources of the vision tower's HIP kernels and host reference |
| `.github/pull_request_template.md` | Rewritten for this fork |
| `tools/zig/qwen35_fidelity.py` | Reads its contribution-guide prompt from `docs/upstream/CONTRIBUTING.md`, the same text |
| `zig/src/native/cuda.zig` | The CUDA entry point uses the shared GPU layer |
| `zig/src/server/*.zig` | Reply parity with the official DeepSeek encoder and parser on this backend, server settings for two-box serving, and the fixes ported below |
| `zig/src/fabric/verbs.zig` | RDMA verbs for the RoCE transport |
| `tools/dsv41-zig/kit/make_bias_vl.py` | The image routing biases, for this fork's kit |
| `zig/tests/server/` | The test server's pictures, and goldens for the new `message_start` token count |

TensorFold's own documents are in `docs/upstream/`, with an index: its README (`UPSTREAM-README.md`), `RUNBOOK.md`,
`ZIG-PREVIEW.md`, `RELEASE-NOTES-1.0.0.md`, `CHANGELOG.md` and `CONTRIBUTING.md`, moved from the root, and
`vision.md`, `control.md`, `speed-up-mode.md`, `n-link-speed-up.md`, `quantization.md` and `recipes/`, moved from
`docs/`. Only their links changed, and `vision.md` has a note on this fork's image limits. `docs/api.md` stays in `docs/`: this fork extends it.

The exact diff against upstream is `git diff 3ff3b2ac..main`.

## Ported from upstream TensorFold

Fixes and features taken from [TensorFold](https://github.com/ashhart/TensorFold) (ashhart) and from
[Bertholomus AI's DeepSeek fork](https://github.com/bertholomus/TensorFold) (bertholomus) after this fork started.
Each one is its own commit. A cherry-pick keeps its author and names its source commit; a port rewritten for this tree
names the source commit and its author in the message. Thanks to everyone below.

| Upstream commit | Author | What it does here |
|---|---|---|
| bertholomus 12132870b | Blackwellboy | A refused Engram row id no longer leaks the read batch's buffers |
| ashhart c611adeb2 | akol1 | TCP_NODELAY on accepted HTTP connections, so streamed tokens leave at once |
| ashhart 4284048d1 / bertholomus 0937cc13f | Jay Leaton | The JSON writer writes U+FFFD for a UTF-8 sequence cut off at a string's end instead of reading past it |
| ashhart 2193d1453 | chaog992 | A request keeps its own copy of its key label (use-after-free after a key-file reload) |
| bertholomus d5868eabe | bertholomus | A replay cut uploads its rows' positions into the chunk's aligned buffer (the same bug was fixed independently by mrsergiopascal in f7b0e41b5) |
| ashhart 2d2930d8b | plotarmordev | The tokenizer memo: long segments keep their ids between encodes |
| ashhart ff0551146, 9fa8f8773 | ashhart | Memo ids equal a fresh encode's wherever a segment sits; recently used segments are kept |
| ashhart a56c63daf, 81d2a912c, 6ed8a455a | mrv777 | Memo segments from 64 bytes; each entry's overhead counts against the cap |
| bertholomus 16c8d30e0, 837205e21 | bertholomus | The memo works between chat markers; a long encode gives its scratch memory back |
| ashhart d41127c06, 2be7146bc | Robert Wojciechowski | Tokenizer and template scratch on their own allocator, not the request's |
| bertholomus f4d53987f, 746f03b2a | bertholomus | `TENSORFOLD_SSE_KEEPALIVE`: SSE comments while a long prompt is read (off by default) |
| ashhart 2f25b0443 (part) | ashhart | Per-frame SSE memory, no silent token drop on allocation failure, a connection whose reply never completed is closed |
| ashhart 48e60da98 | ashhart | `cached_tokens` never exceeds the prompt |
| ashhart 5aedb86f7 | ashhart | A request's top-level `thinking` switch is read, as DeepSeek's own API sends it |
| ashhart c7f583d00 | chaog992 | Non-finite floats spelled as Python's repr does |
| ashhart a442ce6b9 | evilpsycho42 | A streamed Anthropic `message_start` carries the prompt's token count |
| ashhart 30f05c6d4 | ashhart | A failed round, a cancellation or a close ends every job it holds, even when memory runs out |
| bertholomus cf6aae2b8 | evilpsycho42 | A prompt ending within the window past a kept state resumes an earlier one and keeps it |
| StrixFold PR #96, 78a14fae0 (part) | Oren Aksakal | `MARKOV_RACE_PARTS`: the drafter's sampled Markov step over a row's tiles, then their reduce, in place of one workgroup a row (off by default) |
| bertholomus a6fed17ee | bertholomus | A kept state the lanes would refuse is passed over for an earlier one; each refusal says why |
| bertholomus 33b521d7d | bertholomus | A follower whose GPU failed for good stops at once, so rank 0 stops too (rewritten for HIP) |
| ashhart 4ded1802d (part) | Jay Leaton | `SCHEMA_PROMPT`: a request's `response_format` schema shown in its prompt as DeepSeek's encoder writes it, "## Response Format" (off by default) |
| ashhart fec7a61cd (part) | ashhart | `ROUND_INDEX_ROWS`: the ranks split an index selection by rows and gather the ids; written anew here for decode rounds on HIP (off by default) |
| Kalibrated-Loop `68179767eee7f6a32ffd9c116a86dbd5b761965c` | GaelicThunder (upstream Kalibrated source); Jason Titus (`jasontitus`, R5-A@300 weights/recipe and `sushi` PR #280); Beamsters (`beamivalice`, `sushi` repo carrying PR #280 forward); see verbatim `NOTICE` | R5-A recurrent-depth loop (depth 2, `sushi-dsv41-loop-v1`, shared-expert loop views, LoopCD-Hidden), rewritten for StrixFold's AMD HIP `gfx1151` engine |

Our own changes made while porting: each half of a split prompt chunk passes its own positions to the replay cut
(needed once the cut uploads positions); and tests for the memo's exactness on DeepSeek-shaped tokenizers.
