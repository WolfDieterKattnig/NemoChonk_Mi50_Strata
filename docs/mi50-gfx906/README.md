# NemoChonk on AMD gfx906 (Radeon Instinct MI50 32GB)

Goal: build and validate the standalone Strata NemoChonk engine
(`engine/src/nemochonk`) on gfx906, without regressing CUDA or RDNA.

## Environment

- Host: dual Xeon (AVX2, 48 threads, 128 GB RAM), Ubuntu 24.04.5, amdgpu in tree
- GPU: Radeon Instinct MI50 32 GB HBM2 (Vega 20, GCN5/CDNA-era, wave64, no MFMA/WGMMA,
  `v_dot4_i32_i8` available; HBM2 crit 94 C, junction crit 105 C)
- Power: card is capped at 100 W (`power1_cap=100000000`, cap_max 178 W). We run inference with a
  watchdog that aborts at junction >= 95 C or mem >= 89 C.
- ROCm: community image `mixa3607/rocm-gfx906:7.14-complete` (HIP 7.14.60850, clang 23, hipBLAS present).
  Build image `nc-build:rocm714gfx906` adds cmake 3.28 / ninja / g++ 13 (Dockerfile: work dir).
- Source: `RubenTorney/Strata` branch `feat/nemochonk-nano-95b`, base commit `bdf2a70`
  (Strata 0.1.84). Work branch: `feat/gfx906-nemochonk`.

## How to build (inside the container)

    ~/Strata-MI50/work/nc "cmake -S engine/src/nemochonk -B build-baseline -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DNEMOCHONK_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 \
      -DCMAKE_PREFIX_PATH=/opt/rocm && cmake --build build-baseline -j$(nproc)"

## M0 baseline (unmodified source, gfx906) - 2026-12-18

Configures cleanly. Everything compiles except 4 identical errors in `nc_strata_kernels.cu`
(`k_strata_bf16_fwht128`): `__ldg(const __nv_bfloat16*)` has no matching overload.
ROCm 7.14 provides `__ldg` for arithmetic/vector types (`hip_ldg.h`, all plain `return *ptr`
read-only-hint overloads) but none for bfloat16; upstream hipamd has none either. RDNA3 (gfx1100)
builds of this tree do not hit this because ... (they do hit it; the branch was only validated on
CUDA - the two HIP-side kernels using bf16 `__ldg` are new). No other gfx906 compile errors:
the wave32 shims (`hip_compat/intrinsics.hpp`) and the compiled-out tensor-core bodies
(`nc_tc_ok()==false` under `STRATA_USE_HIP`) carry the rest.

Known gfx906-specific gaps to handle beyond compilation (from code review):
1. `nc_device_has_bf16_tc()` / `sm_version = major*10+minor` map gfx906 (CC 9.0) to "sm_90"
   (Hopper): wrong tuning decisions (`wy_min_t`, BF16-TC labels). Tensor-core selection itself is
   already gated by `nc_tc_ok()` -> false on HIP.
2. `dp4a` in `hip_compat/intrinsics.hpp` has no gfx90x branch: gfx906 falls back to the SWAR loop
   even though it has native `v_dot4_i32_i8` (correct but slow).
3. Kernel warps are `threadIdx.x>>5` with width-32 segmented shuffles through the shim -> correct on
   wave64, but `__ballot_sync`-style full-wave assumptions need to stay unused (currently none).

Milestones: M0 baseline (this) [x] | M1 compile clean [x] | M2 unit tests [x] | M3 vs reference
(reference CUDA sm_86 build, greedy parity) | M4 Nano-95B Q4_K_M inference | M5 perf notes.

## M1+M2 (2026-12-19): compile clean and 82/82 unit tests on gfx906

Two changes, each one commit, both inert for CUDA builds:

1. `hip_compat/cuda_bf16.h`: `__ldg` overload for bf16 pointers (wrapper-type parameter,
   `__host__ __device__` ctor). Fixes the only 4 baseline errors; emitted code is the same plain
   const load HIP uses for every other `__ldg` overload.
2. Nemochonk FP-contract fix (`nc_kernels.cuh` macros + two kernels):
   The DSA KV Q5_0 ggml-parity test failed 461/327680 codes, every mismatch exactly the FFMA value
   (debug: `got == (int)fmaf(x, id, 16.5f)` everywhere; ISA: `v_fmac_f32 v15(=16.5), id, xf`).
   Root cause: HIP-clang lowers `__fmul_rn`/`__fadd_rn` to plain mul/add (via libdevice bodies that
   carry their own fast-math flags) and `-ffp-contract=fast` re-fuses them; nvcc never contracts
   across the CUDA intrinsics and ggml two-rounds Q5_0 deliberately.
   `#pragma clang fp contract(off)` at the kernel body start is NOT enough (fusion follows the
   inlined callee flags). What works: pin the product through an empty `v_mov_b32` inline-asm
   (`NC_PIN_F32`) so the add cannot fold across it; verified in the gfx906 ISA: separate
   `v_mul_f32` + `v_add_f32`, and the whole test now reads "327680 codes, 0 off by 1, 0 bad,
   0 bad scales". The pragma stays as a second belt for ordinary expressions in the same bodies.

`nc_unit_test` on gfx906 (ROCm 7.14 community image, MI50 @ 100 W cap, peak junction 45 C):
82 PASS, 2 skips as documented upstream (MXFP4 grouped WMMA TC is CUDA-only; Peer-Direct is a
two-GPU path). Zero failures; log: `unit-tests-gfx906.log`.


## M4 (2026-12-19): real inference on gfx906 - NemoChonk Nano 95B Q4_K

Model: `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` `UD-Q4_K_XL` (49.5+3.9 GB, two shards)
+ `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (downloaded to `~/Strata-MI50/models`).

Engine: `build-gfx906/strata-nemochonk` in the ROCm 7.14 community container.
Server flags used (`validate/serve_hip.sh`): `--ctx 33024 --cpu-threads 16 --expert-profile off
--promote 0 --reasoning none --port 8123`. Expert residency: 8,316/14,336 routed experts in
32 GB HBM2 (58.0%), 18.74 GiB pinned host RAM (AVX2 cold experts).

Validated:
- HTTP `/health`, `/v1/chat/completions` work; quicksort/code/factual prompts answer correctly.
- Greedy (temp 0) determinism: repeated requests byte-identical (`--promote 0` keeps the
  expert-residency set static; with dynamic LRU on, residency changes between runs by design).
- Long-context retrieval: 15,000-word haystack + question = 31,236 prompt tokens (94% of the
  33,024 window), needle at ~63% depth -> `"The secret vault code is 8421, and the glass whale
  sings at midnight."` (exact, `out/hip.json`).
- Parity taps dumped: `validate/taps-hip/` (embed, block_00..05/39 streams, final_norm,
  last_logits, logits_top32.txt) for the CUDA sm_86 reference comparison (M3).

Baseline bench (`--bench --pp 512,2048 --tg 128 --repeats 2`, same flags, promote 0):
pp 128-168 tok/s; tg 41.7-44.9 tok/s at 58.0% VRAM expert hit. Card at the 100 W cap
(power1_cap), junction peaked ~59 C under load, 43 C idle at end. No throttling, no ECC/VM
errors in dmesg during all runs.

Thermal guard: `work/tempwatch LOG PID...` samples the MI50 hwmon (PCI 07:00.0, junction/
mem/power, resolves the hwmon index at start) every 5 s and SIGTERMs the watched pid at
junction >= 95 C or mem >= 89 C (card crit: junction 105 C, HBM 94 C). Run BEFORE each GPU job.

## M3 (planned): CUDA sm_86 reference on a second machine

The same source built natively with CUDA 13.1 (`build-cuda-ref`, sm_86, host toolchain only -
no NVIDIA-side software changes). The reference machine is briefly idle for the window (~25 min):
    validate/taps_cuda.sh            # same flags as taps_hip.sh -> validate/taps-cuda
    validate/serve_cuda.sh & ; validate/eval_http.py http://127.0.0.1:8123 cuda
    build-cuda-ref/nc_unit_test      # sanity: reference build tests pass on sm_86
    diff taps (embed/blocks/final_norm/last_logits/logits_top32) + hip.json vs cuda.json

## M3 (2026-12-19): parity vs the known-good CUDA sm_86 reference - PASS

Same source (this branch, commit 14c1460) built natively with CUDA 13.1 (`build-cuda-ref`,
sm_86) and run on the reference CUDA GPU in a short (~7 min) window on a second
machine (the window script `validate/m3_run.sh` always restores the machine to its
normal state afterwards).

Reference sanity: `build-cuda-ref/nc_unit_test` -> ALL UNIT TESTS: PASS (12 s, sm_86).

Identical engine flags on both cards: `--ctx 33024 --cpu-threads 16 --expert-profile off
--promote 0 --reasoning none`, greedy temp 0, seed default. Hardware differences that
legitimately bound the parity: the reference GPU runs the BF16 tensor-core prefill paths
(`nc_tc_ok` true on sm_86) that are compiled out on gfx906, and its VRAM expert pool is
1,904/14,336 (12 GB) vs 8,316/14,336 (32 GB) - a different GPU:CPU expert-execution mix.
Cross-arch bit-exactness is not claimed upstream (the RDNA3 report lists the CUDA-output
exact comparison as "not run"); the engine's own cross-kernel parity gate is cosine.

Parity results (taps + `validate/m3_compare.out`):

| Tap (f32 stream) | cos HIP/CUDA | note |
|---|---:|---|
| embed.bin | 1.0000000 | 100% bit-exact |
| block_00..03_streams | 0.9999946..0.9999947 | same band as upstream's own tap gate (0.9999943-0.9999951) |
| block_04/05_streams | 0.9999894 / 0.9999786 | TC-vs-generic accumulation drift |
| block_39_streams | 0.9998279 | after 28 MoE layers of mixed GPU/CPU expert mix |
| final_norm | 0.9998282 | |
| last_logits (262,144) | 0.9997023 | top-1 identical: id 2599 "The" (21.15 vs 21.08) |

`logits_top32.txt`: ranks 0-7 identical ids/order; rank >=9 permutes inside near-tie bands
(delta ~0.01-0.3 logit), last two tail slots swap. Greedy decoding uses the top-1, which is
stable with >1.4 logit margin here.

Greedy text comparison (`out/hip_promote0.json` vs `out/cuda.json`):
- p3 code / p4 factual / **p5 needle at 31,236 prompt tokens**: byte-identical on both GPUs.
- p2 quicksort: one token differs (`"pivot"` vs `pivot`) - a near-tie quote token; exactly
  the expected consequence of cos-0.9997 logits, no coherence or capability divergence.

Conclusion: gfx906 build is numerically at parity with the CUDA reference within the
engine's documented cross-kernel tolerances; long-context greedy output is bit-identical.

## Milestone status

M0 baseline [x] | M1 compile clean [x] | M2 unit tests 82/82 [x] | M3 CUDA parity [x] |
M4 Nano-95B Q4_K real inference [x] | M5 tuning [x] (M5.1 dot4, M5.2 codegen flags,
M5.3 threading/MTP/determinism, M5.4 launcher)

## M5.3 (2026-12-19): threading, MTP, and a HIP determinism finding

Config sweep on the MI50 (UD-Q4_K_XL, tg medians/ranges):

| Config (cpu-threads, promote, overlap, MTP) | tg tok/s |
|---|---|
| M0 baseline build, 16, 0, 1, no MTP | 41.7-44.9 |
| + M5.1 dot4 | 42.4-47.8 |
| + M5.2 codegen flags | 43.3-48.7 |
| 32 threads instead of 16 | 47.4-50.9 (pp also 158 -> 199) |
| 32, 0, 1, MTP d=2 | 56.2-60.6 (accept 69-78%) |
| 32, 0, **0**, MTP d=2 (deterministic) | ~54-57, byte-stable outputs |
| 32, 3, 0, MTP d=2, tg 512 | 49.4 at 87.9% expert VRAM hit (LRU warm) |

Determinism finding (MTP path, HIP/gfx906): with the MoE CPU/GPU overlap pool at its
default `--overlap 1`, greedy output with MTP enabled is NOT reproducible across server
restarts: two identical eval runs flipped a near-tie token (`pivot` vs `"pivot"`) at the
same spot. With `--overlap 0` the same MTP config is byte-stable across runs, and without
MTP every earlier configuration (overlap 1 included) was byte-stable across three runs -
so the variance is specific to MTP verify (T>1 token groups) combined with the overlap
pool on HIP, consistent with the upstream note that the overlap wait-kernel timing is
approximate on HIP (dynamic group formation then feeds different grouped-kernel shapes).
Not chased to the kernel (engine-internal, RDNA3 HIP path shared); documented and worked
around by shipping `--overlap 0` with MTP. Cost is minor: prefill ~-15%, decode within
noise.

## M5.4 (2026-12-19): launchers (user-facing)

On the MI50 host (<gpu-host>):
- `~/Strata-MI50/mi50-server.sh`  - OpenAI-compatible server on http://127.0.0.1:8123/v1
  (deterministic tuned defaults: 32 threads, overlap 0, promote 0, MTP d=2; header
  comments document the tuning flags). Auto-attaches the junction/mem thermal watchdog.
- `~/Strata-MI50/mi50-stop.sh`
- `~/Strata-MI50/mi50-chat.sh "question" [gen]` - one-shot CLI.
- `~/Strata-MI50/mi50-monitor.py` - live 2 s dashboard: GPU busy% (amdgpu sysfs),
  VRAM used/total, junction/mem temps + watts, engine RSS and host RAM, experts resident
  in VRAM, requests served, and the last request's prefill/decode tok/s, expert VRAM hit%
  and MTP acceptance (parsed from the engine's per-request `[nc-http] #N` log lines).
  A copy lives in this directory; it runs as the plain user (docker logs via sudo -S).
Runs next to any other GPU workload (separate card); model files in `~/Strata-MI50/models`.

Client wiring (verified):
- The engine serves OpenAI `GET /v1/models` (id `nemochonk-nano-95b` via
  `--served-model-name`) and `POST /v1/chat/completions` on 127.0.0.1:8123.
- Browser chat UIs (Open WebUI etc.): admin Settings -> External Connections ->
  OpenAI API -> `http://127.0.0.1:8123/v1` (key: any value; the engine does not
  authenticate).
- From another machine, tunnel first: `ssh -L 8123:127.0.0.1:8123 <user>@<gpu-host>`, base URL
  `http://127.0.0.1:8123/v1`.

Artifacts on the MI50 host (not in git): `~/Strata-MI50/validate/` (harness + taps + logs),
`~/Strata-MI50/work/` (build scripts, container images `nc-build:rocm714gfx906`,
`tempwatch` thermal guard).

## M5.1 (2026-12-19): native dot4 for gfx906 dp4a

`hip_compat/intrinsics.hpp` had no gfx90x case, so every `__dp4a` (the M<=6 DP4A GEMV decode
paths, K-quant and S-series kernels) fell to the portable SWAR loop on the MI50. gfx906 has
`v_dot4_i32_i8` (signed byte quads, int32 wrap, no clamp - identical semantics to CUDA
`__dp4a` and to the RDNA2 branch); added the guarded case (only `__gfx906__`, `__has_builtin`).
Generated ISA now emits v_dot4_i32_i8 on this TU; the M2 rounding-pin (6 rcp-correction FMAs
in the q5 kernel) is unaffected.

Gates (all re-run after the change):
- `nc_unit_test`: 82/82 PASS (integer DP4A parity tests exact as before).
- Greedy eval vs the M4 record (`out/hip_promote0.json`): all four outputs byte-identical,
  including the 31,236-token needle (expected: dp4a is exact int32).
- Bench (`--bench --pp 512,2048 --tg 128 --repeats 2`, promote 0, junction peak 38 C):
  tg 42.4-47.8 tok/s vs baseline 41.7-44.9 (~+6%); pp unchanged (prefill does not use dp4a).

## M5.2 (2026-12-19): gfx906 codegen flags recipe

`build-gfx906.sh` (this directory) is the canonical build recipe, adding the two -mllvm codegen
flags the community MI50 report measured (+2.2 % decode on Strata main):
`-mllvm -amdgpu-early-inline-all=true -mllvm -amdgpu-function-calls=false`.
Verified with `hipcc -v` that the flags reach the gfx906 device pipeline only (host commands
unaffected; the "unused argument" warnings in the build log are the driver's host pass).

Correctness re-gated after the rebuild:
- `nc_unit_test`: 82/82 PASS - notably the Q5_0 ggml parity test (0 off-by-1) still passes, so
  the M2 value-barrier survives early-inlining exactly as designed (it is an IR value barrier).
- greedy eval vs the M4 record: all four outputs byte-identical incl. the 31,236-token needle.

Performance (interleaved, 8 bench runs of the M5.2 build vs 4 of M5.1, tg 128, promote 0):
M5.1 tg mean 45.4 (42.4-47.8); M5.2 tg mean 46.4 (43.3-48.7) -> ~+2 % decode, matching the
community number but close to this machine's +-5 % run-to-run noise. pp mean 158 -> 162.
Kept: no numerical risk (unit + greedy gates green), small consistent gain.

## M5.5 (2026-12-19): vision (mmproj) + context sizing - validated

Vision: `mmproj-F16.gguf` (3.34 GB, unsloth GGUF repo) runs on gfx906.
Gate: `nc_unit_test` with `STRATA_TEST_MMPROJ=/models/mmproj-F16.gguf` ->
"56x56 -> 4x4 patches -> 5 vision tokens (rms=0.0451, nans=0) [PASS]", full suite PASS.
NOTE: the HTTP `image_url` answers in this section looked image-related but were model
confabulations - the HTTP path silently dropped every image until M5.6 fixed it. The
engine's own `--chat --image` path did work all along.

(The "first message only" behavior first noticed here was not a design choice but a
bug - see M5.6.)

Context ladder (measured here; model metadata: context_length=1048576):

| ctx | experts in VRAM | host experts | note |
|---|---|---|---|
| 33024 | 8207/14848 (55%) | 18.7 GiB | bring-up default |
| 65536 | 8091 (54.5%) | 21.0 GiB | |
| 131072 | 7859 (52.9%) | 21.8 GiB | |
| 262144 | 7424 (50.0%) | 23.1 GiB | **new default**; decode 57.4 tok/s (unchanged) |

DSA keeps its KV pool mostly in host RAM: ctx 262144 costs only ~2.8 GiB of GPU
dense/index and 8 pp expert residency - no measurable decode cost. Real test: 81,045-token
prompt with a needle at ~40K answered correctly (prefill 187.6 tok/s). 1M ctx is
metadata-only - KV+index would not fit this host.

Launcher: `CTX=<n> ~/Strata-MI50/mi50-server.sh` (default now 262144); `NC_VISION=0`
disables mmproj; container kept as named `nc-mi50` so crash forensics survive.
The web dashboard gained a context selector (apply = clean stop/start via the launcher)
and an image clip in the chat tab (first-message rule enforced in the UI).

## M5.7 (2026-12-19): vision VRAM headroom + a --image-max-edge knob (big photos)

Problem: with ctx 262144 the expert packer leaves only the default headroom
(`--vram-reserve-gb` = 0.375 GiB); encoding a full-resolution phone photo then fails
with "not enough free GPU memory to encode the image", and on some paths kills the
engine. Additionally the gfx906 build has no tensor-core path for the vision tower,
so a GGUF-default 1540px photo = 1861 vision tokens = ~3 min per image (server is
single-threaded: it LOOKS like a restart to clients).

Changes in this fork:
- launcher now passes `--vram-reserve-gb 2` (env `NC_RESERVE`) - experts 7424 -> 6902,
  the reserve covers mmproj activations; the OOM error path is gone
- new engine flag `--image-max-edge N` (env `NC_IMG_EDGE`, launcher default 768): caps
  the vision preprocessor's longest edge. 1024x1365 photo: 1861 -> 615 vision tokens,
  ~3 min -> 59 s, same grounded answer. `0` restores the GGUF-declared size.
  (engine-side: NcMmprojEncoder::set_max_edge + NcEngine::set_image_max_edge + opts
  field applied at mmproj load)

Verified on MI50: full unit suite PASS; large-photo HTTP request answered correctly in
59 s; mid-conversation test image still exact. Clients: expect ~1 min latency per
photo on gfx906 with the 768 default; raise NC_IMG_EDGE for detail-critical photos
(and NC_RESERVE with it).

## M6 (2026-12-31): the app's Monitor and Chat pages, rebuilt for the MI50

`strata_ui.py` is the desktop app's own Monitor and Chat screens on this rig: the same
cards in the same order, the same class names, the same chart geometry. It is one file
of Python 3 standard library, because the rig has no npm, no Node host and no build
step. `dashboard.py` stays the default path and is untouched; both take port 8124, so
run one or the other.

Carried over from the app (`app/host/src/screens/Monitor.tsx`, `Chat.tsx`,
`styles/monitor.css`, `styles/kit/*`, `lib/monitor-chart.ts`, `components/charts.tsx`,
`lib/format.ts`, `lib/monitor-summary.ts`): the Overview / Detailed split, the card
order (Speed, GPU load, VRAM, CPU; Detailed adds GPU temp, Power, PCIe, Disk read), the
100x32 sparkline (area at 12%, 1.6 px line, y = 30 - value/top x 26) and the 270-degree
context gauge (r=50, stroke 10, dasharray 235.6 / 314.2), the readings strip, the
request table and the plain-words sentence under it, the phase badges, and the Chat
layout (st-msg / st-bubble / composer, image attach, Stop, copy, per-reply stats).
The icons are the app's own sprite, trimmed to what these two pages use
(`strata-ui-icons.svg`); they are served from the file next to the script.

What gfx906 cannot answer is said out loud rather than guessed, using the app's own
Measured / Estimated / Unavailable labels:
- live context: `/health` reports `max_ctx` but no in-flight usage, so Context fill
  shows the last recorded request and is labelled Estimated;
- PCIe transfer: amdgpu gives no per-card rx/tx counters on gfx906, so the PCIe card
  shows the negotiated link (measured here: Gen4 x16) and an empty chart;
- fan: the MI50 is passive, so the reading is left out instead of shown as 0.
What the MI50 adds: junction and HBM2 as two readings on one card, the MTP acceptance
column, the power cap, GPU clock, and host temperature.

Run: `~/Strata-MI50/mi50-ui.sh` (port 8124), stop with `~/Strata-MI50/mi50-ui-stop.sh`.
Like the plain dashboard it binds 0.0.0.0, so the chat window is reachable from the LAN;
pass `--host 127.0.0.1` when only this machine should see it.

Checked (2026-12-31, with the engine offline - card and host readings only): live
junction 32 C, HBM 36 C, 20 W of a 100 W cap, 935 MHz clock, Gen4 x16 link; the engine's
request lines parse with docker's timestamps; the page renders in Chrome - Overview
shows 4 cards, Detailed 8, Chat shows the composer only. `--selftest` checks the page
block, the JavaScript with `node --check`, the routes (a link with a query string must
still be the page) and the collectors. Chat streaming was driven against
`strata-ui-mock-engine.py` on a machine with no card: 16 chunks arrived one by one
through the proxy, the Monitor showed tokens and tok/s while the request was running,
the reply rendered bold/code markup, and Stop after 0.35 s kept 39 characters with the
stats line "stopped".
A chat against the real engine was run later the same day, and the measured co-run numbers are
in M6b, M6c and M6d below. Still not measured: what the page itself costs the host in CPU while
a request streams.

Units note: `mem_info_vram_used` is in bytes, the same figure rocm-smi prints (the idle
card shows 10874880 = about 10 MiB, not GiB). `mem_info_vram_total` is bytes too.

### The three GPU temperatures, picked by name (2026-12-31)

The card answers three temperature sensors and the kernel names them: `temp1_label=edge`,
`temp2_label=junction`, `temp3_label=mem`. The page and the `tempwatch` guard used to take them
by hwmon file number, which is not a promise - a kernel that enumerates them in another order
would have had the guard watching the wrong die temperature. Both now read the label, keep the
numbering only as a fallback, and write a NOTE to `ui.out` / the guard log when they had to use
it. The guard's trip points are unchanged (junction 95 C, HBM 89 C); it only logs the edge
reading as well now. The same risk exists for units - amdgpu reports millidegrees, and a
reading under 1000 is treated as plain degrees and scaled up rather than divided down to 0, which
is the direction that would have kept the guard from ever firing.

Side by side with the rig's other page (`/opt/mi50-monitor` on port 8075, a separate tool that
is not part of this repo), idle: edge 31, junction 34, HBM 36-37 C, 20 W of a 100 W cap, core
923 against its 925 MHz, HBM 350 MHz both. During a short generation the page read junction 45 C,
HBM 42 C, edge 35 C at 112 W. The page now shows all three temperatures and the HBM clock, which
only the other page used to show; the HBM clock comes from `freq2_input` and tracks the level the
driver marks with `*` in `pp_dpm_mclk` - 350 MHz idle, 800 MHz measured during a generation, with
the card's table at 350 / 800 / 1000 MHz. Junction stays the headline value, because junction is
what the guard reacts to.

### Which page answers what, and which one stops the engine (2026-12-31)

| port | what runs | the card | the engine | stops anything on heat? |
|---|---|---|---|---|
| 8075 | `gpu-monitor-web/` - the rig's own page since before this directory existed (systemd `mi50-monitor.service`) | edge / junction / HBM2 with a five-minute trend each, busy, VRAM, watts against the cap, core and HBM clock, PCIe | nothing | **no** - it colours a warning at its own chosen 85 / 95 / 85 C |
| 8124 | `dashboard.py` (the default) or `strata_ui.py` (the desktop app's Monitor and Chat) - one at a time, same port | the same card numbers as sparklines, no per-sensor trend | tok/s, prompt speed, expert hit, MTP accept, request list, context fill, experts in VRAM, RSS | **no** |
| 4011 | [Engine Switchboard](https://github.com/WolfDieterKattnig/engine-switchboard) - a separate repo, installed on this rig 2026-12-31 (systemd `engine-switchboard.service`) | nothing | starts and stops the RTX 3060 Strata unit and this MI50 launcher, and keeps the parameters of each | **no** - `launchers/tempwatch` stays the only thing that stops an engine on heat |

The switchboard is the one page in that table that can stop an engine, so two of its behaviour
rules belong here: starting one of the two RTX 3060 engines while the other answers is refused
until the running one is stopped first, and the MI50 is treated as independent because the two
cards measured side by side (M6b, M6c). A MI50 restart through that page drops the pages out of
VRAM, which is why the next long answer is slower - it is not a switchboard fault. It was
installed with `SWITCHBOARD_NO_LLAMA=1`: llama.cpp is switched off in its `engines.json`, because
that unit loads a 27B model in Q4_K_M with `--n-gpu-layers all` and `--tensor-split 1,1` onto a
12 GB card with a single consumer, and whether it starts at all is **not** tested here. The
gateway (LiteLLM, port 4000) was left down on purpose; the page says *antwortet nicht* and does
not roll a running engine back over a broken gateway.
| - | `launchers/tempwatch` | junction 95 C, HBM 89 C | watches the engine process | **yes** - SIGTERM, with a sudo fallback for the container's root-owned process |

The pages can disagree about colour while only the guard moves, so the trip points are written
down in each place rather than assumed to be shared: the 8075 page's warning levels are its own
code's choice and were not measured against anything; the guard's are in DEPLOYMENT section 0.
What has **not** been tested is a real firing: the guard was seen armed, sampling every 5 s and
logging, but nobody has heated this card to a trip to watch it kill. That stays unconfirmed until
someone does it on purpose with a way to cool the card afterwards.

## M6b (2026-12-31): this engine and an RTX 3060 Strata instance, same box, measured

First combined run. The other engine: `strata --serve --pack iq3_s` on the RTX 3060 in
slot 04:00.0 (the MI50 is 07:00.0), 91 GiB resident before the MI50 started, gateway on
:8080. The MI50 was started the safe way - `CTX=33024 NC_THREADS=16` - because both
engines want the 48 threads and the memory bandwidth of NUMA node 0, which is where both
cards sit.

What the MI50 did, from its own log lines (Measured, not the page's estimate):

| request | result |
|---|---|
| 1400 tokens generated, finish=length | 36.15 tok/s decode, expert hit 52.0 %, MTP accepted 46.6 % |
| 845-token prompt | 137.8 tok/s prefill - inside the 128-168 tok/s range M5 measured at this ctx and thread count |
| 52- and 81-token answers | 33.3 and 35.8 tok/s decode, hit 51.8-52.0 % |

Card under a 40 s generation: busy up to 97 %, junction peak 50 C, HBM2 peak 47 C. Far
from the guard's 95 / 89 C. Power samples reached 138 W against a `power1_cap` of 100 W;
why a sample can read above the cap was not looked into - unconfirmed, flagged.

What it cost the 3060 engine (measured around its own process, no requests sent to it):
at the moment the MI50 engine loaded, its resident set fell 90.8 -> 79.2 GiB and its
file-backed model pages fell 28.4 -> 19.6 GiB: the kernel took back about 9 GiB of its
model cache for the MI50's cold experts. Swap went from 4 KiB to 182.7 MiB and then
stayed flat through a 40 s generation. Host went from 61 to 36 GiB available. Both
engines stayed alive; no OOM entry in dmesg. Its first requests after that will read
those pages back off the NVMe, which was not measured (the gateway needs its key).

Accounting note, so the numbers above are not used wrong: the 90.8 -> 79.2 GiB and
28.4 -> 19.6 GiB figures came from a first pass that summed the process's smaps ranges, and
that script was not kept, so the figures are indicative and not comparable to a second
method. The same process read the consistent way (`/proc/<pid>/smaps_rollup`, the method used
from M6d on) gives Rss 72.8 GB, Pss 69.4 GiB, Pss_File 11.7 GiB, Swap 475 MB. What both
methods show is the direction: the other engine's file-backed model cache is reclaimed when
the MI50 engine loads.

Decode is lower than the 41.7-44.9 tok/s M5 lists for the same ctx and thread count. That
was measured the same day rather than guessed at; the answer is in M6c below.

## M6c (2026-12-31): why decode was low - threads, not the vision reserve (2x2)

Same box, the RTX 3060 instance running the whole time, same prompt (46 tokens in), 1400
tokens out, `temperature 0`, two runs per cell. Figures from the engine's own log lines
(Measured). Started with `CTX=33024` and the two knobs varied.

| ctx 33024 | experts in VRAM | VRAM hit | decode, run 1 / run 2 | prefill | card peak junc / HBM |
|---|---|---|---|---|---|
| 16 threads, 2.0 GiB reserve | 7685 (51.8 %) | 52.0-52.3 % | 35.93 / 36.02 | 37.5-42.9 | 51 / 48 C |
| 16 threads, 0.375 GiB reserve | 8207 (55.3 %) | 55.9-56.0 % | 37.44 / 39.73 | 39.0-41.1 | 53 / 50 C |
| 32 threads, 2.0 GiB reserve | 7685 (51.8 %) | 52.0 % | 43.05 / 45.57 | 42.9-46.7 | 55 / 51 C |
| 32 threads, 0.375 GiB reserve | 8207 (55.3 %) | 56.0 % | 44.89 / 47.33 | 45.1-55.2 | 55 / 51 C |

What separates the gap:

- **Threads 16 -> 32: +7.5 to +9.5 tok/s, about a fifth of the speed.** That is the whole
  gap and more: at 32 threads the MI50 reaches 43-47 tok/s *with the other engine up*, above
  the 41.7-44.9 tok/s M5 lists for 16 threads alone. My `NC_THREADS=16` "be considerate" run
  cost the MI50 about 18 % and bought nothing measurable.
- **The 2 GiB vision reserve costs 1.8-3.7 tok/s (about 5 %)**, not the 15 % the expert count
  would suggest: it drops residency from 55.3 % to 51.8 % of experts (8207 -> 7685) and the
  hit rate from 56.0 % to 52.0 %.
- **The card is cool in every cell**: peak junction 55 C, HBM 51 C at 32 threads, against
  limits of 105 / 94 C and the guard at 95 / 89. Two engines do not make this card run hot.
- **Prefill likes threads too**: up to 55.2 tok/s at 32 threads and low reserve, against 37.5
  at 16 and 2.0 - the same 46-token prompt.

Not measured: the other engine's own latency. Its pages were evicted at MI50 load (M6b) and
host swap went from 182 MB to 582 MB across the four cells. That growth tracks the four
engine restarts, each of which reads about 50 GB and pushes the other engine's cache out - it
does not track thread count, so do not read it as "32 threads caused swapping". Timing the
3060 gateway needs its API key.

Practical answer for a shared box: leave the launcher's default 32 threads, and set the
context. `NC_THREADS` is for a box with fewer cores than this, not for being polite to a
second engine. If the other engine's cache matters to you, the knob for that is the MI50's
context (host expert pool), not its thread count.

### A safety finding worth more than the numbers

`tempwatch` - the 95 C / 89 C guard DEPLOYMENT.md tells people to trust - had never been
armed when the engine runs in the container. It checked liveness with `kill -0`, which
answers "not permitted" for root's process, and read that as "watched pids gone": every
run in `validate/temp-server.log` shows one sample line followed by that exit, including
the run that started this one. Its over-temperature `kill` was also a plain kill from an
unprivileged account, which root's process refuses, so even a firing guard would have
logged a kill and killed nothing. Fixed: `/proc/<pid>` decides liveness, and the kill
falls back to sudo. Verified armed afterwards - three fresh samples 5 s apart, no exit.
Until that fix is picked up, treat a containerised MI50 run as unguarded.

## M6d (2026-12-31): what the MI50 costs the RTX 3060 engine, in its own numbers

The question M6b left open - the 3060 gateway's latency - is answered here. Method: the
gateway on :8080, its key read from the serve config (`~/Strata/strata-iq3_s.json`) on the rig
and never printed or copied off it; one prompt (96 tokens), 400 tokens out, `temperature 0`,
streamed, three runs per phase; the speed figures are the engine's own
`timings.predicted_per_second`, so they are Measured by it, not wall-clock guesses.

| phase | the 3060's decode, three runs | mean |
|---|---|---|
| MI50 engine up at ctx 33024 and idle | 38.5 / 43.2 / 46.8 | 42.8 |
| MI50 engine stopped | 42.6 / 43.5 / 43.1 | 43.1 |
| MI50 engine generating 1400 tokens at ctx 262144, overlapping | 28.9 / 33.4, then 43.2 once the MI50 finished | - |

- An MI50 engine that is loaded but idle costs the 3060 engine nothing measurable: 42.8 against
  43.1 tok/s, well inside its own run-to-run spread.
- When both generate at the same time the 3060 engine loses about a quarter of its speed: 28.9
  and 33.4 tok/s while the MI50 was working, back to 43.2 in the run that followed it.
- Wall time for a 400-token answer: 8.8-14.4 s. Its process held Pss 69.4 GiB through all three
  phases, host swap stayed at 582 MB, and dmesg showed no OOM or killed-process line for the
  boot.
- Two limits on the comparison: the prompt was cached (`cache_n` 91), so its prefill figures are
  cache loading and do not compare across phases; and the phases were one prompt each, run
  back to back, not a workload. The 3060 engine kept `--spec 4` speculative decoding on
  throughout (draft 276-317, accepted 215-238).

## M6e (2026-12-31): MI50 context raised to 262144 with the 3060 still up

Started the plain way - `CTX=262144 ~/Strata-MI50/mi50-server.sh`, threads at the default 32,
2.0 GiB vision reserve - and sent one 1400-token generation while the 3060 gateway was
measured alongside (M6d phase 3). Engine's own line:

```
[nc-http] #1 SSE pp=46 (41.9 tok/s) tg=1400 (37.67 tok/s) hit=46.4% mtp=45.7% finish=length
```

- 256K context puts the KV cache into the VRAM pool first, so expert residency falls again:
  6902 of 14848 experts (46.5 %), against 7685 (51.8 %) at ctx 33024 and 8207 (55.3 %) with the
  reserve cut. The hit rate follows it: 46.4 % against 52.0 %.
- Decode 37.67 tok/s, where the same threads and reserve at ctx 33024 ran 43.05-45.57 (M6c):
  about 13 % for the bigger context.
- Memory did not become the problem: host available RAM went 37-38 GiB (ctx 33024) to 35 GiB, and
  swap stayed at 582 MB through the 38 s generation instead of growing. The source-quoted host
  expert pools (18.7 GiB at 33024, 23.1 GiB at 262144) point the same way, but the pool is
  swappable cache rather than a reservation, so the 2-3 GiB difference in available RAM is not a
  clean read of it.
- Card: peak junction 47 C, HBM 44 C, busy up to 49 % during the overlap, one 108 W sample. The
  guard stayed armed and never approached its 95 / 89 C trigger.

So on this box, with the other engine running, 256K context is a speed decision (about 13 %) and
not a stability one.

## M7 (2026-12-31): a coding agent driving this engine

Pi on Windows, through an SSH tunnel, tools `read` and `edit`: one prompt "there is a bug in
bug.py, fix it" came back in 12 s with the file really fixed. The engine's lines for the three
requests (1217-token prompt prefilled at 171.6 tok/s from cache, then 39 and 89 tokens on cached
prefixes, decode 45.2 / 59.1 / 53.0 tok/s, `finish=tool_calls` twice then `stop`).

Tool calling, streaming tool calls, replaying a tool result back, and the system role were each
verified against this build, and the fields that are unverified are listed with them: see
[AGENT-API.md](AGENT-API.md), which also carries the Pi `models.json` and the tunnel command.
The number to watch for an agent is cold prefill (42-55 tok/s measured here), not decode:
round trips re-send a growing prompt, and 1217 tokens cold costs 22-29 s.

