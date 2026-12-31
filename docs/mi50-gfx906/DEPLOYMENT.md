# Deployment: NemoChonk Nano-95B on an AMD MI50 (gfx906)

Validated on: Ubuntu 24.04.5, Radeon Instinct MI50 32 GB, dual Xeon (48 threads, AVX2),
128 GB RAM. The same recipe applies to any gfx906 card (MI50/MI60/Vega 20) in an AMD64
Linux host. Model weights are downloaded separately; budget ~55 GB disk and ~20-45 GB
free host RAM on top of what the engine keeps in VRAM.

## 0. GPU safety (do this first)

gfx906 cards in workstations are often badly cooled. Set a power cap through sysfs
(the file lives under `/sys/class/drm/cardN/device/hwmon/hwmonM/`, resolve the card by
its PCI address or `name=amdgpu`):

    echo 100000000 | sudo tee /sys/class/drm/cardN/device/hwmon/hwmonM/power1_cap   # 100 W

`tempwatch` (in this directory) samples junction/HBM temperature every 5 s and SIGTERMs
a watched engine at junction ≥ 95 °C / HBM ≥ 89 °C:

    tempwatch /path/log.txt <engine_pid> &

MI50 hard limits: junction 105 °C, HBM 94 °C crit.

If you use one of the `mi50-*.sh` launchers: check that the guard is actually alive before
you trust a long run. Until commit 9da29cc71 it silently exited after its first sample
whenever the engine ran in the container (the container's process belongs to root, and
`kill -0` reads as "gone" from an ordinary account). `pgrep -f tempwatch` must return a
line, and `validate/temp-server.log` must keep gaining sample lines.

## 1. Host driver and docker

Ubuntu's stock `amdgpu` kernel driver is enough (no ROCm packages needed on the host).
Install docker, and either add your user to the `docker`/`render`/`video` groups, or run
the provided scripts with `sudo`. The engine runs inside the community gfx906 image:

    docker pull mixa3607/rocm-gfx906:7.14-complete      # ROCm 7.14 with gfx906 libs
    docker build -t nc-build:rocm714gfx906 -f- . <<EOF  # add the toolchain on top
    FROM mixa3607/rocm-gfx906:7.14-complete
    RUN apt-get update && apt-get install -y --no-install-recommends \
        cmake ninja-build g++ git ca-certificates && rm -rf /var/lib/apt/lists/*
    EOF

Container GPU access: `--device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined
--ulimit memlock=-1` (the `mi50-*.sh` launchers in this directory already do this).

## 2. Model weights (not in this repo)

    pip install "huggingface_hub[cli]"
    hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF \
        --include UD-Q4_K_XL/ --local-dir ~/models-nc
    hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF \
        mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --local-dir ~/models-nc

    # optional - vision projector (Pixtral-style, 3.3 GB):
    hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF mmproj-F16.gguf --local-dir ~/models-nc

Any gfx906-compatible quant works; smaller ones (Q3/IQ3) leave more HBM2 for experts.
Weights remain under their own (Mistral preview) license terms.

## 3. Build

    docker run --rm -v $PWD:/work -w /work nc-build:rocm714gfx906 \
        bash docs/mi50-gfx906/build-gfx906.sh /work

Recipe (also in that script): CMake standalone HIP build for `gfx906` plus the two
`-mllvm` codegen flags validated on MI50 hardware:

    cmake -S engine/src/nemochonk -B build-gfx906 -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DNEMOCHONK_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 -DCMAKE_PREFIX_PATH=/opt/rocm \
      -DCMAKE_HIP_FLAGS="-mllvm -amdgpu-early-inline-all=true -mllvm -amdgpu-function-calls=false"

Always run the test binary on the card after building:

    ./build-gfx906/nc_unit_test        # must end: ALL UNIT TESTS: PASS

## 4. Run

Server (OpenAI-compatible, default port 8123):

    ./build-gfx906/strata-nemochonk --model ~/models-nc/UD-Q4_K_XL \
      --ctx 262144 --cpu-threads 32 --vram-reserve-gb 2 --image-max-edge 768 --expert-profile off --reasoning none \
      --overlap 0 --promote 0 \
      --mtp-dir ~/models-nc/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
      --mtp-depth 2 --mtp-adaptive 0 --port 8123 --host 0.0.0.0 \
      --served-model-name nemochonk-nano-95b

Flag notes (full matrix in README.md, sections M5.3 and M5.5):

- `--ctx 262144` - tested ladder 33024/65536/131072/262144, all come up on 32 GB;
  262144 is the recommended default (expert residency 58% -> 50%, decode unchanged).
  Launchers take `CTX=<n>` env; the web dashboard has a context selector.
- `--mmproj <file>` - vision; images via OpenAI `image_url` data URIs, on any turn
  (image requests force a cold KV prefix - see README M5.6 for the upstream bug this
  fork fixes). In Open WebUI enable the model's Vision capability, or it sends images
  as file attachments instead.
- `--vram-reserve-gb 2` - REQUIRED with vision at large ctx: the expert packer's default
  headroom (0.375 GiB) cannot hold vision activations -> "not enough free GPU memory to
  encode the image".
- `--image-max-edge 768` - practical vision latency on gfx906 (no TC for the vision
  tower): ~600 vision tokens / ~1 min per photo instead of ~1900 / ~3 min.

- `--overlap 0` — REQUIRED with MTP for reproducible greedy output on HIP
  (the overlap pool's expert batching is timing-dependent on wave64; see README M5.3).
- `--promote 0` — static expert placement, reproducible results; `--promote 3` gives
  LRU expert promotion and better hit rates for long sessions.
- `--cpu-threads` — cold experts run on the CPU (AVX2). More threads, faster decode;
  share politely with other engines (32 of 48 threads here).

Ready-made launchers for an Ubuntu host (paths for our box — adapt):
`mi50-server.sh`, `mi50-chat.sh`, `mi50-stop.sh`, `mi50-dashboard.sh`, `mi50-ui.sh` and
`mi50-ui-stop.sh` (all in this directory; they mount the repo + model dir into the
container and attach the thermal watchdog automatically).

Sharing the box with another engine (measured in README.md, M6b and M6c): start with
`CTX=33024 ~/Strata-MI50/mi50-server.sh` and **leave the threads at the default 32**.
Cutting them to 16 cost the MI50 about 18 % of its decode speed and did not ease the memory
pressure at all. `NC_THREADS` is for a host with fewer than about 24 threads; the knob that
controls pressure from a shared box is the MI50's context, not its thread count.

## 5. Clients

- Any OpenAI client **on the rig**: `http://127.0.0.1:8123/v1`, model `nemochonk-nano-95b`.
  The launcher publishes it on loopback only (`-p 127.0.0.1:8123:8123`), and that is where it
  should stay: the engine checks no key at all (verified by reading `nc_http_server.hpp` - there
  is no Authorization check in it), so a LAN address on it is an open endpoint.
- From another machine: `ssh -N -L 18123:127.0.0.1:8123 user@host`, then base URL
  `http://127.0.0.1:18123/v1`.
- Open WebUI (host networking): Settings → External Connections → OpenAI API →
  `http://127.0.0.1:8123/v1` → Model List → pick `nemochonk-nano-95b`.
- Coding agents (Pi verified end to end: 12 s for a read-and-edit fix): the `models.json`, the
  tunnel and the verified/verified-not matrix of what this endpoint supports are in
  [AGENT-API.md](AGENT-API.md).

## 6. Watch it

- `mi50-monitor.py` — terminal dashboard (GPU busy/VRAM/temps/power, engine RSS,
  per-request tok/s, expert hit %, MTP acceptance).
- `gpu-monitor-web/` — the card-only web page the rig has run on port 8075 since before this
  directory existed (systemd `mi50-monitor.service`; the unit is kept at
  `launchers/mi50-gpu-web.service`). Taken in unmodified, with the file hashes recorded next to
  it, so the tree says what the machine runs. It warns and never stops anything.
- `dashboard.py` — web dashboard + chat window on port 8124 (stdlib only, Python 3):
  metrics auto-refresh every 2 s; the chat is proxied server-side, so no CORS setup.
- `strata_ui.py` — the desktop app's Monitor and Chat pages on the same port (opt-in:
  run it instead of `dashboard.py`, never beside it). Start with `mi50-ui.sh`, stop with
  `mi50-ui-stop.sh`; what carries over and what gfx906 cannot report is in README.md, M6.
  Bind scope is your choice; it has no authentication - keep it on a trusted LAN
  (we bind it to the LAN IP, matching how the rest of the rig is exposed).

## 7. Known limitations (honest list)

- one GPU; no multi-gpu/peer testing on gfx906 (the code path exists, untested here)
- grouped MXFP4 tensor-core kernels are CUDA-only and compiled out on gfx906 (the engine
  selects that correctly); a dot4-based grouped path is future work
- MTP + `--overlap 1` is not reproducible on HIP (see M5.3); use `--overlap 0`
- the web dashboard and launchers assume one MI50 at PCI 0000:07:00.0 (path auto-resolve
  falls back to scanning PCI classes); adapt if your topology differs
- performance is power/copy-bound: at 100 W the card never exceeds ~60 °C in our runs;
  lifting the cap is possible (`power1_cap_max` = 178 W) - only do so with adequate
  cooling, and keep the tempwatch guard running regardless
