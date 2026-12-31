#!/bin/bash
# MI50 NemoChonk Nano-95B (Q4_K) server -> http://127.0.0.1:8123/v1
# Runs on its own GPU (separate from any other engine; ~20 GiB host RAM + up to
# 32 CPU threads for cold experts).
#
# Tuning (edit below; container paths are /models):
#   --overlap 0   deterministic expert execution on HIP (docs/mi50-gfx906 README M5.3)
#   --promote 0   static expert placement => reproducible greedy output
#   --promote 3   LRU expert promotion => better hit rate for long/mixed sessions
#   remove the three mtp flags for strict base decoding (no speculation)
REPO=$HOME/Strata-MI50/work/nemochonk
MODEL=$HOME/Strata-MI50/models
# Context window: CTX=65536 ~/Strata-MI50/mi50-server.sh   (model metadata allows 1M;
# the ceiling is VRAM - every 32K of ctx costs KV and pushes ~800 experts to host RAM.
# Tested-safe values (see docs/mi50-gfx906 README M5.5): 33024 (default), 65536, 131072.
CTX=${CTX:-262144}
# CPU threads for the cold-expert AVX2 path. 32 is what the M5 notes measured; when
# another engine shares this host, lower it (NC_THREADS=16): the box has 48 threads and
# both engines want the memory bandwidth of the NUMA node the card sits on.
THREADS=${NC_THREADS:-32}
# VRAM headroom per GPU for vision encoding activations (mmproj scratch). The engine
# default (0.375 GiB) is too small for phone-resolution photos -> "not enough free GPU
# memory to encode the image". 2 GiB covers ~1024x1365; raises to 3 for bigger.
RESERVE=${NC_RESERVE:-2.0}
# Photo longest-edge cap for vision: gfx906 has no tensor-core path for the vision
# tower, so full-res (1540px = ~1861 vision tokens = ~3 min) is impractical. 768 keeps
# good OCR/scene quality at ~1 min. NC_IMG_EDGE=0 restores the GGUF default.
EDGE=${NC_IMG_EDGE:-768}
# Vision (mmproj): on by default when the file exists; NC_VISION=0 to disable.
MM=""
if [ "${NC_VISION:-1}" = "1" ] && [ -f "$MODEL/mmproj-F16.gguf" ]; then
  MM="--mmproj /models/mmproj-F16.gguf"
fi
if curl -s -m 3 http://127.0.0.1:8123/health >/dev/null 2>&1; then
  echo "already running: http://127.0.0.1:8123  (stop: ~/Strata-MI50/mi50-stop.sh)"; exit 0
fi
sudo -S < ~/.sudo_pw docker rm -f nc-mi50 >/dev/null 2>&1
CID=$(sudo -S < ~/.sudo_pw docker run -d --name nc-mi50 \
  --device /dev/kfd --device /dev/dri \
  --security-opt seccomp=unconfined \
  --ulimit memlock=-1 --shm-size=8g \
  -v $REPO:/work/nemochonk \
  -v $MODEL:/models:ro \
  -p 127.0.0.1:8123:8123 \
  -e HSA_USERPTR_FOR_PAGED_MEM=0 \
  -e CTX="$CTX" -e MM="$MM" -e RESERVE="$RESERVE" -e EDGE="$EDGE" -e THREADS="$THREADS" \
  -e NC_FLAGS="--overlap 0 --promote 0 --mtp-dir /models/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --mtp-depth 2 --mtp-adaptive 0" \
  nc-build:rocm714gfx906 \
  bash -c 'cd /work/nemochonk && exec ./build-gfx906/strata-nemochonk \
    --model /models/UD-Q4_K_XL \
    --ctx $CTX --cpu-threads $THREADS --expert-profile off --reasoning none \
    $NC_FLAGS $MM --vram-reserve-gb $RESERVE --image-max-edge $EDGE \
    --port 8123 --host 0.0.0.0 --served-model-name nemochonk-nano-95b')
echo "$CID" > ~/Strata-MI50/.server_cid
echo "starting container $CID"
for i in $(seq 1 60); do
  PID=$(pgrep -f "build-gfx90[6]/strata-nemochonk" | tail -1)
  [ -n "$PID" ] && break
  sleep 2
done
[ -n "$PID" ] && setsid nohup ~/Strata-MI50/work/tempwatch ~/Strata-MI50/validate/temp-server.log $PID >/dev/null 2>&1 &
echo "thermal watchdog on pid $PID -> ~/Strata-MI50/validate/temp-server.log"
echo "wait ~60-90s, then:  curl http://127.0.0.1:8123/health"
