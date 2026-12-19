#!/bin/bash
# One-shot chat with NemoChonk Nano-95B Q4_K on the MI50 (deterministic tuned config).
# usage: ~/Strata-MI50/mi50-chat.sh "your question" [gen_tokens]
Q=${1:-Hello! Answer in one short sentence.}
G=${2:-128}
REPO=$HOME/Strata-MI50/work/nemochonk
MODEL=$HOME/Strata-MI50/models
sudo -S < ~/.sudo_pw docker run --rm \
  --device /dev/kfd --device /dev/dri \
  --security-opt seccomp=unconfined \
  --ulimit memlock=-1 --shm-size=8g \
  -v $REPO:/work/nemochonk \
  -v $MODEL:/models:ro \
  -e HSA_USERPTR_FOR_PAGED_MEM=0 \
  -e NC_Q="$Q" -e NC_G="$G" \
  nc-build:rocm714gfx906 \
  bash -c 'cd /work/nemochonk && ./build-gfx906/strata-nemochonk --model /models/UD-Q4_K_XL \
    --ctx 33024 --cpu-threads 32 --expert-profile off --reasoning none \
    --overlap 0 --promote 0 \
    --mtp-dir /models/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --mtp-depth 2 --mtp-adaptive 0 \
    --chat "$NC_Q" --gen "$NC_G" 2>&1 | grep -v "^\[nc\] loading\|^\[nc\] layer"'
