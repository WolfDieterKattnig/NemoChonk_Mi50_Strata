#!/bin/sh
# Canonical gfx906 build recipe for the standalone NemoChonk engine (inside nc-build:rocm714gfx906).
# The two -mllvm flags are the gfx906 codegen recipe validated in docs/OLDER_GPUS.md / the community
# MI50 report (measured +2.2% decode on Strata main); correctness is re-gated by nc_unit_test.
REPO=${1:-/work/nemochonk}
cmake -S $REPO/engine/src/nemochonk -B $REPO/build-gfx906 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DNEMOCHONK_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_HIP_FLAGS="-mllvm -amdgpu-early-inline-all=true -mllvm -amdgpu-function-calls=false" &&
cmake --build $REPO/build-gfx906 -j"$(nproc)"
