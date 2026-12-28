#!/bin/bash
# Build the GPU baselines. The paper uses CUDA 12.2 (12.8 for MatVec and Table 4 on Phantom) and an NVIDIA A100 (80 GB).
#   NEXUS_DIR    a checkout of https://github.com/zju-abclab/NEXUS at commit e15058c7f8 (ships the PhantomFHE copy we measure, GPL-3.0)
#   CHEDDAR_DIR  a checkout of https://github.com/scale-snu/cheddar-fhe at commit 8df8b26ce5 (MIT)
#   TOMMATH_DIR  install prefix of libtommath built with -fPIC, needed by Cheddar
set -euo pipefail
cd "$(dirname "$0")"
[ -n "${NEXUS_DIR:-}${CHEDDAR_DIR:-}" ] || { echo "Set NEXUS_DIR, CHEDDAR_DIR, or both" >&2; exit 1; }
if [ -n "${NEXUS_DIR:-}" ]; then
    cmake -S phantom -B build/phantom -DNEXUS_DIR="$NEXUS_DIR"
    cmake --build build/phantom -j "${JOBS:-8}"
fi
if [ -n "${CHEDDAR_DIR:-}" ]; then
    : "${TOMMATH_DIR:?Set TOMMATH_DIR to the install prefix of libtommath}"
    cmake -S cheddar -B build/cheddar -DCHEDDAR_DIR="$CHEDDAR_DIR" -DCMAKE_PREFIX_PATH="$TOMMATH_DIR" \
          -DCMAKE_CXX_FLAGS="-I$TOMMATH_DIR/include" -DCMAKE_CUDA_FLAGS="-I$TOMMATH_DIR/include"
    cmake --build build/cheddar -j "${JOBS:-8}"
fi
