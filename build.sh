#!/bin/bash
# Build SEAL with the UPMEM backend, the DPU kernels, and the benchmarks.
# Needs the UPMEM SDK in the environment (source <sdk>/upmem_env.sh). Extra arguments go to CMake.
set -euo pipefail
: "${UPMEM_HOME:?UPMEM_HOME is not set. Run: source <upmem-sdk>/upmem_env.sh}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cmake -S "$ROOT" -B "$ROOT/build" -DCMAKE_BUILD_TYPE=Release -DCOMPILE_UPMEM=ON -DUSE_UPMEM=ON \
      -DNR_TASKLETS=16 -DUPMEM_PRINT=0 -DCMAKE_INSTALL_PREFIX="$ROOT/install" "$@"
cmake --build "$ROOT/build" -j "${JOBS:-8}"
cmake --install "$ROOT/build"   # copies the DPU binaries to where the backend loads them
echo "Build complete. Benchmarks are in $ROOT/build/benchmarks."
