#!/bin/bash
# Build SEAL with the UPMEM backend, the DPU kernels, and the bootstrapping programs. NTL_DIR is the NTL installation.
# With BACKEND=cpu, build the CPU baseline instead, which needs no UPMEM SDK.
# Needs the UPMEM SDK in the environment (source <sdk>/upmem_env.sh). Extra arguments go to CMake.
set -euo pipefail
: "${NTL_DIR:?Set NTL_DIR to the installation directory of NTL}"
if [ "${BACKEND:-upmem}" = cpu ]; then
    DIR=build-cpu; UPMEM=OFF
else
    : "${UPMEM_HOME:?UPMEM_HOME is not set. Run: source <upmem-sdk>/upmem_env.sh}"
    DIR=build; UPMEM=ON
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cmake -S "$ROOT" -B "$ROOT/$DIR" -DCMAKE_BUILD_TYPE=Release -DCOMPILE_UPMEM=$UPMEM -DUSE_UPMEM=$UPMEM \
      -DNR_TASKLETS=16 -DUPMEM_PRINT=0 -DNTL_DIR="$NTL_DIR" -DCMAKE_INSTALL_PREFIX="$ROOT/install-$DIR" "$@"
cmake --build "$ROOT/$DIR" -j "${JOBS:-8}"
cmake --install "$ROOT/$DIR"   # copies the DPU binaries to where the backend loads them
echo "Build complete. Programs are in $ROOT/$DIR/nexus."
