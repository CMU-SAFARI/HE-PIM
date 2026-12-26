#!/bin/bash
# Build the CPU baseline against unmodified Microsoft SEAL 4.1.2.
#   SEAL_DIR  a checkout of SEAL: git clone -b v4.1.2 https://github.com/microsoft/SEAL
set -euo pipefail
: "${SEAL_DIR:?Set SEAL_DIR to a checkout of Microsoft SEAL v4.1.2}"
cd "$(dirname "$0")"
B="$PWD/build"
cmake -S "$SEAL_DIR" -B "$B/seal" -DCMAKE_BUILD_TYPE=Release -DSEAL_BUILD_DEPS=OFF -DSEAL_USE_MSGSL=OFF -DSEAL_USE_ZLIB=OFF \
      -DSEAL_USE_ZSTD=OFF -DSEAL_USE_INTEL_HEXL=OFF -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_INSTALL_PREFIX="$B/install"
cmake --build "$B/seal" -j "${JOBS:-8}"
cmake --install "$B/seal"
FLAGS="-O3 -DNDEBUG -std=c++17 -I$B/install/include/SEAL-4.1"
"${CXX:-g++}" $FLAGS -fopenmp cpu_paper.cpp -L"$B/install/lib" -lseal-4.1 -o "$B/cpu_paper"
"${CXX:-g++}" $FLAGS -pthread cpu_lola.cpp -L"$B/install/lib" -lseal-4.1 -o "$B/cpu_lola"
echo "Built $B/cpu_paper and $B/cpu_lola"
