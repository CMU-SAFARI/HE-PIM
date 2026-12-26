#!/bin/bash
# DPU cycles of one 64-bit and one 32-bit modular multiplication, with the backend's own arithmetic.
set -euo pipefail
: "${UPMEM_HOME:?UPMEM_HOME is not set. Run: source <upmem-sdk>/upmem_env.sh}"
cd "$(dirname "$0")"
D=../../SEAL/native/src/seal/upmem/support
dpu-upmem-dpurte-clang -O3 -fno-jump-tables -DNR_TASKLETS=16 -I$D -o modmul.dpu modmul_dpu.c
gcc -O2 modmul_host.c -o modmul_host $(dpu-pkg-config --cflags --libs dpu)
./modmul_host ./modmul.dpu 200
