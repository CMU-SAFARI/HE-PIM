#!/bin/bash
# Correctness: every backend operation against SEAL on the CPU, then the per-operation tests. Takes minutes.
source "$(dirname "$0")/common.sh"
run lc_N4096   "$BENCH/seal_lc" 4096 4 1
run lc_N65536  "$BENCH/seal_lc" 65536 6 1
for t in negate addition subtraction mult pmult cmult reduce ntt automorph bconv bconv_md relin rotate conv evalmod nn \
         bootstrap pmshoup lazyrelin hoist deferred; do
    run "$t" "$BENCH/seal_$t"
done
finish
