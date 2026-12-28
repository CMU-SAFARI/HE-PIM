#!/bin/bash
# Correctness: every backend operation against SEAL on the CPU, then small workloads. Takes minutes.
source "$(dirname "$0")/common.sh"
run lc_N4096   "$BENCH/seal_lc" 4096 4 1
run lc_N65536  "$BENCH/seal_lc" 65536 6 1
for t in conv evalmod nn pmshoup lazyrelin hoist deferred; do
    run "$t" "$BENCH/seal_$t"
done
finish
