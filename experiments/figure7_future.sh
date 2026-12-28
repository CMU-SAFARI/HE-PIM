#!/bin/bash
# Figure 7: the measurements behind the model of future PIM designs (§VII), at 25 limbs and a 2048-DPU budget.
# Then run: python3 analysis/design_model.py <this output directory> <designs.csv>
source "$(dirname "$0")/common.sh"
T="HEPIM_AUTO_DPU=1 HEPIM_COUNT_CYCLES=1"
run sw $T "$BENCH/seal_paper" tables 25 2048 5
# Kernels that replace every modular multiplication (_fast) and also every modular addition (_fn) or every MRAM access (_fnd)
# with one instruction or none. Their results are wrong, and only their time is used.
export TIMING_ONLY=1
run fast $T HEPIM_BIN_SUFFIX=_fast "$BENCH/seal_paper" tables 25 2048 5
run fn   $T HEPIM_BIN_SUFFIX=_fn   "$BENCH/seal_paper" tables 25 2048 5
run fnd  $T HEPIM_BIN_SUFFIX=_fnd  "$BENCH/seal_paper" tables 25 2048 5
unset TIMING_ONLY
run cnt HEPIM_AUTO_DPU=1 HEPIM_COUNT_OPS=1 HEPIM_BIN_SUFFIX=_cnt "$BENCH/seal_paper" tables 25 2048 1   # number of modular operations
# Layout study under each design (§VII-A)
for y in LC-64 LC-32 LC-16 CS-256 CS-512 CS-1024 LP-1; do
    for v in "" _fast; do
        TIMING_ONLY=$v
        run layout${v}_seq_$y  HEPIM_COUNT_CYCLES=1 HEPIM_BIN_SUFFIX=$v ONLY=seq  "$BENCH/seal_layout_study" 25 3 $y
        run layout${v}_prim_$y HEPIM_COUNT_CYCLES=1 HEPIM_BIN_SUFFIX=$v ONLY=prim "$BENCH/seal_layout_study" 25 3 $y
    done
done
finish
