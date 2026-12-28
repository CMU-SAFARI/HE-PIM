#!/bin/bash
# Figure 4(a) and (b): every operation in 19 data layouts, and HMult and HRot step by step.
source "$(dirname "$0")/common.sh"
for y in LC-64 LC-32 LC-16 LC-8 LC-4 LC-2 CS-1024 CS-512 CS-256 CS-128 CS-64 CS-32 CS-16 CS-8 CS-4 CS-2 LP-1 LP-5 LP-25; do
    run prim_$y ONLY=prim "$BENCH/seal_layout_study" 25 3 $y
done
for y in LC-64 LC-32 LC-16 CS-256 CS-512 CS-1024 LP-1; do
    run seq_$y ONLY=seq "$BENCH/seal_layout_study" 25 3 $y
done
# the full backend at two budgets, to validate the study
for r in 1 2 3; do for D in 1024 2048; do
    run backend${D}_r$r HEPIM_AUTO_DPU=1 "$BENCH/seal_paper" kernels 25 $D
done; done
run convert_L25 "$BENCH/seal_layout_convert" 65536 26 3   # layout conversion
finish
