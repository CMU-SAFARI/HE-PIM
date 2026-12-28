#!/bin/bash
# Figure 5: BasisExt, MatVec, and PolyEval at 25 to 30 limbs under three DPU budgets, and the 64x64 MatVec.
source "$(dirname "$0")/common.sh"
for L in 25 26 27 28 29 30; do run kernels_$L "$BENCH/seal_paper" kernels $L 512,1024,2048; done
run convimg_30_64 "$BENCH/seal_paper" convimg 30 64 2048
finish
