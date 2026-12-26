#!/bin/bash
# Table 5, and HAdd, PMul, and CMul of Table 4: 25 limbs, 2048-DPU budget. The tables report the median run.
source "$(dirname "$0")/common.sh"
for r in 1 2 3; do
    run kernels_r$r "$BENCH/seal_paper" kernels 25 2048
    run hrot_r$r HEPIM_AUTO_DPU=1 "$BENCH/seal_paper" kernels 25 2048   # HRot with the automorphism on the DPUs
done
finish
