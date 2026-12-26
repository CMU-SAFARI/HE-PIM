#!/bin/bash
# Table 4: arithmetic operations at N = 2^16 and 25 limbs. The table reports the median pass.
source "$(dirname "$0")/common.sh"
CHAIN="INNER_BITS=59 SCALE_BITS=50"
for p in 1 2 3 4 5; do
    run ntt_p$p       $CHAIN ONLY=ntt   "$BENCH/seal_timing" 65536 25 10
    run bconv_p$p     $CHAIN ONLY=bconv "$BENCH/seal_timing" 65536 25 10
    run automorph_p$p $CHAIN HEPIM_AUTO_DPU=1 ONLY=automorph "$BENCH/seal_timing" 65536 25 200
done
# HAdd, PMul, and CMul are the prim_* rows of table5.sh.
# MRAM traffic, counted by the DPU kernels in separate runs
run mram_all       $CHAIN HEPIM_COUNT_MRAM=1 HEPIM_LC_K=64 "$BENCH/seal_timing" 65536 25 3
run mram_automorph $CHAIN HEPIM_COUNT_MRAM=1 HEPIM_LC_K=64 HEPIM_AUTO_DPU=1 ONLY=automorph "$BENCH/seal_timing" 65536 25 3
finish
