#!/bin/bash
# Figure 6(a): CAdd and ScalarMul on a batch of 1024 ciphertexts at 25 limbs, with row batching.
source "$(dirname "$0")/common.sh"
for r in 1 2 3; do run batch_r$r HEPIM_EW_BATCH=1 "$BENCH/seal_paper" elem 25 1024 2048; done
finish
