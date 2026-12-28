#!/bin/bash
# Figure 4(c): 7-limb MatVec against the slices per limb. Figure 4(d): NTT throughput against batch latency.
source "$(dirname "$0")/common.sh"
for r in 1 2 3; do run kconv_7_r$r PAPER_KMAX=256 "$BENCH/seal_paper" kernels 7 512,1024,2048; done
for N in 4096 65536; do run nttscale_N$N "$BENCH/seal_nttscale" $N 3; done
finish
