#!/bin/bash
# Figure 6(b): LoLA-x^2 end to end. LeNet-ReLU and bootstrapping are on the branch "bootstrapping".
source "$(dirname "$0")/common.sh"
for r in 1 2 3; do run lola_r$r "$BENCH/seal_lola" 1; done
finish
