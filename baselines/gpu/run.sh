#!/bin/bash
# GPU baselines on an idle GPU. Usage: run.sh [latency|counters]...
#   OUT  output directory (default: out/gpu)
set -euo pipefail
cd "$(dirname "$0")"
OUT="${OUT:-$PWD/../../out/gpu}"; mkdir -p "$OUT/ncu"
PH=build/phantom/gpu_phantom CH=build/cheddar/gpu_cheddar

latency() {   # Tables 4 and 5, Figure 6(a). Cheddar level 24 holds 25 limbs.
    $PH tab2 25 > "$OUT/phantom_operations_25.csv";  $CH tab2 24 > "$OUT/cheddar_operations_lv24.csv"
    $PH kernels 25 > "$OUT/phantom_25.csv";          $CH kernels 24 > "$OUT/cheddar_lv24.csv"
    ONLY=bconv $PH kernels 25 > "$OUT/phantom_bconv_25.csv"
    ONLY=bconv $CH kernels 24 > "$OUT/cheddar_bconv_lv24.csv"
    { for r in 1 2 3; do for w in conv32 conv32_hoist; do
        REPS=20 ONLY=$w $PH kernels 25 | sed -n 's/^row/phantom_nexus,row/p'
        REPS=20 ONLY=$w $CH kernels 24 | sed -n 's/^row/cheddar,row/p'
    done; done; } > "$OUT/conv32_hoist.csv"
    # at a scale of 2^50, PolyEval on Phantom no longer decodes correctly after two rescales
    PH_SCALE_BITS=59 REPS=5 ONLY=evalmod $PH kernels 25 > "$OUT/phantom_evalmod59_25.csv"
}
counters() {  # Table 1: Nsight Compute over the measured runs only
    local M=lts__t_sector_hit_rate.pct,lts__t_bytes.sum,dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum
    local W S
    for W in prim_hadd prim_pmul prim_cmul prim_relin prim_rotate prim_hmult evalmod; do
        S=50; [ $W = evalmod ] && S=59
        PH_SCALE_BITS=$S NCU_REGION=1 REPS=1 ONLY=$W ncu --profile-from-start off --metrics $M --csv $PH kernels 25 > "$OUT/ncu/phantom_${W}_25.csv"
        NCU_REGION=1 REPS=1 ONLY=$W ncu --profile-from-start off --metrics $M --csv $CH kernels 24 > "$OUT/ncu/cheddar_${W}_lv24.csv"
    done
}
[ $# -gt 0 ] || set -- latency
for step in "$@"; do
    case $step in latency|counters) echo "== $step"; $step ;; *) echo "unknown step: $step" >&2; exit 1 ;; esac
done
