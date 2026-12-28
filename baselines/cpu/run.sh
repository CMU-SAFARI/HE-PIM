#!/bin/bash
# CPU baselines on one core, with memory on the NUMA node of that core. Usage: run.sh [latency|counters|throughput|lola|lola_hoist|conv|conv_hoist]...
#   OUT   output directory (default: out/cpu)
#   CORE  core for the single-core runs (default: the first core this shell may use)
set -euo pipefail
cd "$(dirname "$0")"
OUT="${OUT:-$PWD/../../out/cpu}"; mkdir -p "$OUT/counters" "$OUT/throughput" "$OUT/conv_validation"
BIN="$PWD/build"
CORE="${CORE:-$(taskset -cp $$ | sed 's/.*: *//; s/[,-].*//')}"
one() { OMP_NUM_THREADS=1 numactl --physcpubind="$CORE" --localalloc "$@"; }

latency() {     # Tables 4 and 5, Figure 5
    for r in 1 2 3; do REPS=31 one "$BIN/cpu_paper" tab2 25 > "$OUT/operations_25_r$r.csv"; done
    for L in 25 26 27 28 29 30; do one "$BIN/cpu_paper" kernels $L > "$OUT/kernels_$L.csv"; done
}
counters() {    # Table 1. The events are those of AMD Zen 2; perf counts only the measured runs.
    local EV=cycles,instructions,ls_refills_from_sys.ls_mabresp_lcl_dram,ls_refills_from_sys.ls_mabresp_rmt_dram,ls_hw_pf_dc_fill.ls_mabresp_lcl_dram,ls_hw_pf_dc_fill.ls_mabresp_rmt_dram,l2_pf_miss_l2_l3,l2_pf_miss_l2_hit_l3,l2_pf_hit_l2,l2_cache_req_stat.ic_dc_miss_in_l2,l2_cache_req_stat.ic_dc_hit_in_l2
    local F W g; F=$(mktemp -d); mkfifo "$F/ctl" "$F/ack"
    for W in prim_relin prim_rotate prim_hmult evalmod; do
        REPS=3 ONLY=$W PERF_CTL="$F/ctl" PERF_ACK="$F/ack" one perf stat -D -1 --control "fifo:$F/ctl,$F/ack" -x, -e $EV \
            -o "$OUT/counters/${W}_25.perf" "$BIN/cpu_paper" kernels 25 > "$OUT/counters/${W}_25.csv"
    done
    # HAdd and CMul in place, without the copy of a ciphertext. They are short, so we count more runs, and each of the two
    # event groups fits in the hardware counters.
    local G=(cycles,instructions,ls_refills_from_sys.ls_mabresp_lcl_dram,ls_refills_from_sys.ls_mabresp_rmt_dram
             ls_hw_pf_dc_fill.ls_mabresp_lcl_dram,ls_hw_pf_dc_fill.ls_mabresp_rmt_dram,l2_pf_miss_l2_l3)
    for W in hadd cmul; do
        for g in 0 1; do
            REPS=101 ONLY=$W PERF_CTL="$F/ctl" PERF_ACK="$F/ack" one perf stat -D -1 --control "fifo:$F/ctl,$F/ack" -x, -e "${G[$g]}" \
                -o "$OUT/counters/${W}_25.$g.perf" "$BIN/cpu_paper" tab2 25 > "$OUT/counters/${W}_25.$g.csv"
        done
    done
    rm -r "$F"
}
throughput() {  # Section III: independent operations on 1 to 64 threads
    export OMP_PROC_BIND=close
    for op in pmul relin; do
        for T in 1 2 4 8 16 32 64; do
            if [ $T = 64 ]; then export OMP_PLACES=threads; else export OMP_PLACES=cores; fi
            "$BIN/cpu_paper" thru 25 $op $T 3
        done > "$OUT/throughput/thru_25_$op.csv"
    done
}
lola() { for r in 1 2 3; do one "$BIN/cpu_lola" 1 > "$OUT/lola_r$r.csv"; done; }
lola_hoist() {  # LoLA with hoisted linear layers, the algorithm of the PIM backend
    for r in 1 2 3; do one "$BIN/cpu_lola" 1 hoist > "$OUT/lola_hoist_r$r.csv"; done
}
conv() {        # validation of the composed MatVec at larger inputs (about 120 GB and 245 GB of memory)
    for I in 64 128; do for r in 1 2 3; do one "$BIN/cpu_paper" convimg 30 $I > "$OUT/conv_validation/convimg_30_${I}_r$r.csv"; done; done
}
conv_hoist() {  # MatVec with hoisted rotations, the algorithm of the PIM backend (same memory as conv)
    for L in 25 26 27 28 29 30; do ONLY=conv32_hoist one "$BIN/cpu_paper" kernels $L > "$OUT/conv32_hoist_$L.csv"; done
    for I in 64 128; do for r in 1 2 3; do one "$BIN/cpu_paper" convimg 30 $I hoist > "$OUT/conv_validation/convimg_30_${I}_hoist_r$r.csv"; done; done
}
[ $# -gt 0 ] || set -- latency lola
for step in "$@"; do
    case $step in latency|counters|throughput|lola|lola_hoist|conv|conv_hoist) echo "== $step"; $step ;; *) echo "unknown step: $step" >&2; exit 1 ;; esac
done
