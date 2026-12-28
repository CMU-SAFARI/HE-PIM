"""Model of the future PIM designs in Figure 7, on top of the measured latency components.

Reads the output of experiments/figure7_future.sh (sw*.csv, fast.csv, cnt.csv) and writes a file in the format of
results/future/designs.csv, which figure7.py plots. The CPU and GPU rows are copied from results/future/designs.csv.
Our own measurements are in results/future/raw.

Every design starts from the measured components of an operation and changes only what its hardware changes:
  DPU computation   software kernels, or the _fast kernels, in which every modular multiplication is one instruction
  within a limb     NTT transposes and automorphisms. They cross the host, or a network within each rank
  across limbs      key-switching digits and partial sums. They cross the host, or a network across ranks
  staging           operands, keys, and results. With ciphertexts that stay in MRAM only the final result is copied
Communication does not overlap computation, and the time to load and start kernels is excluded.

Usage: python3 analysis/design_model.py <run directory> <output csv>"""
import csv
import glob
import os
import statistics
import sys

import data

LIMBS, SLICES, N = 24, 64, 65536           # data limbs, DPUs per limb, coefficients
RANKS = LIMBS + 1                          # each limb and the special prime occupy one rank of 64 DPUs
BUSY_DPUS = LIMBS * SLICES                 # DPUs that hold data limbs
CLOCK, GPU_CLOCK = 350e6, 1.41e9           # Hz
RANK_BW = 179.2e9                          # PIMnet, send and receive, bytes/s per rank
CROSS_BW, HOST_FACTOR = 26e9, 4            # network across ranks in bytes/s, speedup of the CPU-DPU transfer
CONV64 = 317.8                             # seconds, see results/README.md
OPS = ("hmult", "conv32", "basisext", "polyeval")
CIPHERTEXT = 2 * LIMBS * N * 8             # bytes


def load(pattern):
    """median of every component over the runs of each workload, in all outputs of `seal_paper tables` that match"""
    runs, last = {}, {}
    for path in sorted(glob.glob(pattern)):
        cols, last = None, {}
        with open(path) as f:
            for line in f:
                p = line.strip().split(",")
                if p[0] == "#tab":
                    cols = ["tab"] + p[1:]
                elif p[0] == "tab":
                    r = components({k: float(v) for k, v in zip(cols, p) if k not in ("tab", "workload", "ok")})
                    runs.setdefault(p[1], []).append(r)
                    last.setdefault(p[1], []).append(r)
    if not runs:
        sys.exit(f"{pattern} has no 'tab' rows")
    medians = lambda rs: {k: statistics.median(r[k] for r in rs) for k in rs[0]}
    out = {w: medians(rs) for w, rs in runs.items()}
    for w, m in out.items():
        # host buffers and the reordering of staged data enter as their share of the CPU rearrangement in the last session
        share = medians(last[w])
        buf, reorder = (m["rearr"] * share[k] / share["rearr"] if share["rearr"] else 0.0 for k in ("rearr_buf", "rearr_stage"))
        m["intra"] = m["intra_copy"] + m["rearr_intra"]
        m["cross"] = m["cross_copy"] + m["rearr_cross"] + buf
        m["host"] = m["rearr"] - m["rearr_intra"] - m["rearr_cross"] - buf
        m["host_stage"] = reorder
    return out


def components(r):
    """latency components of one run in ms, and transferred bytes"""
    dpu = r["body_ms"] or r["launch_ms"]                          # kernel time on the slowest DPU
    setup = r["load_ms"] + r["init_ms"] + r["alloc_ms"] + r["launch_ms"] - dpu
    stage = r["stage_ms"] + r["key_ms"] + r["table_ms"]
    rearr = r["total_ms"] - r["cyc_read_ms"] - setup - dpu - stage - r["intra_ms"] - r["cross_ms"]   # CPU rearrangement
    return dict(total=dpu + stage + r["intra_ms"] + r["cross_ms"] + rearr, dpu=dpu, stage=stage, rearr=rearr,
                intra_copy=r["intra_ms"], cross_copy=r["cross_ms"], rearr_intra=r["rearr_intra_ms"], rearr_cross=r["rearr_cross_ms"],
                rearr_buf=r["rearr_buf_ms"], rearr_stage=r["rearr_stage_ms"], copy_ms=r["stage_ms"], copy_b=r["stage_b"],
                intra_b=r["intra_b"] / 2 + r["perm_b"], cross_b=r["cross_b"], route_b=r["route_b"], mul=r["mul_ops"])


def designs(op, sw, fast, cnt):
    """latency in ms of the designs of Figure 7, each building on the one before it"""
    m = sw[op]
    network = lambda b: b / (RANK_BW * RANKS) * 1e3               # all ranks in parallel
    cross_b = LIMBS * LIMBS * N * 8 if op == "basisext" else m["cross_b"]   # one pass of the partial sums
    pimnet = 2 * network(m["intra_b"]) + m["cross"] + m["stage"] + m["host"]
    copy_bw = m["copy_b"] / m["copy_ms"]                          # bytes per ms
    benes = network(m["intra_b"] + m["route_b"]) + cross_b / CROSS_BW * 1e3 + CIPHERTEXT / copy_bw / HOST_FACTOR + m["host"] - m["host_stage"]
    # the _fast kernels keep one instruction per multiplication, which the last three designs do not count
    ideal = fast[op]["dpu"] - cnt[op]["mul"] / BUSY_DPUS / CLOCK * 1e3
    return {"PIM": m["total"], "Net": m["dpu"] + pimnet, "Mul": fast[op]["dpu"] + pimnet, "Benes": fast[op]["dpu"] + benes,
            "Ideal": ideal, "Clock": ideal * CLOCK / GPU_CLOCK, "2x": ideal * CLOCK / GPU_CLOCK / 2}


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sw, fast, cnt = (load(os.path.join(sys.argv[1], n + ".csv")) for n in ("sw*", "fast", "cnt"))
    per_op = {op: designs(op, sw, fast, cnt) for op in OPS}
    with open(data.path("future", "designs.csv")) as f:
        lines = [l for l in f if not l.startswith("#")]
    paper = list(csv.DictReader(lines))
    with open(sys.argv[2], "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(paper[0].keys())
        for r in paper:
            d = r["design"]
            if d in per_op["hmult"]:
                s = [per_op[op][d] / 1e3 for op in OPS]
                s.append(CONV64 * per_op["conv32"][d] / per_op["conv32"]["PIM"])
                out.writerow([d, r["kind"]] + [f"{x:.6g}" for x in s])
            else:
                out.writerow(r.values())
    print("written", sys.argv[2])


if __name__ == "__main__":
    main()
