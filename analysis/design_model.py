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
    """the components of every run of each workload, in all outputs of `seal_paper tables` that match"""
    runs = {}
    for path in sorted(glob.glob(pattern)):
        cols = None
        with open(path) as f:
            for line in f:
                p = line.strip().split(",")
                if p[0] == "#tab":
                    cols = ["tab"] + p[1:]
                elif p[0] == "tab":
                    r = {k: float(v) for k, v in zip(cols, p) if k not in ("tab", "workload", "ok")}
                    runs.setdefault(p[1], []).append(components(r))
    if not runs:
        sys.exit(f"{pattern} has no 'tab' rows")
    return runs


def components(r):
    """latency components of one run in ms, and transferred bytes"""
    dpu = r["body_ms"] or r["launch_ms"]                          # kernel time on the slowest DPU
    setup = r["load_ms"] + r["init_ms"] + r["alloc_ms"] + r["launch_ms"] - dpu
    stage = r["stage_ms"] + r["key_ms"] + r["table_ms"]
    host = r["total_ms"] - r["cyc_read_ms"] - setup - dpu - stage - r["intra_ms"] - r["cross_ms"]   # CPU rearrangement
    cross_cpu = r["rearr_cross_ms"] + r["rearr_buf_ms"]
    return dict(total=dpu + stage + r["intra_ms"] + r["cross_ms"] + host, dpu=dpu, stage=stage,
                intra=r["intra_ms"] + r["rearr_intra_ms"], cross=r["cross_ms"] + cross_cpu,
                host=host - r["rearr_intra_ms"] - cross_cpu, host_stage=r["rearr_stage_ms"],
                copy_ms=r["stage_ms"], copy_b=r["stage_b"], intra_b=r["intra_b"] / 2 + r["perm_b"], cross_b=r["cross_b"],
                route_b=r["route_b"], mul=r["mul_ops"])


def designs(op, m, fast, mul):
    """latency in ms of the designs of Figure 7, each building on the one before it, for one run with the components m.
    fast: DPU computation with one instruction per multiplication, in ms. mul: number of multiplications"""
    network = lambda b: b / (RANK_BW * RANKS) * 1e3               # all ranks in parallel
    cross_b = LIMBS * LIMBS * N * 8 if op == "basisext" else m["cross_b"]   # one pass of the partial sums
    pimnet = 2 * network(m["intra_b"]) + m["cross"] + m["stage"] + m["host"]
    copy_bw = m["copy_b"] / m["copy_ms"]                          # bytes per ms
    # all communication with a cross-rank network of bw bytes/s
    benes = lambda bw: (network(m["intra_b"] + m["route_b"]) + cross_b / bw * 1e3 + CIPHERTEXT / copy_bw / HOST_FACTOR
                        + m["host"] - m["host_stage"])
    # the _fast kernels keep one instruction per multiplication, which the last three designs do not count
    mul_ms = mul / BUSY_DPUS / CLOCK * 1e3
    ideal = fast - mul_ms
    out = {"PIM": m["total"], "Net": m["dpu"] + pimnet, "Mul": fast + pimnet, "Benes": fast + benes(CROSS_BW),
           "Ideal": ideal, "Clock": ideal * CLOCK / GPU_CLOCK, "2x": ideal * CLOCK / GPU_CLOCK / 2}
    # variants of Benes that the text mentions
    out.update({"Benes, 2x clock": fast / 2 + benes(CROSS_BW), "Benes, 2 multipliers": fast - mul_ms / 2 + benes(CROSS_BW),
                "Benes, 6.5 GB/s": fast + benes(6.5e9), "Benes, 52 GB/s": fast + benes(52e9)})
    return out


def model(directory):
    """{operation: {design: median latency in ms}}. The designs are computed for every run, because the components of one run
    add up to its latency, whereas the medians of the components do not."""
    sw, fast, cnt = (load(os.path.join(directory, n + ".csv")) for n in ("sw*", "fast", "cnt"))
    out = {}
    for op in OPS:
        f = statistics.median(r["dpu"] for r in fast[op])
        runs = [designs(op, r, f, cnt[op][0]["mul"]) for r in sw[op]]
        out[op] = {d: statistics.median(r[d] for r in runs) for d in runs[0]}
        out[op]["Benes, communication"] = 1 - f / out[op]["Benes"]
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    per_op = model(sys.argv[1])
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
    show = lambda title, f: print(f"  {title:44s}" + "".join(f"{f(per_op[op]):>10.4g}" for op in OPS))
    print(f"  {'':44s}" + "".join(f"{op:>10s}" for op in OPS))
    for d in ("Net", "Mul", "Benes", "Ideal", "Clock", "2x"):
        show(f"speedup of {d} over PIM", lambda v: v["PIM"] / v[d])
    show("speedup of Benes over Mul", lambda v: v["Mul"] / v["Benes"])
    show("speedup of Ideal over Benes", lambda v: v["Benes"] / v["Ideal"])
    for d in ("2x clock", "2 multipliers"):
        show(f"speedup of Benes with {d}", lambda v: v["Benes"] / v[f"Benes, {d}"])
    for d in ("6.5 GB/s", "52 GB/s"):
        show(f"latency of Benes with {d} across ranks (ms)", lambda v: v[f"Benes, {d}"])
    show("share of communication in Benes", lambda v: v["Benes, communication"])


if __name__ == "__main__":
    main()
