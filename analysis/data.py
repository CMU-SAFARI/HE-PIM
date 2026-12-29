"""Loads the raw measurements in results/ (or in a directory with the same layout, set with HEPIM_RESULTS)."""
import csv
import glob
import math
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.environ.get("HEPIM_RESULTS", os.path.join(ROOT, "results"))
LIMBS = (25, 26, 27, 28, 29, 30)
BUDGETS = (512, 1024, 2048)
SLOTS = 32768  # N / 2


def path(*parts):
    return os.path.join(RESULTS, *parts)


def rows(p, kind=None):
    """the rows of a CSV file without its comments, optionally only those that start with `kind`"""
    with open(p) as f:
        return [r for r in csv.reader(f) if r and not r[0].startswith("#") and (kind is None or r[0] == kind)]


def median_run(runs, key="total"):
    """the run whose `key` is the median"""
    return sorted(runs, key=lambda r: r[key])[len(runs) // 2]


# UPMEM
def kernels(p):
    """seal_paper kernels: {budget: {workload: latency breakdown in ms}}. Cold rows get the suffix _cold."""
    out = {}
    for r in rows(p, "row"):
        if r[3] == "cpu":
            continue
        name = r[1] + ("_cold" if r[6] == "cold" else "")
        out.setdefault(int(r[3]), {})[name] = dict(
            total=float(r[7]), xfer=float(r[8]), dpu=float(r[9]), host=float(r[10]), ok=r[11], dpus=int(r[4]), k=int(r[5]))
    return out


def timing(pattern, op):
    """seal_timing breakdown rows of every file that matches: a list of runs, in ms"""
    out = []
    for p in sorted(glob.glob(path("pim", pattern))):
        for r in rows(p, "brk"):
            if r[1] == op:
                out.append(dict(total=float(r[4]), xfer=float(r[5]), dpu=float(r[6]), host=float(r[7]), mram=float(r[8])))
    return out


def table5_pim():
    """25 limbs, 2048-DPU budget: the median of three runs per workload"""
    runs = [kernels(p)[2048] for p in sorted(glob.glob(path("pim", "table5", "kernels_r*.csv")))]
    out = {w: median_run([r[w] for r in runs]) for w in runs[0]}
    hrot = [kernels(p)[2048]["prim_rotate"] for p in sorted(glob.glob(path("pim", "table5", "hrot_r*.csv")))]
    out["prim_rotate"] = median_run(hrot)
    return out


def limb_sweep():
    """Figure 5: {limbs: {budget: {workload: breakdown}}}"""
    out = {l: kernels(path("pim", "figure5_scaling", f"kernels_{l}.csv")) for l in LIMBS}
    # three configurations measured again after a bug fix, see results/README.md
    for p in glob.glob(path("pim", "figure5_scaling", "rerun", "kernels_*.csv")):
        l = int(os.path.basename(p).split("_")[1])
        for budget, d in kernels(p).items():
            out[l][budget].update(d)
    # PolyEval on a fresh DPU set, see results/README.md
    for l in LIMBS:
        for budget in BUDGETS:
            runs = polyeval_runs(l, budget)
            if runs:
                out[l][budget]["evalmod"] = median_run(runs)
    return out


def polyeval_runs(limbs, budget):
    """the PolyEval runs of one configuration of Figure 5, in ms"""
    p = path("pim", "figure5_scaling", "polyeval", f"polyeval_{limbs}.csv")
    if not os.path.exists(p):
        return []
    return [dict(total=float(r[7]), xfer=float(r[8]), dpu=float(r[9]), host=float(r[10]), ok=r[11], dpus=int(r[4]), k=int(r[5]))
            for r in rows(p, "row") if int(r[3]) == budget]


# CPU and GPU
def cpu(limbs):
    """workload -> ms on one EPYC 7742 core. conv32 is MatVec with hoisting, and conv32_steps holds its parts."""
    out = {r[1]: float(r[4]) for r in rows(path("cpu", f"kernels_{limbs}.csv"), "row")}
    hoisted = path("cpu", f"conv32_hoist_{limbs}.csv")
    out["conv32"] = float(rows(hoisted, "row")[0][4])
    out["conv32_steps"] = {r[2]: float(r[4]) for r in rows(hoisted, "step")}
    return out


def operations(*parts):
    """tab2 mode of the baselines: operation -> median ms, over all files that match"""
    runs = [{r[1]: float(r[4]) for r in rows(p, "tab2")} for p in glob.glob(path(*parts))]
    return {op: statistics.median(r[op] for r in runs) for op in runs[0]}


def gpu(name):
    """workload -> ms on the A100. Repeated workloads keep the first run."""
    out = {}
    for r in rows(path("gpu", name), "row"):
        out.setdefault(r[1], float(r[4]))
    return out


def gpu_conv(library):
    """median latency (ms) of the 32x32 MatVec with hoisting. library: phantom_nexus or cheddar"""
    with open(path("gpu", "conv32_hoist.csv")) as f:
        runs = [line.strip().split(",") for line in f if not line.startswith("#")]
    return statistics.median(float(r[5]) for r in runs if r[0] == library and r[2] == "conv32_hoist")


# MatVec at input sizes beyond 32x32
def bsgs(t):
    t1 = math.ceil(math.sqrt(t))
    return t1, math.ceil(t / t1)


def diagonals(img, kernel=5):
    return (img - kernel + 1) * img


def ciphertexts(img):
    return max(1, math.ceil(img * img / SLOTS))


class ConvModel:
    """MatVec latency composed from the measured rotations, inner sums, and key transfers, and scaled so that
    it matches the measured 32x32 MatVec. The CPU model scales each measured part of the hoisted MatVec."""

    def __init__(self, d, limbs, on_cpu):
        self.conv32 = d["conv32"] if on_cpu else d["conv32"]["total"]
        self.steps = d["conv32_steps"] if on_cpu else None
        if not on_cpu:
            v = {w: x["total"] for w, x in d.items()}
            self.rot = v["prim_rotate"]
            # rotation keys that fit in the 47 MiB key region of a DPU, which stores each key with its Shoup factors and
            # reserves space for one streamed key, and the extra latency of a key that does not fit
            size = 4 * (limbs - 1) * (65536 // d["conv32"]["k"]) * 8
            self.slots = (47 << 20) // size - 1
            self.miss = max(0.0, (v["conv32_cold"] - v["conv32"]) / min(58, self.slots))
            # inner sum = a + b t1 + t2 (c + e t1), fitted to t1 in {10, 30} and t2 in {1, 8}
            p = {(t1, j): v[f"prim_inner_t{t1}_j{j}"] for t1 in (10, 30) for j in (1, 8)}
            d10, d30 = p[10, 8] - p[10, 1], p[30, 8] - p[30, 1]
            e = (d30 - d10) / 140
            c = d10 / 7 - 10 * e
            b = (p[30, 1] - p[10, 1]) / 20 - e
            a = p[10, 1] - 10 * b - c - 10 * e
            acc = v["prim_accum30"] / 30
            self.inner = lambda t1, t2: a + b * t1 + t2 * (c + e * t1) + t2 * acc
        self.scale = self.conv32 / self._compose(diagonals(32), 1)

    def _compose(self, t, cts):
        t1, t2 = bsgs(math.ceil(t / cts))
        if self.steps:
            s, (b, g) = self.steps, bsgs(diagonals(32))
            return cts * (s["modup"] + s["baby"] * (t1 - 1) / (b - 1) + s["inner"] * t1 * t2 / (b * g)
                          + s["giant"] * (t2 - 1) / (g - 1) + s["moddown"])
        keys = (t1 - 1) + (t2 - 1)
        return cts * (keys * self.rot + max(0, keys - self.slots) * self.miss + self.inner(t1, t2))

    def __call__(self, img):
        return self.conv32 if img == 32 else self.scale * self._compose(diagonals(img), ciphertexts(img))


def image_sweep(sweep):
    """Figure 5(b), 30 limbs: {system: {image size: {workload: ms}}}"""
    out = {}
    for system in BUDGETS + ("cpu",):
        on_cpu = system == "cpu"
        d = cpu(30) if on_cpu else sweep[30][system]
        conv = ConvModel(d, 30, on_cpu)
        one = {w: (d[w] if on_cpu else d[w]["total"]) for w in ("bconv", "evalmod")}
        out[system] = {i: dict(conv32=conv(i), **{w: ciphertexts(i) * t for w, t in one.items()}) for i in (32, 64, 128, 256, 512)}
    return out


# End-to-end networks
def lola():
    """LoLA-x^2 in seconds, median of three runs on each system: (CPU, PIM, PIM key switching)"""
    pim = []
    for p in sorted(glob.glob(path("pim", "figure6_lola", "lola_r*.csv"))):
        total = [float(r[3]) for r in rows(p, "row") if r[2] == "total"][0]
        ks = [float(r[3]) for r in rows(p, "ks")]
        pim.append((total / 1e3, ks[0] / 1e3 if ks else None))
    total, ks = sorted(pim)[len(pim) // 2]
    host = [float(r[3]) / 1e3 for p in glob.glob(path("cpu", "lola_hoist_r*.csv")) for r in rows(p, "row") if r[2] == "total"]
    return statistics.median(host), total, ks


def lenet():
    """LeNet-ReLU in seconds, median of three runs on each system: (CPU, PIM, PIM key switching,
    PIM bootstrapping, PIM key switching inside bootstrapping)"""
    p = path("pim", "figure6_lenet", "lenet.csv")
    totals = [float(r[3]) / 1e3 for r in rows(p, "row") if r[2] == "total"]
    parts = [[float(x) / 1e3 for x in r[2:5]] for r in rows(p, "ks")]
    total, (ks, boot, boot_ks) = sorted(zip(totals, parts))[len(totals) // 2]
    host = statistics.median(float(r[3]) / 1e3 for r in rows(path("cpu", "lenet_hoist.csv"), "row") if r[2] == "total")
    return host, total, ks, boot, boot_ks


def elementwise(op):
    """1024 ciphertexts, operands in MRAM: median DPU time of three runs, in seconds"""
    ms = [float(r[9]) for p in glob.glob(path("pim", "figure6_elementwise", "batch_r*.csv")) for r in rows(p, "row") if r[1] == op]
    return statistics.median(ms) / 1e3
