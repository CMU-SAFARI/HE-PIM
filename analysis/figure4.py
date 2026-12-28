"""Figure 4: the layout study. (a) Every operation in 19 layouts. (b) HMult, HRot, and BasisExt per DPU budget with the
best layout of each family and with the optimal schedule. (c) MatVec against k. (d) NTT throughput against batch latency.

Also writes the numbers behind the figure to figures/figure4_data:
  prims.csv        every operation in every layout (total, DPU, CPU-DPU transfer, host)
  steps.csv        every step of relinearization, HRot, and HMult in every layout (warm and cold)
  schedules.csv    HMult, HRot, and BasisExt per budget under LC-only, CS-only, LP-only, and the optimal schedule
  composition.csv  the HMult and HRot latency composed from the operations against the measured sequence
  best.csv         the best single layout per budget
  validation.csv   the study against the full backend

Model. The backend keeps ciphertexts in host memory between operations, and every
step stages its operands in its own layout, so the step latencies include all
data movement and a schedule that changes the layout between steps moves no
extra data. Both layouts run on one set of at most D DPUs: the MRAM map keeps
the work area, the twiddle tables, and the keys in disjoint regions, so the
constants of both layouts stay resident and a switch costs one kernel reload
(KLOAD). Two layouts that both run NTTs would share the table region, so a
switch into an NTT step of the other layout also re-pushes its tables (the
measured first-run minus warm latency of its ModUp INTT). A second, resident
model charges every layout change the measured conversion of the live data
between the two layouts (convert_L25.csv, scaled by the number of limbs moved).

Usage: python3 analysis/figure4.py"""
import csv
import math
import os
import statistics
from itertools import combinations

import data
import style as H

RES, SWEEPS = data.path("pim", "figure4_layout"), data.path("pim", "figure4_sweeps")
OUT = H.output("figure4_data")
os.makedirs(OUT, exist_ok=True)
L = 25  # key-level limbs (24 data limbs and the special prime)
BUDGETS = [512, 1024, 2048]
PRIMS = [("hadd", "HAdd"), ("pmul", "PMul"), ("cmul", "CMul"), ("ntt", "NTT"), ("intt", "INTT"), ("bconv", "BConv"),
         ("automorph", "Automorph."), ("keymul", "Key mult.")]
NTT_STEPS = {"modup_intt", "modup_ntt", "moddown", "rescale", "intt", "ntt"}  # steps that run NTTs (moddown and rescale contain them)
HOST_STEPS = {"copy", "resize", "modup_pack"}  # host-only steps: no layout of their own
MATERIAL = 0.02  # a schedule with conversions must beat the best single layout by more than this
KLOAD = 9.0  # ms, one kernel reload on the DPU set (host/lc_layout.h: about 9 ms)


def fam(lay):
    return lay.split("-")[0]


def param(lay):
    return int(lay.split("-")[1])


def dpus(lay):
    f, p = fam(lay), param(lay)
    return {"LP": math.ceil(L / p), "LC": L * p, "CS": p}[f]


def lay_key(lay):
    return ({"LP": 0, "LC": 1, "CS": 2}[fam(lay)], dpus(lay))


# Load
prims, steps, cold, seqs = {}, {}, {}, {}
for fn in sorted(os.listdir(RES)):
    if not fn.endswith(".csv"):
        continue
    for r in csv.reader(open(os.path.join(RES, fn))):
        if not r or r[0].startswith("#"):
            continue
        if r[0] == "prim":
            lay, op = r[1], r[5]
            ok = r[10]
            if ok.startswith("INFEASIBLE") or r[6] == "":
                prims[(lay, op)] = None
            else:
                prims[(lay, op)] = dict(total=float(r[6]), xfer=float(r[7]), dpu=float(r[8]), host=float(r[9]), ok=ok)
        elif r[0] in ("step", "stepcold"):
            lay, sq, idx, name, jobs = r[1], r[5], int(r[6]), r[7], int(r[8])
            v = dict(name=name, jobs=jobs, total=float(r[9]), xfer=float(r[10]), dpu=float(r[11]), host=float(r[12]))
            (steps if r[0] == "step" else cold).setdefault((lay, sq), {})[idx] = v
        elif r[0] == "seq":
            lay, sq = r[1], r[5]
            if r[6] == "":
                seqs[(lay, sq)] = None
            else:
                seqs[(lay, sq)] = dict(total=float(r[6]), xfer=float(r[7]), dpu=float(r[8]), host=float(r[9]), ok=r[10])
LAYS = sorted({k[0] for k in prims} | {k[0] for k in steps}, key=lay_key)
SEQ_LAYS = sorted({k[0] for k in steps}, key=lay_key)

with open(os.path.join(OUT, "prims.csv"), "w") as f:
    w = csv.writer(f)
    w.writerow(["layout", "dpus", "op", "total_ms", "dpu_ms", "xfer_ms", "host_ms", "check"])
    for lay in LAYS:
        for op, _ in PRIMS:
            v = prims.get((lay, op))
            w.writerow([lay, dpus(lay), op] + ([f"{v['total']:.3f}", f"{v['dpu']:.3f}", f"{v['xfer']:.3f}", f"{v['host']:.3f}", v["ok"]] if v else ["", "", "", "", "infeasible"]))
with open(os.path.join(OUT, "steps.csv"), "w") as f:
    w = csv.writer(f)
    w.writerow(["layout", "dpus", "seq", "idx", "step", "jobs", "total_ms", "dpu_ms", "xfer_ms", "host_ms", "cold_total_ms", "feasible"])
    for (lay, sq), st in sorted(steps.items(), key=lambda x: (lay_key(x[0][0]), x[0][1])):
        for i in sorted(st):
            v, c = st[i], cold.get((lay, sq), {}).get(i)
            feas = not (param(lay) > 256 and fam(lay) == "CS" and v["name"] in NTT_STEPS)
            w.writerow([lay, dpus(lay), sq, i, v["name"], v["jobs"], f"{v['total']:.3f}", f"{v['dpu']:.3f}", f"{v['xfer']:.3f}", f"{v['host']:.3f}",
                        f"{c['total']:.3f}" if c else "", int(feas)])


# Steps and schedules
def bext_steps(lay):
    """BasisExt (INTT of one polynomial, BConv to K = L limbs, NTT of the result), composed from the
    primitives: the INTT and NTT primitives transform both polynomials of a ciphertext, so half of each"""
    out = []
    for name, op, f in (("intt", "intt", 0.5), ("bconv", "bconv", 1.0), ("ntt", "ntt", 0.5)):
        v = prims.get((lay, op))
        if v is None:
            if not (fam(lay) == "CS" and param(lay) > 256 and name in ("intt", "ntt")):
                return None
            v = dict(total=float("inf"), dpu=0.0, xfer=0.0, host=0.0)
        out.append(dict(name=name, jobs=24, total=v["total"] * f, dpu=v["dpu"] * f, xfer=v["xfer"] * f, host=v["host"] * f))
    return out


def step_list(lay, sq):
    if sq == "basisext":
        return bext_steps(lay)
    st = steps.get((lay, sq))
    return [st[i] for i in sorted(st)] if st else None


def cold_steps(lay, sq):
    """first-run step latencies; for BasisExt the NTT steps pay the table push measured on the ModUp INTT"""
    if sq != "basisext":
        return cold.get((lay, sq), {})
    st = bext_steps(lay)
    w, c = steps.get((lay, "hmult"), {}), cold.get((lay, "hmult"), {})
    extra = 0.0
    for i, v in w.items():
        if v["name"] == "modup_intt" and i in c:
            extra = max(0.0, c[i]["total"] - v["total"])
    return {i: dict(st[i], total=st[i]["total"] + (extra if st[i]["name"] in ("intt", "ntt") else 0.0)) for i in range(len(st))} if st else {}


def feasible(lay, name):
    return not (fam(lay) == "CS" and param(lay) > 256 and name in NTT_STEPS)


# measured conversions (operands resident): per ciphertext of 2 x 25 limbs, scaled by the limbs a step boundary carries
CONVERT = {}
convert_csv = os.path.join(RES, "convert_L25.csv")
if os.path.exists(convert_csv):
    for r in csv.reader(open(convert_csv)):
        if r and r[0] == "convert":
            CONVERT[(r[3], r[4])] = float(r[10])


def conversion(x, y, limbs):
    """conversion of `limbs` limb polynomials from layout x to y, from the measurement of 50 limb polynomials;
    pairs without a measurement use the nearest measured pair of the same families"""
    if x == y:
        return 0.0
    c = CONVERT.get((x, y))
    if c is None:
        cand = [(abs(math.log2(dpus(a) / dpus(x))) + abs(math.log2(dpus(b) / dpus(y))), v) for (a, b), v in CONVERT.items() if fam(a) == fam(x) and fam(b) == fam(y)]
        c = min(cand)[1] if cand else None
    return None if c is None else c * limbs / 50.0


def ntt_layout(lay):
    return not (fam(lay) == "CS" and param(lay) > 256)


def table_push(lay):
    """re-push of the NTT tables of lay: first-run minus warm latency of the ModUp INTT, over the
    sequences (the first sequence of a run pushes them); layouts without sequences use the largest"""
    best = 0.0
    for sq in ("relin", "hrot", "hmult"):
        w, c = steps.get((lay, sq), {}), cold.get((lay, sq), {})
        for i, v in w.items():
            if v["name"] == "modup_intt" and i in c:
                best = max(best, c[i]["total"] - v["total"])
    if best == 0.0 and lay not in SEQ_LAYS:
        best = max((table_push(l) for l in SEQ_LAYS if fam(l) == fam(lay)), default=0.0)
    return best


def host_switch(x, y, name):
    c = KLOAD
    if ntt_layout(x) and ntt_layout(y) and name in NTT_STEPS:
        c += table_push(y)
    return c


def live_limbs(st, i):
    """limb polynomials handed from step i - 1 to step i"""
    return max(2 * 24, st[i]["jobs"] * (2 if st[i]["name"] in ("modup_reduce", "cmul") else 1))


def schedule(sq, D, model="host"):
    """optimal assignment of the steps of sq to layouts that fit D (at most two layouts)"""
    pool = LAYS if sq == "basisext" else SEQ_LAYS
    cands = [l for l in pool if dpus(l) <= D and step_list(l, sq)]
    best = None
    names = [s["name"] for s in step_list(cands[0], sq)] if cands else []
    for pair in [(a,) for a in cands] + list(combinations(cands, 2)):
        sl = {l: step_list(l, sq) for l in pair}
        cl = {l: cold_steps(l, sq) for l in pair}
        # DP over steps, state = layout of the previous step
        INF = float("inf")
        cost = {l: (sl[l][0]["total"] if feasible(l, names[0]) else INF, [l]) for l in pair}
        for i in range(1, len(names)):
            nxt = {}
            for y in pair:
                if names[i] in HOST_STEPS:
                    c0, path = cost[y]
                    nxt[y] = (c0 + sl[y][i]["total"], path + [y]) if c0 < INF else (INF, None)
                    continue
                if not feasible(y, names[i]):
                    nxt[y] = (INF, None)
                    continue
                opts = []
                for x in pair:
                    c0, path = cost[x]
                    if c0 == INF:
                        continue
                    if x == y:
                        sw = 0.0
                    elif model == "host":
                        sw = host_switch(x, y, names[i])
                    else:
                        a = conversion(x, y, live_limbs(sl[y], i))
                        sw = INF if a is None else a
                    opts.append((c0 + sw + sl[y][i]["total"], path + [y]))
                nxt[y] = min(opts) if opts else (INF, None)
            cost = nxt
        tot, path = min(cost.values(), key=lambda t: t[0])
        if tot < INF and (best is None or tot < best[0]):
            best = (tot, path)
    if best:
        singles = [(sum(s["total"] for s in step_list(l, sq)), l) for l in cands
                   if all(feasible(l, s["name"]) for s in step_list(l, sq))]
        singles = [x for x in singles if x[0] < float("inf")]
        if singles:
            st, sl1 = min(singles)
            if len(set(best[1])) > 1 and best[0] > (1 - MATERIAL) * st:
                best = (st, [sl1] * len(names), best[0])  # third field: the immaterial mixed optimum
    return best


def breakdown(path, sq, model="host", D=None):
    """DPU, transfer, host, and switch time of a schedule"""
    out = dict(dpu=0.0, xfer=0.0, host=0.0, switch=0.0)
    for i, l in enumerate(path):
        s = step_list(l, sq)[i]
        out["dpu"] += s["dpu"]; out["xfer"] += s["xfer"]; out["host"] += s["host"]
        if i and path[i - 1] != l:
            if model == "host":
                out["switch"] += host_switch(path[i - 1], l, s["name"])
            else:
                out["switch"] += conversion(path[i - 1], l, live_limbs(step_list(l, sq), i)) or 0.0
    out["total"] = sum(out.values())
    return out


def seq_total(l, sq):
    if sq == "basisext":
        st = bext_steps(l)
        return sum(x["total"] for x in st) if st else float("inf")
    return seqs[(l, sq)]["total"] if seqs.get((l, sq)) else float("inf")


def best_single(family, sq, D):
    pool = LAYS if sq == "basisext" else SEQ_LAYS
    c = [l for l in pool if fam(l) == family and dpus(l) <= D and step_list(l, sq) and all(feasible(l, s["name"]) for s in step_list(l, sq))]
    c = [l for l in c if seq_total(l, sq) < float("inf")]
    return min(c, key=lambda l: seq_total(l, sq)) if c else None


SEQS = [("hmult", "HMult"), ("hrot", "HRot"), ("basisext", "BasisExt")]
rows = []
for D in BUDGETS:
    for sq, sname in SEQS:
        for sch in ("LC", "CS", "LP"):
            l = best_single(sch, sq, D)
            if l is None:
                continue
            b = breakdown([l] * len(step_list(l, sq)), sq)
            m = seqs.get((l, sq))
            rows.append(dict(D=D, op=sname, schedule=f"{sch}-only", layouts=l, **b, measured=m["total"] if m else None,
                             check=m["ok"] if m else "composed from primitives"))
        for model in ("host", "resident"):
            r = schedule(sq, D, model)
            if r:
                tot, path = r[0], r[1]
                immaterial = r[2] if len(r) > 2 else None
                b = breakdown(path, sq, model, D)
                lays = "+".join(sorted(set(path), key=lay_key))
                conv = sum(1 for i in range(1, len(path)) if path[i] != path[i - 1])
                rows.append(dict(D=D, op=sname, schedule="optimal" if model == "host" else "optimal (resident model)", layouts=lays,
                                 path=" ".join(path), conversions=conv, mixed_ms=immaterial, **b))
with open(os.path.join(OUT, "schedules.csv"), "w") as f:
    keys = ["D", "op", "schedule", "layouts", "total", "dpu", "xfer", "host", "switch", "conversions", "mixed_ms", "measured", "check", "path"]
    w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{r[k]:.1f}" if isinstance(r.get(k), float) else r.get(k, "")) for k in keys})


# Composition from the primitives
def per(op, lay, unit):
    v = prims.get((lay, op))
    return None if not v else v["total"] / unit


def compose(lay, sq):
    st = step_list(lay, sq)
    if not st:
        return None
    Ld = 24
    g = lambda op, u: per(op, lay, u)
    tot = 0.0
    for s in st:
        n, j = s["name"], s["jobs"]
        if n == "cmul":
            c = g("cmul", Ld) * j
        elif n == "modup_intt":
            c = g("intt", 2 * Ld) * j
        elif n == "modup_ntt":
            c = g("ntt", 2 * Ld) * j
        elif n == "modup_reduce":
            c = g("pmul", Ld) * j
        elif n in HOST_STEPS:
            c = 0.0  # host-only work (operand packing, copies): no primitive
        elif n == "keymul":
            c = g("keymul", 25) * j
        elif n in ("auto_c0", "auto_c1"):
            c = g("automorph", Ld) * j
        elif n == "moddown":  # INTT of 2 limbs, add, reduce, subtract, NTT of 2L limbs, subtract, scale, add
            c = g("intt", 2 * Ld) * 2 + g("hadd", Ld) * (1 + 3 * Ld) + g("pmul", Ld) * 2 * Ld + g("ntt", 2 * Ld) * 2 * Ld
        elif n == "rescale":  # as moddown over L - 1 limbs, without the final add
            c = g("intt", 2 * Ld) * 2 + g("hadd", Ld) * (1 + 2 * (Ld - 1)) + g("pmul", Ld) * 2 * (Ld - 1) + g("ntt", 2 * Ld) * 2 * (Ld - 1)
        else:
            c = 0.0
        tot += c
    return tot


comp = []
for lay in SEQ_LAYS:
    for sq, sname in SEQS:
        m = seqs.get((lay, sq))
        try:
            c = compose(lay, sq)
        except TypeError:
            c = None
        if m and c and m["ok"] != "UNCHECKED":
            comp.append(dict(layout=lay, dpus=dpus(lay), op=sname, composed=c, measured=m["total"], error=(c - m["total"]) / m["total"]))
with open(os.path.join(OUT, "composition.csv"), "w") as f:
    w = csv.writer(f)
    w.writerow(["layout", "dpus", "op", "composed_ms", "measured_ms", "error"])
    for r in comp:
        w.writerow([r["layout"], r["dpus"], r["op"], f"{r['composed']:.1f}", f"{r['measured']:.1f}", f"{100 * r['error']:+.1f}%"])

# best single layout per budget for every primitive and sequence
with open(os.path.join(OUT, "best.csv"), "w") as f:
    w = csv.writer(f)
    w.writerow(["D", "op", "best_layout", "dpus", "total_ms", "runner_up", "runner_up_ms"])
    for D in BUDGETS:
        for op, lab in PRIMS:
            c = sorted((prims[(l, op)]["total"], l) for l in LAYS if dpus(l) <= D and prims.get((l, op)))
            if c:
                w.writerow([D, lab, c[0][1], dpus(c[0][1]), f"{c[0][0]:.2f}", c[1][1] if len(c) > 1 else "", f"{c[1][0]:.2f}" if len(c) > 1 else ""])
        for sq, lab in SEQS:
            c = sorted((seqs[(l, sq)]["total"], l) for l in SEQ_LAYS if dpus(l) <= D and seqs.get((l, sq)) and seqs[(l, sq)]["ok"] != "UNCHECKED")
            if c:
                w.writerow([D, lab, c[0][1], dpus(c[0][1]), f"{c[0][0]:.1f}", c[1][1] if len(c) > 1 else "", f"{c[1][0]:.1f}" if len(c) > 1 else ""])

# validation: the full backend (LC only, seal_paper) against the study engine and the composition
val = []
for D, lay in ((1024, "LC-32"), (2048, "LC-64")):
    for sq, sname, key in (("hmult", "HMult", "prim_hmult"), ("hrot", "HRot", "prim_rotate")):
        ts = []
        for fn in sorted(os.listdir(RES)):
            if fn.startswith(f"backend{D}_r") and fn.endswith(".csv"):
                for r in csv.reader(open(os.path.join(RES, fn))):
                    if len(r) > 8 and r[0] == "row" and r[1] == key and r[6] == "warm":
                        ts.append(float(r[7]))
        if not ts:
            continue
        ts.sort()
        back = ts[len(ts) // 2] if len(ts) % 2 else 0.5 * (ts[len(ts) // 2 - 1] + ts[len(ts) // 2])
        eng = seqs.get((lay, sq))
        c = next((x["composed"] for x in comp if x["layout"] == lay and x["op"] == sname), None)
        val.append(dict(D=D, layout=lay, op=sname, backend_runs=len(ts), backend=back, engine=eng["total"] if eng else None, composed=c))
with open(os.path.join(OUT, "validation.csv"), "w") as f:
    w = csv.writer(f)
    w.writerow(["D", "layout", "op", "backend_runs", "backend_ms", "engine_ms", "engine_vs_backend", "composed_ms", "composed_vs_engine", "composed_vs_backend"])
    for v in val:
        e, c, bk = v["engine"], v["composed"], v["backend"]
        w.writerow([v["D"], v["layout"], v["op"], v["backend_runs"], f"{bk:.1f}", f"{e:.1f}" if e else "", f"{100 * (e - bk) / bk:+.1f}%" if e else "",
                    f"{c:.1f}" if c else "", f"{100 * (c - e) / e:+.1f}%" if c and e else "", f"{100 * (c - bk) / bk:+.1f}%" if c else ""])

# Figure
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, FixedLocator, LogLocator

H.setup()
FCOL = {"LC": "#2E75B6", "CS": "#C55A11", "LP": "#548235"}  # dark shades of blue, peach, green
MK = {"LP": "s", "LC": "o", "CS": "^"}
LS = {"LC": "-", "CS": "--", "LP": ":"}
FAMS = ("LC", "CS", "LP")
fig = plt.figure(figsize=(7.16, 3.35))
# (a): 2 x 4 small multiples on top; (b) three panels, (c) and (d) stacked, below
ga = fig.add_gridspec(2, 4, left=0.062, right=0.998, top=0.955, bottom=0.605, hspace=0.42, wspace=0.22)
gb = fig.add_gridspec(1, 3, left=0.108, right=0.575, top=0.415, bottom=0.095, wspace=0.09)
gc = fig.add_gridspec(1, 2, left=0.632, right=0.998, top=0.415, bottom=0.095, wspace=0.36)


def place_labels(ax, items, avoid):
    """greedy placement of text labels next to points without overlaps.
    items: (x, y, text, colour); avoid: data points whose markers must stay clear"""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    taken = []
    for x, y in avoid:
        px, py = ax.transData.transform((x, y))
        taken.append((px - 4, py - 4, px + 4, py + 4))
    for ln in ax.get_lines():  # keep labels off the plotted lines (not the budget lines)
        if ln.get_linestyle() in ("-", "--", ":") and len(ln.get_xdata()) > 1:
            P = ax.transData.transform(list(zip(ln.get_xdata(), ln.get_ydata())))
            for (x0, y0), (x1, y1) in zip(P[:-1], P[1:]):
                for t in [i / 12 for i in range(13)]:
                    px, py = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
                    taken.append((px - 1.5, py - 1.5, px + 1.5, py + 1.5))
    box = ax.get_window_extent(r)
    offs = [(0, 5, "center", "bottom"), (0, -5, "center", "top"), (5, 0, "left", "center"), (-5, 0, "right", "center"),
            (4, 4, "left", "bottom"), (4, -4, "left", "top"), (-4, 4, "right", "bottom"), (-4, -4, "right", "top"),
            (0, 11, "center", "bottom"), (0, -11, "center", "top"), (10, 0, "left", "center"), (-10, 0, "right", "center"),
            (7, 8, "left", "bottom"), (7, -8, "left", "top"), (-7, 8, "right", "bottom"), (-7, -8, "right", "top"),
            (0, 17, "center", "bottom"), (0, -17, "center", "top")]
    for x, y, s, col in items:
        best = None
        for dx, dy, ha, va in offs:
            t = ax.annotate(s, (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, va=va, fontsize=H.FS_S,
                            color=col, annotation_clip=False)
            bb = t.get_window_extent(r)
            b = (bb.x0, bb.y0, bb.x1, bb.y1)
            inside = b[0] >= box.x0 and b[2] <= box.x1 and b[1] >= box.y0 and b[3] <= box.y1
            clash = any(not (b[2] < o[0] or b[0] > o[2] or b[3] < o[1] or b[1] > o[3]) for o in taken)
            if inside and not clash:
                best = t
                taken.append(b)
                break
            t.remove()
        if best is None:  # last resort: above the point
            t = ax.annotate(s, (x, y), textcoords="offset points", xytext=(0, 5), ha="center", va="bottom", fontsize=H.FS_S, color=col)
            bb = t.get_window_extent(r)
            taken.append((bb.x0, bb.y0, bb.x1, bb.y1))


# (a) small multiples
axes_a = []
for i, (op, lab) in enumerate(PRIMS):
    ax = fig.add_subplot(ga[i // 4, i % 4])
    axes_a.append(ax)
    allpts, labels = [], []
    for D in BUDGETS:
        ax.axvline(D, color="#7f7f7f", lw=0.7, ls=(0, (1, 1.5)), zorder=1)
    for f in FAMS:
        pts = sorted((dpus(l), prims[(l, op)]["total"], param(l)) for l in LAYS if fam(l) == f and prims.get((l, op)))
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=MK[f], color=FCOL[f], ls=LS[f], mfc="white", mec=FCOL[f],
                ms=3.4, lw=1.0, mew=0.9, zorder=3)
        allpts += [(p[0], p[1]) for p in pts]
        filled = set()
        for D in BUDGETS:  # largest member of each family within D
            c = [l for l in LAYS if fam(l) == f and dpus(l) <= D and prims.get((l, op))]
            if c:
                filled.add(max(c, key=dpus))
        for l in sorted(filled, key=dpus):
            x, y = dpus(l), prims[(l, op)]["total"]
            ax.plot([x], [y], marker=MK[f], color=FCOL[f], ms=4.6, ls="none", mec="black", mew=0.7, zorder=4)
            labels.append((x, y, str(param(l)), FCOL[f]))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.6, 4000)
    lo, hi = min(p[1] for p in allpts), max(p[1] for p in allpts)
    ax.set_ylim(lo / 2.2, hi * 2.2)
    ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    ax.set_xticklabels(["1", "10", "100", "1k"])
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    for _a in (ax.xaxis, ax.yaxis):
        _a.set_minor_locator(NullLocator())
    H.grid(ax)
    ax.set_title(lab, pad=2.5)
    if i < 4:
        ax.tick_params(labelbottom=False)
    ax._hp_labels, ax._hp_pts = labels, allpts
# families named once, in the free lower-left corner of the last panel; the caption explains dotted lines and filled markers
hand_a = [Line2D([], [], marker=MK[f], color=FCOL[f], ls=LS[f], mfc="white", mec=FCOL[f], ms=3.6, lw=1.0, mew=0.9,
                 label={"LP": "LP-$p$", "LC": "LC-$k$", "CS": "CS-$k$"}[f]) for f in ("LP", "CS", "LC")]
axes_a[7].set_ylim(10, None)
axes_a[7].yaxis.set_major_locator(FixedLocator([1e2, 1e4, 1e6]))
axes_a[7].legend(handles=hand_a, frameon=False, loc="lower left", fontsize=7.5, handlelength=1.5, handletextpad=0.35, labelspacing=0.0,
                 borderpad=0, borderaxespad=0.2)
fig.text(0.008, 0.78, "Latency (ms)", rotation=90, ha="center", va="center", fontsize=H.FS)
fig.text(0.53, 0.517, "(a) DPUs occupied by the layout", ha="center", va="bottom", fontsize=H.FS)

# (b) best layout per budget: horizontal bars, linear axis per operation, LP bars cut at the axis end
STK = [("dpu", H.DPU_C, None, "DPU computation"), ("xfer", H.XFER_C, None, "CPU\u2013DPU transfer"),
       ("host", H.HOST_C, H.HOST_H, "CPU rearrangement"), ("switch", H.SWITCH_C, H.SWITCH_H, "Layout switch")]
SCH = [("LC-only", "LC"), ("CS-only", "CS"), ("optimal", "Opt")]
ypos = {}
for di, D in enumerate(BUDGETS):
    for si, (s_, lab) in enumerate(SCH):
        ypos[(D, s_)] = -(di * 3.7 + si)
BH = 0.76
axes_b = []
for oi, (sq, sname) in enumerate(SEQS):
    b = fig.add_subplot(gb[0, oi])
    axes_b.append(b)
    sel = [r for r in rows if r["op"] == sname and r["schedule"] in dict(SCH)]
    xmax = max(r["total"] for r in sel if r["schedule"] != "LP-only") / 1e3 * 1.22
    for D in BUDGETS:
        cand = []
        for s_, lab in SCH:
            r = next((r for r in sel if r["D"] == D and r["schedule"] == s_), None)
            if not r:
                continue
            y = ypos[(D, s_)]
            left = 0.0
            for key, col, hat, _ in STK:
                v = r[key] / 1e3
                if v > 0:
                    w = min(v, max(0.0, xmax - left))
                    if w > 0:
                        b.barh(y, w, BH, left=left, color=col, hatch=hat, **H.EDGE)
                left += v
            tot = r["total"] / 1e3
            if tot > xmax:  # cut bar: break mark at the axis end and the total beside it
                for dxx in (0.955, 0.975):
                    b.plot([xmax * dxx - xmax * 0.012, xmax * dxx + xmax * 0.012], [y - BH * 0.75, y + BH * 0.75], color="white", lw=2.2,
                           solid_capstyle="butt", zorder=5, clip_on=False)
                    b.plot([xmax * dxx - xmax * 0.012, xmax * dxx + xmax * 0.012], [y - BH * 0.75, y + BH * 0.75], color="black", lw=0.5,
                           zorder=6, clip_on=False)
                b.text(xmax * 0.93, y, f"{tot:.1f}", ha="right", va="center", fontsize=H.FS_S, clip_on=False)
            cand.append((r["total"], y, tot))
        if cand:
            t, yb, tot = min(cand)
            b.plot([min(tot, xmax) + xmax * 0.045], [yb], marker="*", color="black", ms=6.5, ls="none", clip_on=False)
    b.set_xlim(0, xmax)
    b.set_ylim(min(ypos.values()) - 0.75, 0.75)
    b.set_yticks([ypos[k] for k in ypos])
    b.set_yticklabels([dict(SCH)[k[1]] for k in ypos] if oi == 0 else [])
    b.tick_params(axis="y", length=0, pad=2)
    b.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    for di in range(1, len(BUDGETS)):
        b.axhline(-(di * 3.7) + 0.85, color="#7f7f7f", lw=0.6)
    H.grid(b, axis="x")
    lp = [r["total"] / 1e3 for r in rows if r["op"] == sname and r["schedule"] == "LP-only"]
    # off the axis and the same under every budget, so it goes into the title
    b.set_title(f"{sname} (LP: {lp[0]:.1f} s)", pad=2.5)
tr = axes_b[0].get_yaxis_transform()
for di, D in enumerate(BUDGETS):
    yc = -(di * 3.7 + 1)
    axes_b[0].text(-0.285, yc, str(D), transform=tr, ha="right", va="center", fontsize=H.FS, clip_on=False)
    axes_b[0].plot([-0.255, -0.255], [yc - 1.3, yc + 1.3], transform=tr, color="black", lw=0.7, clip_on=False)
axes_b[0].text(-0.66, 0.5, "DPU budget", transform=axes_b[0].transAxes, rotation=90, ha="center", va="center", fontsize=H.FS)
fig.text(0.342, 0.0, "(b) Latency (s)", ha="center", va="bottom", fontsize=H.FS)
fig.legend(handles=[H.patch(c, l, h) for _, c, h, l in STK] + [Line2D([], [], marker="*", color="black", ls="none", ms=6, label="Best")],
           frameon=False, ncol=5, loc="lower left", bbox_to_anchor=(0.012, 0.462), fontsize=7.5, handlelength=0.95, handleheight=0.95,
           handletextpad=0.35, columnspacing=1.0, borderpad=0, borderaxespad=0)

# (c), (d): MatVec against k at 7 limbs (median of three runs) and NTT scaling
c = fig.add_subplot(gc[0, 0])
by_k = {}
for r in range(1, 4):
    for v in data.kernels(os.path.join(SWEEPS, f"kconv_7_r{r}.csv")).values():
        by_k.setdefault(v["conv32"]["k"], []).append(v["conv32"]["total"] / 1e3)
ks = sorted(by_k)
conv7 = [statistics.median(by_k[k]) for k in ks]
c.plot(ks, conv7, "-o", color="#2E75B6", mfc=H.BLUE, mec="black", ms=4.4, lw=1.3, mew=0.8)
for _k, _t in zip(ks, conv7):
    c.annotate(f"{_t:.1f}", (_k, _t), textcoords="offset points", xytext=(0, 4), ha="center", va="bottom", fontsize=H.FS_S)
c.set_xscale("log", base=2)
c.set_xticks(ks)
c.xaxis.set_minor_locator(NullLocator())
c.set_xticklabels([str(k) for k in ks])
c.set_xlim(ks[0] / 1.35, ks[-1] * 1.35)
c.set_ylim(0, max(conv7) * 1.35)
c.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
H.grid(c)

c.set_ylabel("Latency (s)", labelpad=1)
c.set_title("MatVec, 7 limbs", pad=2.5)
d = fig.add_subplot(gc[0, 1])
NCOL = {4096: "#C55A11", 65536: "#2E75B6"}
NFILL = {4096: H.PEACH, 65536: H.BLUE}
NMK = {4096: "s", 65536: "o"}
for n in (4096, 65536):
    col = NCOL[n]
    p = os.path.join(SWEEPS, f"nttscale_N{n}.csv")
    pts = sorted((int(f[3]), float(f[6]), float(f[7])) for f in (r.strip().split(",") for r in open(p)) if f[0] == "nttscale" and f[2] == "2048")
    d.plot([q[1] for q in pts], [q[2] for q in pts], "-", marker=NMK[n], color=col, mfc=NFILL[n], mec="black", ms=4.2, lw=1.3, mew=0.8)
    for k, t, thr in pts:
        # (dx, dy, ha, va) per point, so no label sits on a marker or the line
        off = {(4096, 64): (5, 0, "left", "center"), (4096, 8): (4, -2, "left", "top"), (4096, 1): (0, 4, "center", "bottom"),
               (65536, 64): (0, -4, "center", "top"), (65536, 8): (0, 4, "center", "bottom"), (65536, 1): (0, -4, "center", "top")}
        dx, dy, ha, va = off.get((n, k), (0, 4, "center", "bottom"))
        d.annotate(f"$k$={k}", (t, thr), textcoords="offset points", xytext=(dx, dy), ha=ha, va=va, fontsize=H.FS_S, color="black")
    d.annotate(f"$N$ = $2^{{{n.bit_length() - 1}}}$", (max(q[1] for q in pts), [q[2] for q in pts][[q[1] for q in pts].index(max(q[1] for q in pts))]),
               textcoords="offset points", xytext=(5, 0), ha="left", va="center", fontsize=H.FS_S, color=col)
d.set_xscale("log")
d.set_yscale("log")
d.set_xlim(30, 1.5e8)
d.set_ylim(120, 8e4)
d.xaxis.set_major_locator(FixedLocator([1e2, 1e4, 1e6]))
d.yaxis.set_major_locator(FixedLocator([1e3, 1e4]))
for _axis in (d.xaxis, d.yaxis):
    _axis.set_minor_locator(NullLocator())
H.grid(d)
for _ax, _t in ((c, "(c) Slices per limb $k$"), (d, "(d) Batch latency (ms)")):
    _p = _ax.get_position()
    fig.text((_p.x0 + _p.x1) / 2, 0.0, _t, ha="center", va="bottom", fontsize=H.FS)
d.set_ylabel("NTT/s", labelpad=1)
d.set_title("NTT, 2048 DPUs", pad=2.5)
fig.savefig(H.output("figure4.pdf"), bbox_inches="tight", pad_inches=0.02)
