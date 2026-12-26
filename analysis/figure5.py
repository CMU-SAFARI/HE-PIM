"""Figure 5: BasisExt, Conv, and PolyEval. (a) Limb sweep with one ciphertext, stacked breakdown. (b) Image-size sweep
at 30 limbs, totals on a log axis. Usage: python3 analysis/figure5.py"""
import math

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator, MaxNLocator

import data
import style as H

H.setup()
plt.rcParams.update({"axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8.5,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})
BUD, CPU, XFER, HOST, EDGE = H.BUD, H.CPU_F, H.XFER_C, H.HOST_C, H.EDGE

sweep, table5 = data.limb_sweep(), data.table5_pim()
images = data.image_sweep(sweep)
imgs = list(images["cpu"])
WORKLOADS = [("bconv", "BasisExt"), ("conv32", "Conv"), ("evalmod", "PolyEval")]


def point(limbs, budget, w):
    """25 limbs with the 2048-DPU budget is the median of three runs, as in Table 5"""
    return (table5 if (limbs, budget) == (25, 2048) else sweep[limbs][budget])[w]


W = 0.205

fig = plt.figure(figsize=(7.16, 2.45))
L, Rm, gap = 0.058, 0.998, 0.042
cw = (Rm - L - 2 * gap) / 3
rows = [(0.60, 0.345), (0.155, 0.315)]


def log_axis(ax, lo, hi):
    ax.set_yscale("log")
    ax.set_ylim(10 ** lo, 10 ** hi)
    ax.yaxis.set_major_locator(FixedLocator([10 ** e for e in range(lo, hi + 1)]))
    ax.yaxis.set_minor_locator(NullLocator())


def panel(ax, n):
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, n - 0.45)
    for x in range(1, n):
        ax.axvline(x - 0.5, color="#bfbfbf", lw=0.5, zorder=0)


for c, (w, title) in enumerate(WORKLOADS):
    x0 = L + c * (cw + gap)
    a = fig.add_axes([x0, rows[0][0], cw, rows[0][1]])
    b = fig.add_axes([x0, rows[1][0], cw, rows[1][1]])
    for g, l in enumerate(data.LIMBS):
        for j, bud in enumerate(data.BUDGETS):
            v = point(l, bud, w)
            bot = 0.0
            for val, col, hat in ((v["dpu"], BUD[str(bud)], None), (v["xfer"], XFER, None), (v["host"], HOST, H.HOST_H)):
                a.bar(g + (j - 1.5) * W, val / 1e3, W, bottom=bot, color=col, hatch=hat, **EDGE)
                bot += val / 1e3
        a.bar(g + 1.5 * W, data.cpu(l)[w] / 1e3, W, color=CPU, **EDGE)
    a.set_xticks(range(len(data.LIMBS)))
    a.set_xticklabels(data.LIMBS)
    a.yaxis.set_major_locator(MaxNLocator(4))
    a.set_ylim(0, a.get_ylim()[1] * (1.38, 1.16, 1.02)[c])  # room for the keys inside the panels
    panel(a, len(data.LIMBS))
    a.set_title(title, pad=2)
    vals = []
    for g, i in enumerate(imgs):
        for j, bud in enumerate(data.BUDGETS):
            v = images[bud][i][w] / 1e3
            b.bar(g + (j - 1.5) * W, v, W, color=BUD[str(bud)], **EDGE)
            vals.append(v)
        v = images["cpu"][i][w] / 1e3
        b.bar(g + 1.5 * W, v, W, color=CPU, **EDGE)
        vals.append(v)
    log_axis(b, math.floor(math.log10(min(vals))), math.ceil(math.log10(max(vals) * 1.2)))
    b.set_xticks(range(len(imgs)))
    cts = [data.ciphertexts(i) for i in imgs]
    b.set_xticklabels([f"{i}\n({n} ct{'s' if n > 1 else ''})" for i, n in zip(imgs, cts)], linespacing=0.95)
    panel(b, len(imgs))
    KEY = dict(frameon=False, fontsize=7.8, handlelength=0.95, handleheight=0.95, handletextpad=0.4, labelspacing=0.18,
               borderpad=0, borderaxespad=0.25, loc="upper left")
    sw = lambda col, hat=None: Patch(facecolor=col, hatch=hat, **EDGE)
    if c == 0:    # who: the systems, in bar order
        a.legend([sw(BUD["512"]), sw(BUD["2048"]), sw(BUD["1024"]), sw(CPU)], ["PIM-512", "PIM-2048", "PIM-1024", "CPU (1 core)"],
                 ncol=2, columnspacing=1.0, **KEY)
    if c == 1:    # what: the parts of a PIM bar, in stacking order
        a.legend([sw(HOST, H.HOST_H), sw(XFER), tuple(sw(BUD[k]) for k in BUD)],
                 ["CPU rearrangement", "CPU\u2013DPU transfer", "DPU computation"],
                 handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, **KEY)
    if c == 0:
        a.set_ylabel("Latency (s)")
        b.set_ylabel("Latency (s)")

mid = (L + Rm) / 2
fig.text(mid, rows[0][0] - 0.072, "(a) Limb count, one ciphertext", ha="center", va="top", fontsize=8.5)
fig.text(mid, rows[1][0] - 0.112, "(b) Image size in pixels per side (ciphertexts), 30 limbs", ha="center", va="top", fontsize=8.5)
fig.savefig(H.output("figure5.pdf"), bbox_inches="tight", pad_inches=0.02)
