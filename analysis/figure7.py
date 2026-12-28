"""Figure 7: latency of future PIM designs, one hardware change added per row. Reads results/future/designs.csv, which
results/README.md documents. Usage: python3 analysis/figure7.py"""
import csv
import math

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

import data
import style as H

with open(data.path("future", "designs.csv")) as f:
    DESIGNS = {r["design"]: r for r in csv.DictReader(line for line in f if not line.startswith("#"))}
PANELS = [("hmult", "HMult"), ("conv32", "MatVec 32\u00d732"), ("basisext", "BasisExt"), ("polyeval", "PolyEval"), ("conv64", "MatVec 64\u00d764")]


def main():
    """One named row per design and per CPU/GPU system, one panel per operation: no legend is needed.
    Colour marks what a step adds: network (blue), arithmetic (peach), more DPUs (green)."""
    H.setup()
    NETC, ARITH, SCALE = "#8DB4DE", "#F4B183", "#A9D18E"
    ROWS = [("PIM", "PIM-Baseline", H.GREY), ("Net", "+ PIMnet", NETC), ("Mul", "+ mod. mult.", ARITH),
            ("Benes", "+ Bene\u0161 network", NETC), ("Ideal", "+ ideal network", NETC), ("Clock", "+ high clock", ARITH),
            ("2x", "+ 2\u00d7 DPUs", SCALE), None,
            ("CPU", "CPU (1 core)", "white"), ("Phantom", "Phantom, A100", "white"),
            ("CheddarA100", "Cheddar, A100", "white"), ("CheddarH100", "Cheddar, H100 (est.)", "white")]
    y, ys = 0.0, []
    for r in ROWS:
        ys.append(y)
        y -= 0.45 if r is None else 1.0
    panels = [({k: float(v[op]) for k, v in DESIGNS.items()}, title) for op, title in PANELS]
    fig = plt.figure(figsize=(7.16, 2.1))
    L, R, g, G = 0.148, 0.998, 0.010, 0.030   # g: gap inside (a), G: gap before (b)
    w = (R - L - 3 * g - G) / 5
    for c, (d, title) in enumerate(panels):
        ax = fig.add_axes([L + c * (w + g) + (G - g if c == 4 else 0), 0.155, w, 0.75])
        hi = math.log10(d["PIM"])
        ax.set_xscale("log")
        x0 = 10 ** (hi - 5.0)   # same decades in every panel, so equal lengths mean equal ratios
        ax.set_xlim(x0, x0 * 10 ** (5.0 + 1.55))
        for k, ls in (("CPU", (0, (4, 2))), ("Phantom", (0, (1, 1.3)))):   # carry the two references up to the designs
            yk = ys[[r and r[0] for r in ROWS].index(k)]
            ax.plot([d[k]] * 2, [yk, 0.62], color="black", lw=0.8, ls=ls, zorder=1)
        for r, yy in zip(ROWS, ys):
            if r is None:
                continue
            k, _, col = r
            ax.barh(yy, d[k] - x0, 0.70, left=x0, color=col, zorder=2, **H.EDGE)
            s_ = d["PIM"] / d[k]
            t = (f"{d[k]:.0f} s" if d[k] >= 10 else f"{d[k]:.2g} s") if k == "PIM" else (f"{s_:,.0f}\u00d7" if s_ >= 10 else f"{s_:.1f}\u00d7")
            ax.text(d[k] * 1.25, yy - 0.03, t, ha="left", va="center", fontsize=7.5, zorder=4,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
        ax.set_ylim(ys[-1] - 0.62, 0.62)
        ax.set_yticks([yy for r, yy in zip(ROWS, ys) if r])
        ax.set_yticklabels([r[1] for r in ROWS if r] if c == 0 else [], fontsize=8)
        ax.tick_params(axis="y", length=0, pad=2)
        e0 = math.ceil(math.log10(x0) + 0.05)
        ax.xaxis.set_major_locator(FixedLocator([10.0 ** e for e in range(e0 + e0 % 2, int(hi) + 2, 2)]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_title(title, pad=2.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.text(L + (4 * w + 3 * g) / 2, 0.0, "(a) Latency (s) at 25 limbs", ha="center", va="bottom", fontsize=H.FS)
    fig.text(R - w / 2, 0.0, "(b) Latency (s) at 30 limbs", ha="center", va="bottom", fontsize=H.FS)
    fig.savefig(H.output("figure7.pdf"), bbox_inches="tight", pad_inches=0.02)


main()
