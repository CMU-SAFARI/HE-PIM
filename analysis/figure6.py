"""Figure 6: (a) the PIM system against the GPU libraries at 25 limbs. (b) End-to-end neural network inference.
Usage: python3 analysis/figure6.py"""
import matplotlib.pyplot as plt
import matplotlib.transforms
from matplotlib.ticker import FixedLocator, NullLocator, MaxNLocator

import data
import style as H

H.setup()
HALF = (3.54, 1.46)
AX_Y0, AX_H = 0.285, 0.675


def log_axis(ax, lo, hi):
    ax.set_yscale("log")
    ax.set_ylim(10 ** lo, 10 ** hi)
    ax.yaxis.set_major_locator(FixedLocator([10 ** e for e in range(lo, hi + 1)]))
    ax.yaxis.set_minor_locator(NullLocator())


def save(fig, name):
    # the two halves share one crop box, so their canvases stay identical
    fig.savefig(H.output(name), bbox_inches=matplotlib.transforms.Bbox([[0, 0], HALF]))
    plt.close(fig)


def gpu_batch(measured, polynomials):
    """Modeled A100 latency (s) of 1024 element-wise operations that each move `polynomials` polynomials. DRAM bandwidth
    limits these operations, so the model multiplies the bytes by the time per byte of the HAdd, PMul, and CMul
    measurements, which move 6, 5, and 7 polynomials. The value is the midpoint of the three estimates."""
    est = [measured[op] / n * polynomials * 1024 / 1e3 for op, n in (("prim_hadd", 6), ("prim_pmul", 5), ("prim_cmul", 7))]
    return (min(est) + max(est)) / 2


def gpu_values():
    """(workload, system) -> seconds"""
    vals = {}
    pim = data.table5_pim()
    for fam, name in (("phantom", "phantom_25.csv"), ("cheddar", "cheddar_lv24.csv")):
        d = data.gpu(name)
        if fam == "phantom":  # the prim_ rows of Phantom include the copy of a ciphertext, the tab2 rows do not
            ops = data.operations("gpu", "phantom_operations_25.csv")
            d.update({f"prim_{op}": ops[op] for op in ("hadd", "pmul", "cmul")})
        vals["cadd_x", fam], vals["scalarmul_x", fam] = gpu_batch(d, 3), gpu_batch(d, 4)
        vals["evalmod", fam] = d["evalmod"] / 1e3
        vals["bconv", fam] = data.gpu(name.replace(fam, fam + "_bconv"))["bconv"] / 1e3
    vals["conv32", "phantom"], vals["conv32", "cheddar"] = data.gpu_conv("phantom_nexus") / 1e3, data.gpu_conv("cheddar") / 1e3
    vals["evalmod", "phantom"] = data.gpu("phantom_evalmod59_25.csv")["evalmod"] / 1e3
    for w in ("cadd_x", "scalarmul_x"):
        vals[w, "pim2048"] = data.elementwise(w)
    for w in ("conv32", "bconv", "evalmod"):
        vals[w, "pim2048"] = pim[w]["total"] / 1e3
    return vals


def gpu_figure():
    """element-wise batches of 1024 ciphertexts and the 32x32 workloads"""
    vals = gpu_values()
    ops = [("cadd_x", "CAdd"), ("scalarmul_x", "ScalarMul"), ("conv32", "MatVec"), ("bconv", "BasisExt"), ("evalmod", "PolyEval")]
    fams = [("phantom", H.PHANTOM, "Phantom (A100)"), ("cheddar", H.CHEDDAR_A100, "Cheddar (A100)"), ("pim2048", H.BUD["2048"], "PIM-2048")]
    fig = plt.figure(figsize=HALF)
    ax = fig.add_axes([0.135, AX_Y0, 0.855, AX_H])
    w = 0.26
    for i, (k, _) in enumerate(ops):
        for j, (f, c, _) in enumerate(fams):
            v = vals.get((k, f))
            if v:
                ax.bar(i + (j - 1) * w, v, w, color=c, **H.EDGE)
    log_axis(ax, -4, 4)  # headroom for the key
    ax.set_yticks([10.0 ** e for e in range(-4, 5, 2)])
    ax.set_xticks(range(len(ops)))
    ax.set_xticklabels([l for _, l in ops], fontsize=H.FS_S)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(ops) - 0.45)
    for x in (1, 3, 4):
        ax.axvline(x - 0.5, color="#d9d9d9", lw=0.6, zorder=0)
    ax.axvline(1.5, color="black", lw=0.8, ls="--")
    H.grid(ax)
    tr = ax.get_xaxis_transform()
    ax.text(0.5, -0.17, "1024 ciphertexts", transform=tr, ha="center", va="top", fontsize=H.FS_S)
    ax.text(3.0, -0.17, "32\u00d732, 25 limbs", transform=tr, ha="center", va="top", fontsize=H.FS_S)
    ax.set_ylabel("Latency (s)")
    ax.legend(handles=[H.patch(c, l) for _, c, l in fams], frameon=False, loc="upper right", fontsize=H.FS_S + 0.3, handlelength=0.95,
              handleheight=0.95, handletextpad=0.4, labelspacing=0.18, borderpad=0, borderaxespad=0.3)
    save(fig, "figure6a.pdf")


def e2e_figure():
    e = {}
    cpu, pim, ks = data.lola()
    e["lola"] = dict(cpu=cpu, total=pim, conv=pim - ks, bconv=ks, evalmod=0)
    cpu, pim, ks, boot, boot_ks = data.lenet()
    e["lenet"] = dict(cpu=cpu, total=pim, conv=pim - ks - (boot - boot_ks), bconv=ks, evalmod=boot - boot_ks)
    # horizontal bars whose segments are named in place, so the panel needs no legend
    fig = plt.figure(figsize=HALF)
    lab = lambda t: f"{t:,.0f} s" if t > 100 else f"{t:.1f} s"
    segs = {"conv": (H.E2E_CONV, "Other"), "bconv": (H.E2E_KS, "Key switching"), "evalmod": (H.E2E_BOOT, "Rest of\nbootstr.")}
    for n, (net, title) in enumerate((("lola", "LoLA-$x^2$"), ("lenet", "LeNet-ReLU"))):
        ax = fig.add_axes([0.115, (0.645, 0.205)[n], 0.875, 0.235])
        c, p = e[net]["cpu"], e[net]
        ax.barh(1, c, 0.5, color=H.CPU_F, **H.EDGE)
        ax.text(c + p["total"] * 0.012, 1, lab(c), ha="left", va="center", fontsize=H.FS_S)
        left = 0
        for key, (col, name) in segs.items():
            v = p[key]
            if v <= 0:
                continue
            ax.barh(-0.12, v, 0.92, left=left, color=col, **H.EDGE)
            pct, share = f"{100 * v / p['total']:.0f}%", v / p["total"]
            ax.text(left + v / 2, -0.12, f"{name} {pct}" if share > 0.22 else pct, ha="center", va="center", fontsize=H.FS_S)
            if key == "evalmod":  # too narrow for its name, which goes in the free space above it
                ax.text(left + v, 1, "Rest of bootstrapping", ha="right", va="center", fontsize=H.FS_S)
            left += v
        ax.text(p["total"] * 1.012, -0.12, lab(p["total"]), ha="left", va="center", fontsize=H.FS_S)
        ax.set_yticks([1, -0.12])
        ax.set_yticklabels(["CPU", "PIM"])
        ax.set_ylim(-0.68, 1.38)
        ax.set_xlim(0, p["total"] * 1.13)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_title(title, pad=2, loc="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="x", pad=1)
    fig.text(0.55, 0.0, "Latency (s)", ha="center", va="bottom", fontsize=H.FS)
    save(fig, "figure6b.pdf")


gpu_figure()
e2e_figure()
