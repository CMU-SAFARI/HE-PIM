"""Shared figure style. Every text is at least 7 pt at the printed size. The paper uses Calibri. Without it, the first
installed font of FONTS is used, so label positions can differ slightly from the paper."""
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

FULL, COL = 7.16, 3.5  # printed widths (in)
FS = 8.5    # base font size (Calibri runs small)
FS_S = 7.5  # smallest text (ticks, value labels)

# pastels: blue, green, peach, pink, yellow, lavender, grey
BLUE, GREEN, PEACH, PINK, YELLOW, LAV, GREY = "#9DC3E6", "#C5E0B4", "#F8CBAD", "#F4D0E4", "#FFE699", "#B4A7D6", "#D9D9D9"
# PIM DPU budgets (one hue each), CPU grey, GPUs pink
BUD = {"512": GREEN, "1024": BLUE, "2048": LAV}
PIM4 = [GREEN, BLUE, LAV, "#8FAADC"]
CPU_F, CPU_L = GREY, "#7f7f7f"
PHANTOM, CHEDDAR_A100, CHEDDAR_H100 = PINK, "#E39BC0", "#B0517F"
# latency breakdown
DPU_C, XFER_C, HOST_C, SWITCH_C = BLUE, PEACH, YELLOW, "#EDEDED"
HOST_H, SWITCH_H = "////", "xxx"
# end-to-end categories
E2E_CONV, E2E_KS, E2E_BOOT = GREEN, PEACH, YELLOW

EDGE = dict(edgecolor="black", linewidth=0.7)
FONTS = ("Calibri", "Carlito", "Arial", "Liberation Sans", "DejaVu Sans")
_DF = "/Applications/Microsoft Word.app/Contents/Resources/DFonts"  # Calibri of Microsoft Office on macOS


def setup():
    from matplotlib import font_manager
    for f in ("Calibri.ttf", "Calibrib.ttf", "Calibrii.ttf", "Calibriz.ttf"):
        if os.path.exists(os.path.join(_DF, f)):
            font_manager.fontManager.addfont(os.path.join(_DF, f))
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in FONTS if f in installed)
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": f"{font}:bold", "mathtext.it": f"{font}:bold:italic",
                         "mathtext.bf": f"{font}:bold", "mathtext.sf": f"{font}:bold"})  # exponents and symbols in the same font
    plt.rcParams.update({"font.family": font, "font.weight": "bold", "font.size": FS,
                         "axes.labelweight": "bold", "axes.titleweight": "bold", "axes.titlesize": FS,
                         "axes.labelsize": FS, "xtick.labelsize": FS_S + 0.5, "ytick.labelsize": FS_S + 0.5,
                         "legend.fontsize": FS_S + 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.linewidth": 0.9, "hatch.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
                         "axes.labelpad": 2.0, "xtick.major.pad": 2.0, "ytick.major.pad": 1.5})


def grid(ax, axis="y"):
    (ax.yaxis if axis == "y" else ax.xaxis).grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)


def patch(color, label, hatch=None):
    return Patch(facecolor=color, hatch=hatch, label=label, **EDGE)


def output(name):
    """path of a figure: figures/<name>, or $HEPIM_FIGURES/<name>"""
    d = os.environ.get("HEPIM_FIGURES", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures"))
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)
