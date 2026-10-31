"""Shared figure settings: fonts, sizes, method colors, output names and units.

Figures are drawn at the journal text width (6.5 in, 165.1 mm) so that 8 pt fonts print
at 8 pt. Method colors are from the Okabe-Ito palette and are the same in every figure.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MM = 1 / 25.4
TEXT_WIDTH_MM = 165.1
TEXT_WIDTH_IN = 6.5
TIME = np.linspace(0, 200, 501)
DT = 0.4
POWER_MW_PER_N = 6.0          # reactor power P = 6 n MW, for display only

STYLE = {"font.family": "DejaVu Serif", "font.size": 8,
         "mathtext.fontset": "dejavuserif", "axes.labelsize": 8,
         "legend.fontsize": 7, "axes.titlesize": 9,
         "pdf.fonttype": 42, "svg.fonttype": "none"}

COLORS = {"MACE-Horizon": "#009E73", "Abs-Horizon": "#0072B2", "MACE-Trajectory": "#CC79A7",
          "Abs-Trajectory": "#D55E00", "MACE-Joint": "#E69F00", "Abs-Joint": "#56B4E9"}
TARGET = dict(color="gray", ls=":", lw=.9)      # nominal coverage line

# Output order of the 4x4 panels, and the five outputs of the main representative figures.
ORDER = ("TN2", "Tm", "Thp", "Tf", "Tsg", "T_steam_out", "x_steam_out",
         "c[1]", "c[2]", "c[3]", "c[4]", "c[5]", "c[6]", "n", "rho_dollars")
KEY = ("n", "rho_dollars", "Tf", "T_steam_out", "x_steam_out")
GROUPS = [("Neutronics", ["n", "c[1]", "c[2]", "c[3]", "c[4]", "c[5]", "c[6]", "rho_dollars"]),
          ("Thermal-hydraulic", ["TN2", "Tm", "Thp", "Tf", "Tsg", "T_steam_out", "x_steam_out"])]
SYMBOL = {"TN2": r"$T_{N_2}$", "Tm": r"$T_m$", "Thp": r"$T_{hp}$", "Tf": r"$T_f$", "Tsg": r"$T_{sg}$",
          **{f"c[{i}]": rf"$c_{i}$" for i in range(1, 7)}, "n": r"$P$",
          "rho_dollars": r"$\rho_{\$}$", "T_steam_out": r"$T_{\mathrm{steam,out}}$",
          "x_steam_out": r"$x_{\mathrm{steam,out}}$"}
LABEL = {"TN2": r"$T_{N2}$ (K)", "Tm": r"$T_m$ (K)", "Thp": r"$T_{hp}$ (K)", "Tf": r"$T_f$ (K)",
         "Tsg": r"$T_{sg}$ (K)", "T_steam_out": r"$T_{\mathrm{steam,out}}$ (K)",
         "x_steam_out": r"$x_{\mathrm{steam,out}}$ (–)", "n": r"$P$ (MW)", "rho_dollars": r"$\rho_{\$}$ (\$)",
         **{f"c[{i}]": rf"$c_{i}$" for i in range(1, 7)}}

# Representative-trajectory figures: simulator and ensemble mean lines, filled bands.
LW = 0.5
SIM = dict(color="k", lw=LW, zorder=4)
MEAN = dict(color="#E41A1C", lw=LW, ls=(0, (2.4 / LW, 1.2 / LW)), zorder=5)
FILL_ALPHA = 0.45
REPRESENTATIVE_RC = {**STYLE, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.formatter.useoffset": False}


def panel(ax, letter, title=None):
    ax.set_title(f"({letter})" + (f" {title}" if title else ""), loc="left")
    ax.grid(alpha=.18)


def tint(method):
    """Method color at FILL_ALPHA over white, opaque, so overlapping bands keep their own color."""
    c = np.array(matplotlib.colors.to_rgb(COLORS[method]))
    return tuple(FILL_ALPHA * c + (1 - FILL_ALPHA))


def style_axis(ax):
    ax.set_xlim(0, 200)
    ax.grid(alpha=0.15)
    ax.tick_params(length=2, pad=1.5)
    ax.yaxis.set_major_locator(plt.MaxNLocator(3))


def physical(stats, targets):
    """Scaled-to-physical conversion of outputs, with n shown as P in MW."""
    lo = np.asarray(stats["y"]["min"], dtype=np.float64)
    span = np.asarray(stats["y"]["span"], dtype=np.float64)
    power = np.where(np.array(targets) == "n", POWER_MW_PER_N, 1.0)
    return (lambda a: (a.astype(np.float64) * span + lo) * power), span * power


def save(fig, out, stem, formats=("pdf", "png"), dpi=300):
    """Write the figure and close it; returns the written paths."""
    written = []
    for ext in formats:
        path = out / f"{stem}.{ext}"
        fig.savefig(path, dpi=dpi, facecolor="white")
        written.append(path)
    plt.close(fig)
    print("wrote", ", ".join(p.name for p in written))
    return written
