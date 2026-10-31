"""Fig. 8: prediction bands on the stochastic test set.

(a) Mean pointwise coverage of the two Horizon bands over forecast time, from the first
    predicted step (step 0 is the equilibrium, where every band covers).
(b) Whole-trajectory coverage of each output for the two Trajectory bands, outputs grouped as
    neutronics and thermal-hydraulic variables.
(c), (d) Mean scaled width and mean interval score of the Horizon, Trajectory and Joint bands,
    with the reduction of each MACE band relative to the absolute-error band for the same event.
Calibration on the 1,000 stochastic calibration trajectories, test on the 2,000 stochastic test
trajectories, in scaled space.
Writes: outputs/figures/fig08_stochastic_uq_performance.{pdf,png}, outputs/numbers/fig08.json.
Run: python scripts/figures/fig08_stochastic_uq.py
"""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np

from mace_uq import paths
from mace_uq.conformal import ALPHA, METHODS, half_widths
from mace_uq.io import load_forecasts, write_json
from mace_uq.plotting import COLORS, GROUPS, MM, STYLE, SYMBOL, TARGET, TEXT_WIDTH_MM, TIME, save

PAIRS = (("Horizon", "Abs-Horizon", "MACE-Horizon"), ("Trajectory", "Abs-Trajectory", "MACE-Trajectory"),
         ("Joint", "Abs-Joint", "MACE-Joint"))


def metrics():
    sets, T = load_forecasts()
    cal, te = sets["stoch_cal"], sets["stoch_test"]
    y, mu = te["truth"], te["mean"]
    out = {"names": T}
    for m, h in half_widths(cal, te).items():
        lo, hi = mu - h, mu + h
        inside = (y >= lo) & (y <= hi)
        w = (2 * h).astype(np.float64)
        score = w + (2 / ALPHA) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0)).astype(np.float64)
        out[m] = dict(pointwise=inside.mean(axis=(0, 2)),
                      pointwise_pooled=float(inside.mean()),
                      trajectory_by_output=inside.all(axis=1).mean(axis=0),
                      trajectory_pooled=float(inside.all(axis=1).mean()),
                      joint=float(inside.all(axis=(1, 2)).mean()),
                      width=float(w.mean()), interval_score=float(score.mean()))
    return out, len(cal["truth"]), len(te["truth"])


def panel_a(ax, r):
    s = TIME > 0
    for m in ("Abs-Horizon", "MACE-Horizon"):
        ax.plot(TIME[s], r[m]["pointwise"][s], color=COLORS[m], lw=1.1, label=m)
    ax.axhline(.95, **TARGET)
    lo = min(r[m]["pointwise"][s].min() for m in ("Abs-Horizon", "MACE-Horizon"))
    hi = max(r[m]["pointwise"][s].max() for m in ("Abs-Horizon", "MACE-Horizon"))
    pad = 0.1 * (hi - lo)
    ax.set(xlim=(0, 200), ylim=(lo - pad, hi + pad), xticks=[0, 50, 100, 150, 200],
           xlabel="Forecast time (s)", ylabel="Mean pointwise coverage")
    ax.set_title("(a) Horizon bands, pointwise coverage", loc="left", pad=12)
    ax.legend(frameon=False, loc="lower left")


def panel_b(ax, r):
    T = r["names"]
    x, ticks, labels, values = 0, [], [], []
    for g, (group, names) in enumerate(GROUPS):
        start = x
        for name in names:
            j = T.index(name)
            for m, marker, dx in (("Abs-Trajectory", "o", -0.14), ("MACE-Trajectory", "s", 0.14)):
                v = r[m]["trajectory_by_output"][j]
                ax.plot(x + dx, v, marker, color=COLORS[m], ms=3.6, mec="white", mew=0.4, zorder=3)
                values.append(v)
            ticks.append(x); labels.append(SYMBOL[name]); x += 1
        ax.text((start + x - 1) / 2, 1.02, group, ha="center", va="bottom", fontsize=7,
                transform=ax.get_xaxis_transform())
        if g < len(GROUPS) - 1:
            ax.axvline(x - 0.5, color="#cccccc", lw=0.6)
    ax.axhline(.95, **TARGET)
    ax.set_xticks(ticks, labels, rotation=50, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, x - 0.4)
    ax.set_ylim(min(values) - 0.004, max(max(values), 0.95) + 0.004)
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.005))
    ax.set_ylabel("Whole-trajectory coverage")
    ax.set_title("(b) Trajectory bands, coverage by output", loc="left", pad=12)
    for m, marker in (("Abs-Trajectory", "o"), ("MACE-Trajectory", "s")):
        ax.plot([], [], marker, color=COLORS[m], ms=3.6, label=m)
    ax.legend(frameon=False, loc="lower right", ncol=2, handletextpad=0.2, columnspacing=1.0)


def panel_bars(ax, r, key, title, ylabel):
    pos = []
    for p, (event, a, b) in enumerate(PAIRS):
        for k, m in enumerate((a, b)):
            xx = p * 2.6 + k
            ax.bar(xx, r[m][key], width=0.85, color=COLORS[m])
            pos.append(xx)
        cut = 1 - r[b][key] / r[a][key]
        ax.annotate(f"−{100 * cut:.1f}%", (p * 2.6 + 1, r[b][key]), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7)
        ax.text(p * 2.6 + 0.5, -0.09, event, ha="center", va="top", fontsize=8, transform=ax.get_xaxis_transform())
    ax.set_xticks(pos, ["Abs", "MACE"] * 3, fontsize=7)
    ax.set_ylim(0, 1.15 * max(r[m][key] for _, a, b in PAIRS for m in (a, b)))
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")


def main():
    r, n_cal, n_test = metrics()
    with plt.rc_context({**STYLE, "font.size": 8, "legend.fontsize": 7, "axes.titlesize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7}):
        fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH_MM * MM, 135 * MM), layout="constrained")
        panel_a(axes[0, 0], r)
        panel_b(axes[0, 1], r)
        panel_bars(axes[1, 0], r, "width", "(c) Mean scaled width", "Scaled width")
        panel_bars(axes[1, 1], r, "interval_score", "(d) Mean interval score", "Scaled interval score")
        for ax in axes.flat:
            ax.grid(alpha=.14, axis="y")
            ax.tick_params(length=2, pad=1.5)
        save(fig, paths.output_dir("figures"), "fig08_stochastic_uq_performance")

    s = TIME > 0
    horizon = np.concatenate([r[m]["pointwise"][s] for m in ("Abs-Horizon", "MACE-Horizon")])
    trajectory = np.concatenate([r[m]["trajectory_by_output"] for m in ("Abs-Trajectory", "MACE-Trajectory")])
    numbers = {m: {k: v for k, v in r[m].items() if k != "pointwise"} for m in METHODS}
    numbers.update(
        pointwise_coverage_after_step0_range=[float(horizon.min()), float(horizon.max())],
        trajectory_coverage_by_output_range=[float(trajectory.min()), float(trajectory.max())],
        reduction={b: dict(width=1 - r[b]["width"] / r[a]["width"],
                           interval_score=1 - r[b]["interval_score"] / r[a]["interval_score"]) for _, a, b in PAIRS},
        # Sampling SD of a coverage of 0.95 estimated from n_test trajectories with a quantile from n_cal.
        coverage_sampling_sd=math.sqrt(0.95 * 0.05 * (1 / n_test + 1 / n_cal)))
    write_json(paths.output_dir("numbers") / "fig08.json", numbers)


if __name__ == "__main__":
    main()
