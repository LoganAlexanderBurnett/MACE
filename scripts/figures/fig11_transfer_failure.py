"""Fig. 11: stochastic calibration applied to the operation-informed test set.

(a) MACE-Trajectory whole-trajectory coverage of each output on the 2,000 operation-informed test
    trajectories, with the original stochastic calibration (transferred) and with the
    operation-informed calibration (recalibrated).
(b) Pointwise miss rate of MACE-Horizon with the stochastic calibration against the time since the
    last change in drum velocity, for reactor power, fuel temperature and reactivity. Each change
    starts a window that ends at the next change; each 0.4 s bin averages over all windows that
    reach it.
Writes: outputs/figures/fig11_transfer_failure.{pdf,png}, outputs/numbers/fig11.json.
Run: python scripts/figures/fig11_transfer_failure.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from mace_uq import paths
from mace_uq.conformal import covered, quantiles
from mace_uq.controls.operational import steps_since_change
from mace_uq.io import load_forecasts, write_json
from mace_uq.plotting import DT, GROUPS, MM, STYLE, SYMBOL, TARGET, TEXT_WIDTH_MM, save

HEIGHT_MM = 95
MAXLAG = 76                                   # 30 s
STOCH_CAL, OP_CAL = "#000000", "#8c8c8c"      # calibration source, not a method, so no method colors
DETAIL = [("n", "Reactor power"), ("Tf", "Fuel temperature"), ("rho_dollars", "Reactivity")]
LINESTYLE = {"n": ("-.", "#8c8c8c"), "Tf": ("--", "#555555"), "rho_dollars": ("-", "#111111")}


def main():
    sets, T = load_forecasts()
    op = sets["op_test"]
    q_stoch, q_op = quantiles(sets["stoch_cal"]), quantiles(sets["op_cal"])
    since = steps_since_change(op["control"])
    t_axis = np.arange(MAXLAG) * DT
    prof = lambda v: np.array([v[since == k].mean() for k in range(MAXLAG)])
    traj_cov = {label: covered(op, q["trajectory"]).all(axis=1).mean(axis=0)
                for label, q in (("transferred", q_stoch), ("recalibrated", q_op))}

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(TEXT_WIDTH_MM*MM, HEIGHT_MM*MM), layout="constrained")
        grid = fig.add_gridspec(2, 1, height_ratios=[1.45, 1.1])
        ax_a = fig.add_subplot(grid[0])
        ax_b = fig.add_subplot(grid[1])

        x, ticks, labels, points = 0, [], [], []
        for g, (group, names) in enumerate(GROUPS):
            start = x
            for name in names:
                j = T.index(name)
                for label, color, marker, dx in (("transferred", STOCH_CAL, "o", -0.14), ("recalibrated", OP_CAL, "s", 0.14)):
                    cov = traj_cov[label][j]
                    ax_a.plot(x + dx, cov, marker, color=color, ms=3.6, mec="white", mew=0.4, zorder=3)
                    points.append((x + dx, cov))
                ticks.append(x); labels.append(SYMBOL[name]); x += 1
            ax_a.text((start + x - 1) / 2, 1.03, group, ha="center", va="bottom", fontsize=7,
                      transform=ax_a.get_xaxis_transform())
            if g < len(GROUPS) - 1:
                ax_a.axvline(x - 0.5, color="#cccccc", lw=0.6)
        ax_a.axhline(0.95, **TARGET)
        ax_a.set_xticks(ticks, labels, rotation=35, ha="right", rotation_mode="anchor")
        ax_a.set_xlim(-0.6, x - 0.4)
        ax_a.set_ylim(0, 1.06)
        ax_a.set_ylabel("Whole-trajectory coverage")
        ax_a.set_title("(a) MACE-Trajectory, operation-informed test trajectories", loc="left", pad=12)
        ax_a.grid(alpha=.18, axis="y")
        ax_a.plot([], [], "o", color=STOCH_CAL, ms=3.6, label="Original stochastic calibration (transferred)")
        ax_a.plot([], [], "s", color=OP_CAL, ms=3.6, label="Operation-informed calibration (recalibrated)")
        ax_a.plot([], [], **TARGET, label="Nominal 0.95")
        leg = ax_a.legend(loc="lower left", fontsize=6.5, framealpha=0.9, edgecolor="#cccccc",
                          handletextpad=0.3, borderaxespad=0.4)

        miss = ~covered(op, q_stoch["horizon"])
        for name, title in DETAIL:
            ls, color = LINESTYLE[name]
            ax_b.plot(t_axis, prof(miss[..., T.index(name)].astype(float)), ls=ls, color=color, lw=1.2, label=title)
        ax_b.legend(loc="upper right", fontsize=6.5)
        ax_b.axhline(0.05, **TARGET)
        ax_b.text(30, 0.05, " 0.05", va="center", fontsize=6.5, color="gray")
        ax_b.set_xlim(0, 30)
        ax_b.set_ylim(0, 0.9)
        ax_b.set_xlabel("Time since last change in drum velocity (s)")
        ax_b.set_ylabel("Pointwise miss rate")
        ax_b.set_title("(b) MACE-Horizon with original stochastic calibration", loc="left", fontsize=8)
        ax_b.grid(alpha=.18)

        # The legend in (a) must not cover any marker.
        fig.canvas.draw()
        box = leg.get_window_extent().transformed(ax_a.transData.inverted())
        inside = [(px, py) for px, py in points if box.x0 - 0.2 <= px <= box.x1 + 0.2 and box.y0 <= py <= box.y1 + 0.03]
        if inside:
            raise RuntimeError(f"Legend in (a) overlaps markers {inside}")
        save(fig, paths.output_dir("figures"), "fig11_transfer_failure")

    counts = [int((since == k).sum()) for k in range(MAXLAG)]
    write_json(paths.output_dir("numbers") / "fig11.json", dict(
        trajectory_coverage={label: dict(zip(T, v.tolist())) for label, v in traj_cov.items()},
        windows_per_bin=dict(at_0s=counts[0], at_last_bin=counts[-1], last_bin_s=float(t_axis[-1]))))
    for j, name in enumerate(T):
        print(f"{name:12s} transferred {traj_cov['transferred'][j]:.4f}  recalibrated {traj_cov['recalibrated'][j]:.4f}")
    print(f"windows per time bin: {counts[0]} at 0 s, {counts[-1]} at {t_axis[-1]:.1f} s")


if __name__ == "__main__":
    main()
