"""Fig. 6: example operation-informed control trajectories.

The three lowest-numbered test trajectories of each maneuver family (B, C, D, F), rebuilt from
their prescribed moves in configs/operational_manifest.json, with the 45 degree initial
equilibrium angle as a gray dashed line. No data download is needed.
Writes: outputs/figures/fig06_operational_controls.{pdf,png}.
Run: python scripts/figures/fig06_operational_controls.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from mace_uq import paths
from mace_uq.controls.operational import RECIPE, TIME, control
from mace_uq.io import operational_manifest
from mace_uq.plotting import MM, STYLE, TEXT_WIDTH_MM, panel, save

HEIGHT_MM = 110 * TEXT_WIDTH_MM / 178
PER_FAMILY = 3
LABELS = ("Single maneuver and hold", "Successive maneuvers and holds",
          "Maneuver and return", "Bidirectional maneuvers")


def main():
    manifest = operational_manifest()
    if manifest.get("recipe") != RECIPE:
        raise ValueError(f"Expected the {RECIPE} maneuvers")
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH_MM*MM, HEIGHT_MM*MM), sharex=True, layout="constrained")
        for ax, family, label, letter in zip(axes.flat, "BCDF", LABELS, "abcd"):
            group = sorted((p for p in manifest["profiles"] if p["split"] == "test" and p["family"] == family),
                           key=lambda p: p["id"])[:PER_FAMILY]
            for number, (p, color, ls) in enumerate(zip(group, ["#355C7D", "#2A9D8F", "#E76F51"], ["-", "--", ":"]), 1):
                angle, _ = control(p["moves"])
                ax.plot(TIME, angle, color=color, ls=ls, lw=1, label=f"Trajectory {number}")
            ax.axhline(45, color=".6", ls="--", lw=.5)
            ax.set(xlim=(0, 200), xticks=[0, 50, 100, 150, 200])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.margins(y=.08)
            panel(ax, letter, label)
            if family == "C":
                ax.legend(frameon=False, ncol=1, loc="upper left", fontsize=7.5, handlelength=2.5)
        for ax in axes[-1]:
            ax.set_xlabel("Time (s)")
        for ax in axes[:, 0]:
            ax.set_ylabel("Drum angle (°)")
        save(fig, paths.output_dir("figures"), "fig06_operational_controls")


if __name__ == "__main__":
    main()
