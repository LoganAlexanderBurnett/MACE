"""Fig. 5: the 5,000 simulated training trajectories.

Drum angle and the 15 outputs of every trajectory in the training split
(configs/splits/train_manifest.json), drawn from the simulator result files of batches 1-3.
Reactor power P = 6n MW is shown in place of n. Dense lines are rasterized inside a vector PDF.
Reads: sim_profiles/batch_000{1,2,3}/results_drum_profile_*.csv (training split only, ~1.3 GB).
Writes: outputs/figures/fig05_generated_transient_dataset.{pdf,png}.
Run: python scripts/figures/fig05_training_dataset.py
"""
from __future__ import annotations

import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from mace_uq import paths
from mace_uq.io import manifest
from mace_uq.plotting import MM, STYLE, save

DISPLAY = ("drumAngleDeg", "TN2", "Tm", "Thp", "Tf", "Tsg", "T_steam_out",
           "x_steam_out", "c[1]", "c[2]", "c[3]", "c[4]", "c[5]", "c[6]", "P_MW", "rho_dollars")
LABELS = (r"$\theta$ (degree)", r"$T_{N2}$ (K)", r"$T_m$ (K)", r"$T_{hp}$ (K)",
          r"$T_f$ (K)", r"$T_{sg}$ (K)", r"$T_{\mathrm{steam,out}}$ (K)", r"$x_{\mathrm{steam,out}}$ (–)",
          *[rf"$c_{i}$" for i in range(1, 7)], r"$P$ (MW)", r"$\rho_{\$}$ (dollars)")


def read_columns(path, names):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [s.strip() for s in (reader.fieldnames or [])]
        rows = [[float(row[n]) if row[n].strip() else np.nan for n in names] for row in reader]
    return np.asarray(rows, dtype=np.float64)


def main():
    names = sorted(manifest("train"))
    if len(names) != len(set(names)) or len(names) != 5000:
        raise ValueError("Expected 5,000 distinct training trajectories")
    files = [paths.simulation_dir(n) / f"{n}.csv" for n in names]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(4, 4, figsize=(178*MM, 155*MM), sharex=True, layout="constrained")
        for start in range(0, len(files), 100):
            chunks = [[] for _ in DISPLAY]
            for file in files[start:start+100]:
                a = read_columns(file, ("t", *DISPLAY))
                if not np.isfinite(a).all() or np.any(np.diff(a[:, 0]) <= 0) or a[0, 0] != 0 or a[-1, 0] != 200:
                    raise ValueError(f"{file.name}: invalid simulator trajectory")
                for j in range(len(DISPLAY)):
                    chunks[j].append(a[:, [0, j+1]])
            for j, ax in enumerate(axes.flat):
                color = "black" if j in (0, 15) else "#e377c2" if j == 14 else "#006400" if 8 <= j < 14 else "#d62728"
                ax.add_collection(LineCollection(chunks[j], colors=color, linewidths=.25, alpha=.12,
                                                 rasterized=True), autolim=True)
                ax.autoscale_view()
            print(f"read {min(start+100, len(files))}/{len(files)} trajectories", flush=True)
        for ax, label in zip(axes.flat, LABELS):
            ax.set_title(label, fontsize=8, pad=3)
            ax.set_xlim(0, 200)
            ax.set_xticks([0, 100, 200])
            ax.grid(alpha=.15)
            ax.tick_params(labelsize=6)
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        fig.supxlabel("Time (s)", fontsize=8)
        save(fig, paths.output_dir("figures"), "fig05_generated_transient_dataset")


if __name__ == "__main__":
    main()
