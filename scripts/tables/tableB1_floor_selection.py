"""Table B.1: selection of the floor eps on the stochastic calibration set only.

The 1,000 calibration trajectories are split 20 times (seeds 20261026-20261045) into 500 fit and
500 held-out trajectories. For each candidate eps, the MACE-Trajectory quantile of each output is
the 476th smallest of the 500 fit scores, k = ceil(501 (1 - alpha)), and is applied to the held-out
half. The selected eps has the smallest held-out mean scaled width averaged over the 20 splits
(ties to the smaller eps). Held-out whole-trajectory coverage, averaged over outputs, is a check
only. The test set is never read.
Writes: outputs/tables/tableB1_floor_selection.{tex,json}.
Run: python scripts/tables/tableB1_floor_selection.py
"""
from __future__ import annotations

import math

import h5py
import numpy as np

from mace_uq import paths
from mace_uq.tables import write

GRID = [1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
LABELS = [r"$10^{-6}$", r"$10^{-5}$", r"$10^{-4}$", r"$3\times10^{-4}$", r"$10^{-3}$", r"$3\times10^{-3}$", r"$10^{-2}$"]
SEEDS = list(range(20261026, 20261046))
ALPHA = 0.05


def main():
    with h5py.File(paths.data(paths.STOCHASTIC_CAL), "r") as f:
        names = sorted(f.keys())
        truth = np.stack([f[n]["y_true_scaled"][()] for n in names]).astype(np.float32)
        mean = np.stack([f[n]["ensemble_mean_scaled"][()] for n in names]).astype(np.float32)
        spread = np.stack([f[n]["ensemble_std_scaled"][()] for n in names]).astype(np.float32)
    err = np.abs(truth - mean)
    k = math.ceil((500 + 1) * (1 - ALPHA))
    width = np.zeros((len(SEEDS), len(GRID)))
    cover = np.zeros_like(width)
    for a, seed in enumerate(SEEDS):
        perm = np.random.default_rng(seed).permutation(len(names))
        fit, held = perm[:500], perm[500:]
        for b, eps in enumerate(GRID):
            e = np.float32(eps)
            q = np.sort((err[fit] / (spread[fit] + e)).max(axis=1), axis=0)[k - 1]
            half = q * (spread[held] + e)
            inside = (truth[held] >= mean[held] - half) & (truth[held] <= mean[held] + half)
            width[a, b] = (2 * half).mean()
            cover[a, b] = inside.all(axis=1).mean(axis=0).mean()
    narrowest = np.bincount(width.argmin(axis=1), minlength=len(GRID))
    mean_w = width.mean(axis=0)
    chosen = GRID[min(range(len(GRID)), key=lambda b: (mean_w[b], GRID[b]))]
    rows = [dict(eps=eps, width_mean=float(width[:, b].mean()), width_sd=float(width[:, b].std(ddof=1)),
                 coverage_mean=float(cover[:, b].mean()), coverage_sd=float(cover[:, b].std(ddof=1)),
                 seeds_narrowest=int(narrowest[b])) for b, eps in enumerate(GRID)]
    lines = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"$\epsilon$ & Held-out width & Held-out coverage & Splits where narrowest \\", r"\midrule"]
    for label, r in zip(LABELS, rows):
        lines.append(f"{label} & ${r['width_mean']:.5f}\pm{r['width_sd']:.5f}$ & "
                     f"${r['coverage_mean']:.4f}\pm{r['coverage_sd']:.4f}$ & {r['seeds_narrowest']} \\\\")
    tex = "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"
    write("tableB1_floor_selection", tex, data=dict(seeds=SEEDS, k=k, rows=rows, chosen_eps=chosen,
                                                     per_seed_width=width, per_seed_coverage=cover))
    print("chosen eps:", chosen)


if __name__ == "__main__":
    main()
