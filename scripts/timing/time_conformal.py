"""Cost of the MACE conformal step on saved forecasts (no inference).

Run with single-threaded numpy (for example OMP_NUM_THREADS=1) for the values in Table C.1.
Timed separately, for Horizon, Trajectory and Joint calibration:
  calibrate: scores |y - mu| / (sigma + eps) on the 1,000 stochastic calibration
             trajectories, reduction (none / max over time / max over time and
             outputs), and the k-th order statistic.
  band:      lower/upper bounds for the 2,000 stochastic test trajectories.
Loading the HDF5 forecasts is excluded. Median of repeats after one warm-up.
Writes: outputs/timing/conformal_timing.csv.
Run: python scripts/timing/time_conformal.py
"""
from __future__ import annotations

import csv
import math
import os
import statistics
import time

import h5py
import numpy as np

from mace_uq import paths

EPS, ALPHA = np.float32(1e-3), 0.05


def read(path):
    with h5py.File(path, "r") as f:
        names = list(f.keys())
        return [np.stack([f[n][k][()] for n in names]).astype(np.float32)
                for k in ("y_true_scaled", "ensemble_mean_scaled", "ensemble_std_scaled")]


def calibrate(truth, mean, spread, mode):
    s = np.abs(truth - mean) / (spread + EPS)
    if mode == "trajectory":
        s = s.max(axis=1)
    elif mode == "joint":
        s = s.max(axis=(1, 2))
    k = math.ceil((len(truth) + 1) * (1 - ALPHA))
    return np.partition(s, k - 1, axis=0)[k - 1]


def band(mean, spread, q):
    half = q * (spread + EPS)
    return mean - half, mean + half


def timed(fn, repeats):
    fn()
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return statistics.median(out)


def main(repeats=7):
    cal, test = read(paths.data(paths.STOCHASTIC_CAL)), read(paths.data(paths.STOCHASTIC_TEST))
    n_test = len(test[0])
    rows = []
    for mode in ("horizon", "trajectory", "joint"):
        q = calibrate(*cal, mode)
        t_cal = timed(lambda: calibrate(*cal, mode), repeats)
        t_band = timed(lambda: band(test[1], test[2], q), repeats)
        rows.append(dict(method=f"MACE-{mode}", calibrate_1000_traj_s=t_cal, band_2000_traj_s=t_band,
                         band_per_traj_ms=1e3*t_band/n_test))
        print(f"MACE-{mode:10s} calibrate (1,000 traj): {t_cal*1e3:7.1f} ms   "
              f"bands (2,000 traj): {t_band*1e3:7.1f} ms   per trajectory {1e3*t_band/n_test:.4f} ms")
    with open(paths.output_dir("timing") / "conformal_timing.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"numpy {np.__version__}, OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}")


if __name__ == "__main__":
    main()
