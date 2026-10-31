"""Ensemble error on stochastic validation trajectory 02697, whose drum angle leaves the training range.

Compares the trajectory's maximum drum angle with the largest angle in the 5,000 training controls,
reruns the ten members on it with the recursive forecast, and reports the largest ensemble-mean
error of the fuel temperature and the sign of each member's error at that step.
Needs torch and the scaled data set (datasets/scaled_split/...).
Writes: outputs/numbers/validation_outlier.json.
Run: python scripts/analysis/validation_outlier.py [--device cpu]
"""
from __future__ import annotations

import argparse

import h5py
import numpy as np

from mace_uq import paths
from mace_uq.io import read_scaler, write_json
from mace_uq.model import load_ensemble
from mace_uq.rollout import ensemble, runtime_settings

TARGET = "results_drum_profile_02697"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    stats, meta = read_scaler()
    T = meta["target_names"]
    jf = T.index("Tf")
    xs, xm = stats["x"]["span"][-1], stats["x"]["min"][-1]
    span, lo = stats["y"]["span"], stats["y"]["min"]
    with h5py.File(paths.data(paths.SCALED_DATASET), "r") as f:
        train_max = max(float((f[f"train/files/{k}/X"][:, -1, -1] * xs + xm).max()) for k in f["train/files"])
        g = f[f"val/files/{TARGET}"]
        x, y = g["X"][()].astype(np.float32), g["Y"][()]
    theta = x[:, -1, -1] * xs + xm
    device, _ = runtime_settings(args.device, threads=1)
    members, mean, _ = ensemble(load_ensemble(device), x, stats)
    err = (mean[:, jf] - y[:, jf]) * span[jf]
    k = int(np.abs(err).argmax())
    member_err = (members[:, k, jf] - y[k, jf]) * span[jf]
    out = dict(trajectory=TARGET, drum_angle_max_deg=float(theta.max()), training_drum_angle_max_deg=train_max,
               Tf_mean_error_max_K=float(np.abs(err).max()), time_of_max_s=float(0.4 * k),
               member_errors_at_max_K=member_err.tolist(),
               members_same_sign=bool(np.all(np.sign(member_err) == np.sign(err[k]))))
    write_json(paths.output_dir("numbers") / "validation_outlier.json", out)
    print(out)


if __name__ == "__main__":
    main()
