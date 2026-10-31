"""Forecast the stochastic calibration (1,000) and test (2,000) trajectories.

Each of the ten members runs the recursive rollout of mace_uq.rollout from the
first scaled input window of a trajectory, with the drum-angle inputs of the data
set. No training, simulation or scaler fitting. The HDF5 layout matches the
stochastic forecast files of the data archive, which are never overwritten.
Config: configs/forecasts_stochastic.json (data set path relative to MACE_DATA_ROOT).
Writes: outputs/forecasts/{calibration,test}_ensemble_forecasts_audit.h5 and forecast_metadata.json.
Run: python scripts/pipeline/06_forecast_stochastic.py [--splits cal test] [--limit N]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from mace_uq import paths
from mace_uq.io import manifest, profile_group, write_json
from mace_uq.rollout import FEEDBACK, MEMBERS, WINDOW, corrected_rollout, frozen_inputs


def write_profile(file, name, members, truth, control, stats):
    """Write one trajectory's ensemble forecast.

    Physical truth is the float32 descaling of the scaled Y array.
    """
    members = np.asarray(members, dtype=np.float32)
    truth = np.asarray(truth, dtype=np.float32)
    control = np.asarray(control, dtype=np.float32)
    n = truth.shape[1]
    if (members.shape != (MEMBERS, 501, n) or truth.shape != (501, n) or control.shape != (501,)
            or not all(np.all(np.isfinite(x)) for x in (members, truth, control))):
        raise ValueError(f"Invalid forecast shape/values for {name}")
    y_min = np.asarray(stats["y"]["min"], dtype=np.float32)
    y_span = np.asarray(stats["y"]["span"], dtype=np.float32)
    mean = members.mean(axis=0)
    spread = members.std(axis=0, ddof=0)
    mean_physical = mean*y_span+y_min
    two_sigma = np.float32(2)*(members*y_span+y_min).std(axis=0, ddof=0)
    g = file.create_group(name)
    for key, data in {
        "t": np.arange(501, dtype=np.float32),
        "control": control,
        "y_true_scaled": truth,
        "member_predictions_scaled": members,
        "ensemble_mean_scaled": mean,
        "ensemble_std_scaled": spread,
        "y_true_physical": truth*y_span+y_min,
        "ensemble_mean_physical": mean_physical,
        "ensemble_lower_2sigma_physical": mean_physical-two_sigma,
        "ensemble_upper_2sigma_physical": mean_physical+two_sigma,
    }.items():
        g.create_dataset(key, data=np.asarray(data, dtype=np.float32), compression="gzip")


def output_folder(out, overwrite, files):
    out = Path(out).resolve()
    root = paths.data_root()
    if out == root or root in out.parents:
        raise ValueError(f"Write outputs outside the data archive: {out}")
    existing = [out/f for f in files if (out/f).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Existing outputs (use --overwrite): {existing}")
    out.mkdir(parents=True, exist_ok=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=paths.CONFIGS/"forecasts_stochastic.json")
    p.add_argument("--splits", nargs="+", choices=("cal", "test"), default=["cal", "test"])
    p.add_argument("--limit", type=int, default=None, help="forecast only the first N trajectories of each split")
    p.add_argument("--out", type=Path, default=None, help="output folder (default outputs/forecasts)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None, help="overrides the config")
    args = p.parse_args()
    c = json.loads(args.config.read_text(encoding="utf-8"))
    files = {"cal": c["calibration_file"], "test": c["test_file"]}
    out = output_folder(args.out or paths.output_dir(c["output_subdir"]), args.overwrite,
                        [files[s] for s in args.splits])
    models, stats, names, _seed_x, runtime = frozen_inputs(args.device or c["device"], c["torch_threads"])
    profiles = {split: manifest(split)[:args.limit] for split in args.splits}
    metadata = dict(completed=False, feedback=FEEDBACK, member_count=MEMBERS, target_names=names,
                    profile_names=profiles, limit=args.limit, runtime=runtime,
                    physical_truth_representation="float32 inverse transform of scaled Y",
                    time_representation="indexed 0..500; physical dt=0.4 s")
    write_json(out/"forecast_metadata.json", metadata)
    x_min, x_span = np.float32(stats["x"]["min"][-1]), np.float32(stats["x"]["span"][-1])
    with h5py.File(paths.data(c["scaled_dataset"]), "r") as scaled:
        for split in args.splits:
            with h5py.File(out/files[split], "w") as dest:
                dest.attrs.update(target_names=np.asarray(names, dtype="S"), member_count=MEMBERS,
                                  ensemble_std_ddof=0, feedback=FEEDBACK, completed=False)
                for i, name in enumerate(profiles[split]):
                    source = profile_group(scaled, split, name)
                    x = np.asarray(source["X"][()], dtype=np.float32)
                    truth = np.asarray(source["Y"][()], dtype=np.float32)
                    if x.shape != (501, WINDOW, len(names)+1) or truth.shape != (501, len(names)):
                        raise ValueError(f"Unexpected profile dimensions: {split}/{name}")
                    members = np.stack([corrected_rollout(m, x, stats) for m in models])
                    write_profile(dest, name, members, truth, x[:, -1, -1]*x_span+x_min, stats)
                    if (i+1) % 100 == 0 or i+1 == len(profiles[split]):
                        print(f"Stochastic {split}: {i+1}/{len(profiles[split])}", flush=True)
                dest.attrs["completed"] = True
    metadata["completed"] = True
    write_json(out/"forecast_metadata.json", metadata)
    print(f"Stochastic forecasts saved: {out}", flush=True)


if __name__ == "__main__":
    main()
