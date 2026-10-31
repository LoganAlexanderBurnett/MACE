"""Generate the stochastic control trajectories of one batch.

Settings come from a batch config (configs/controls_batch_000N.json). The velocity
sill is solved from the target angle standard deviation at 200 s, and the trajectories
are drawn with the batch seed and numbered from first_profile_index. Each is written as
drum_profile_NNNNN.csv and .mat to variography_profiles/batch_000N/ in the data archive,
or under --out with the same relative layout. With --limit, only the first N are written,
which reproduces the first N archived files.
Run: python scripts/pipeline/01_controls.py --config configs/controls_batch_0003.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import time

import numpy as np

from mace_uq import paths
from mace_uq.controls.stochastic import DrumProfileGenerator


def load_config(path: Path) -> dict:
    path = path if path.exists() or path.is_absolute() else paths.REPO / path
    config = json.loads(path.read_text(encoding="utf-8"))
    positive = ("ell", "sigma_theta_target", "t_grid_duration", "t_grid_intervals", "num_profiles",
                "first_profile_index", "dymola_output_interval", "dymola_tolerance")
    for key in positive:
        if not isinstance(config.get(key), (int, float)) or config[key] <= 0:
            raise SystemExit(f"{key} must be a positive number in {path.name}.")
    for key in ("batch_number", "num_profiles", "first_profile_index", "seed", "t_grid_intervals"):
        if not isinstance(config.get(key), int):
            raise SystemExit(f"{key} must be an integer in {path.name}.")
    if config.get("kernel") != "matern52":
        raise SystemExit(f"kernel must be 'matern52' in {path.name}.")
    if config.get("nugget_v_deg2_s2", -1) < 0:
        raise SystemExit(f"nugget_v_deg2_s2 must be non-negative in {path.name}.")
    if not 0.0 < float(config.get("baseline_angle_deg", 0.0)) < 180.0:
        raise SystemExit(f"baseline_angle_deg must be in (0, 180) in {path.name}.")
    return config


def batch_name(config: dict) -> str:
    return f"batch_{config['batch_number']:04d}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="Batch config (configs/controls_batch_000N.json).")
    parser.add_argument("--data-root", type=Path, default=None,
                        help=f"Data archive root (default: ${paths.DATA_ROOT_ENV_VAR}).")
    parser.add_argument("--out", type=Path, default=None,
                        help="Write under this folder instead of the data archive.")
    parser.add_argument("--limit", type=int, default=None, help="Write only the first N trajectories.")
    args = parser.parse_args()

    config = load_config(args.config)
    base = args.out if args.out is not None else paths.data_root(args.data_root)
    out_dir = base / paths.CONTROLS / batch_name(config)
    if out_dir.exists() and any(out_dir.glob("drum_profile_*")):
        raise SystemExit(f"{out_dir} already holds control trajectories. Use a new folder.")
    out_dir.mkdir(parents=True, exist_ok=True)

    t_grid = np.linspace(0.0, config["t_grid_duration"], config["t_grid_intervals"] + 1)
    generator = DrumProfileGenerator(
        kernel=config["kernel"],
        ell=config["ell"],
        sill_v_deg2_s2=1.0,
        nugget_v_deg2_s2=config["nugget_v_deg2_s2"],
        jitter_frac=config["jitter_frac"],
        cond_jitter=config["cond_jitter"],
    )
    _, sill, _ = generator.solve_params_for_sigma_theta(
        t_grid=t_grid,
        sigma_theta_target=config["sigma_theta_target"],
        ell=config["ell"],
        nugget=config["nugget_v_deg2_s2"],
        update_instance=True,
    )
    print(f"Velocity sill {sill:.6g} (deg/s)^2 for a terminal angle SD of {config['sigma_theta_target']} deg")

    count = config["num_profiles"] if args.limit is None else min(args.limit, config["num_profiles"])
    print(f"Generating {count} profiles...")
    t0 = time()
    profiles = generator.generate(
        t_grid,
        n_realizations=count,
        baseline_angle_deg=config["baseline_angle_deg"],
        seed=config["seed"],
    )
    elapsed = time() - t0
    print(f"Generated {count} in {elapsed:.3f} seconds (average {elapsed / count:.3f} sec/profile)")

    for idx, profile in enumerate(profiles, start=config["first_profile_index"]):
        profile.save_csv(out_dir / f"drum_profile_{idx:05d}.csv")
        profile.save_mat(out_dir / f"drum_profile_{idx:05d}.mat")
    print(f"Saved generated profiles in {out_dir}")


if __name__ == "__main__":
    main()
