"""Locations of the data archive, the repository's own files, and generated outputs.

The data archive is not part of the repository. Its root is given by the
MACE_DATA_ROOT environment variable (or the --data-root option of the scripts),
and every data file is addressed relative to that root with the names below.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs"
CHECKPOINTS = REPO / "checkpoints"
MODELICA_PACKAGE = REPO / "modelica" / "MicroreactorPK" / "package.mo"
RESULTS = REPO / "results"
DATA_ROOT_ENV_VAR = "MACE_DATA_ROOT"
OUTPUT_DIR_ENV_VAR = "MACE_OUTPUT_DIR"

# Relative locations inside the data root.
STOCHASTIC_FORECASTS = Path("ml_results/mace_stochastic_corrected_forecasts_v1")
STOCHASTIC_CAL = STOCHASTIC_FORECASTS / "calibration_ensemble_forecasts_audit.h5"
STOCHASTIC_TEST = STOCHASTIC_FORECASTS / "test_ensemble_forecasts_audit.h5"
OPERATIONAL = Path("ml_results/mace_operational_validation_v1")
OPERATIONAL_CAL = OPERATIONAL / "forecasts" / "operational_cal.h5"
OPERATIONAL_TEST = OPERATIONAL / "forecasts" / "operational_test.h5"
SCALED_DATASET = Path("datasets/scaled_split/lstm_merged_batches_0001-0002-0003_k12_minmax_"
                      "train5000profiles_val1000profiles_cal1000profiles_test2000profiles.h5")
UNSCALED_DATASET = Path("datasets/unscaled_unsplit/lstm_merged_batches_0001-0002-0003_k12.h5")
SIMULATIONS = Path("sim_profiles")
CONTROLS = Path("variography_profiles")


def data_root(explicit: Path | str | None = None) -> Path:
    """Root of the data archive: an explicit value, else MACE_DATA_ROOT."""
    raw = explicit if explicit is not None else os.environ.get(DATA_ROOT_ENV_VAR)
    if raw is None or str(raw).strip() == "":
        raise RuntimeError(f"Set {DATA_ROOT_ENV_VAR} to the folder that holds the data archive "
                           "(see README.md, section Data).")
    root = Path(raw).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"{DATA_ROOT_ENV_VAR} is not a folder: {root}")
    return root


def data(relative: Path | str, root: Path | str | None = None) -> Path:
    """Absolute path of a file in the data archive."""
    return data_root(root) / relative


def output_dir(*parts: str) -> Path:
    """Folder for generated figures, tables and numbers (created on use)."""
    base = Path(os.environ.get(OUTPUT_DIR_ENV_VAR) or REPO / "outputs")
    path = base.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def simulation_dir(name: str, root: Path | str | None = None) -> Path:
    """Simulation batch folder of a stochastic trajectory (results_drum_profile_NNNNN).

    Trajectories 1-3,000 are in batch 1, 3,001-4,000 in batch 2 and 4,001-9,000 in batch 3.
    """
    number = int(name[-5:])
    batch = 1 if number <= 3000 else 2 if number <= 4000 else 3
    return data(SIMULATIONS / f"batch_{batch:04d}", root)
