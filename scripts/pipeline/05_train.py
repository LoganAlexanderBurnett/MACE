"""Train the ten-member profile-bagged LSTM ensemble.

Reads the scaled, split data set built by 04_dataset.py and the split manifests,
derives the bag and member seeds from master_seed, samples the bags (70% of the
training trajectories each, without replacement) and trains one member per bag.
Config: configs/training.json (data set path relative to MACE_DATA_ROOT, manifests relative to the repository).
Writes: outputs/training/<experiment_id>/ (resolved_config.json, seed_manifest.json,
ensemble/bagged_dataset.h5, ensemble/bag_diagnostics/, ensemble/model_<i>/).
The trained checkpoints used in the paper are in checkpoints/ and are never overwritten.
Run: python scripts/pipeline/05_train.py [--config configs/training.json] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

from mace_uq import paths
from mace_uq.io import write_json
from mace_uq.training import run_bagging_ensemble

SPLITS = ("train", "val", "cal", "test")


@dataclass(frozen=True)
class LSTMEnsembleTrainingConfig:
    experiment_id: str
    master_seed: int
    scaled_dataset: str
    lookback: int
    scaling_type: str
    train_manifest_path: str
    val_manifest_path: str
    cal_manifest_path: str
    test_manifest_path: str
    expected_train_profiles: int
    expected_val_profiles: int
    expected_cal_profiles: int
    expected_test_profiles: int
    n_models: int = 10
    bag_fraction: float = 0.7
    split_mode: str = "profile"
    bag_split_mode: str = "profile"
    epochs: int = 100
    learning_rate: float = 3e-4
    batch_size: int = 64
    n_lstm: int = 1
    hidden_lstm: int = 64
    lstm_dropout: float = 0.0
    n_fc: int = 1
    hidden_fc: list[int] | tuple[int, ...] = (64,)
    step_lr_step_size: int = 30
    step_lr_gamma: float = 0.5
    early_stopping_patience: int | None = 1000
    early_stopping_min_delta: float = 0.0
    restore_best_weights: bool = True
    preload_train_to_device: bool = True
    preload_val_to_device: bool = True
    require_gpu: bool = True
    ensemble_use_tqdm: bool = True
    resume: bool = False
    overwrite: bool = False

    def validate(self) -> None:
        if self.split_mode != "profile":
            raise ValueError("Training requires split_mode='profile'.")
        if self.bag_split_mode != "profile":
            raise ValueError("Training requires bag_split_mode='profile'.")
        if self.n_models < 1:
            raise ValueError("n_models must be >= 1.")
        if len(tuple(self.hidden_fc)) != self.n_fc:
            raise ValueError("hidden_fc must contain exactly n_fc values.")
        if self.resume and self.overwrite:
            raise ValueError("resume and overwrite are mutually exclusive.")


def load_config(path: Path) -> LSTMEnsembleTrainingConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a JSON object: {path}")
    cfg = LSTMEnsembleTrainingConfig(**data)
    cfg.validate()
    return cfg


def manifest_profiles(path: Path, key: str) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Required manifest not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    profiles = data.get(key) if isinstance(data, dict) else data
    if not isinstance(profiles, list):
        raise ValueError(f"Manifest {path} must be a list or contain list field {key!r}.")
    names = [str(name) for name in profiles]
    if not names:
        raise ValueError(f"Manifest {path} contains no profiles.")
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Manifest {path} contains duplicate profiles: {duplicates[:10]}")
    return names


def load_and_validate_manifests(cfg: LSTMEnsembleTrainingConfig) -> dict[str, list[str]]:
    manifests = {
        split: manifest_profiles(paths.REPO / getattr(cfg, f"{split}_manifest_path"), f"{split}_profiles")
        for split in SPLITS
    }
    for split, names in manifests.items():
        expected = int(getattr(cfg, f"expected_{split}_profiles"))
        if len(names) != expected:
            raise ValueError(f"{split} manifest count mismatch: expected {expected}, got {len(names)}.")
    for left, left_names in manifests.items():
        for right, right_names in manifests.items():
            if left < right:
                overlap = sorted(set(left_names).intersection(right_names))
                if overlap:
                    raise ValueError(f"Manifest profile leakage between {left} and {right}: {overlap[:10]}")
    return {split: sorted(names) for split, names in manifests.items()}


def check_scaled_dataset(path: Path, cfg: LSTMEnsembleTrainingConfig, manifests: dict[str, list[str]]) -> None:
    """The scaled data set must hold exactly the manifest trajectories in each split."""
    with h5py.File(path, "r") as f:
        if int(f.attrs["k_lookback"]) != cfg.lookback:
            raise ValueError(f"Data set lookback {f.attrs['k_lookback']} differs from config {cfg.lookback}.")
        if str(f.attrs["scaling_type"]) != cfg.scaling_type:
            raise ValueError(f"Data set scaling {f.attrs['scaling_type']} differs from config {cfg.scaling_type}.")
        for split in SPLITS:
            if sorted(f[f"{split}/files"].keys()) != manifests[split]:
                raise ValueError(f"The {split} split of {path.name} does not match its manifest.")


def seed_manifest(master_seed: int, n_models: int) -> dict[str, Any]:
    """Member and bag seeds spawned from one master seed."""
    children = np.random.SeedSequence(int(master_seed)).spawn(n_models + 1)
    member_seeds = [int(child.generate_state(1, dtype=np.uint32)[0]) for child in children[:n_models]]
    if len(set(member_seeds)) != len(member_seeds):
        raise ValueError("Derived duplicate member seeds; choose a different master_seed.")
    return {
        "master_seed": int(master_seed),
        "bag_generation_seed": int(children[n_models].generate_state(1, dtype=np.uint32)[0]),
        "member_training_seeds": member_seeds,
    }


def run(cfg: LSTMEnsembleTrainingConfig, data_root: Path | None, out: Path | None) -> Path:
    if cfg.require_gpu and not torch.cuda.is_available():
        raise RuntimeError("require_gpu=true but CUDA is unavailable.")
    manifests = load_and_validate_manifests(cfg)
    scaled_h5 = paths.data(cfg.scaled_dataset, data_root)
    check_scaled_dataset(scaled_h5, cfg, manifests)

    experiment_dir = Path(out) if out is not None else paths.output_dir("training") / cfg.experiment_id
    if experiment_dir.resolve() == paths.CHECKPOINTS.resolve():
        raise ValueError("Write training outputs to a new folder, not to checkpoints/.")
    if experiment_dir.exists() and cfg.overwrite:
        shutil.rmtree(experiment_dir)
    if experiment_dir.exists() and not cfg.resume and any(experiment_dir.iterdir()):
        raise FileExistsError(f"Experiment directory exists; set resume=true or overwrite=true: {experiment_dir}")
    experiment_dir.mkdir(parents=True, exist_ok=True)
    write_json(experiment_dir / "resolved_config.json", asdict(cfg))

    seeds = seed_manifest(cfg.master_seed, cfg.n_models)
    write_json(experiment_dir / "seed_manifest.json", seeds)
    shipped = paths.CHECKPOINTS / "seed_manifest.json"
    if shipped.exists():
        recorded = json.loads(shipped.read_text(encoding="utf-8"))
        same = all(recorded.get(key) == value for key, value in seeds.items())
        print(f"Seeds {'match' if same else 'differ from'} checkpoints/seed_manifest.json.")

    run_bagging_ensemble(
        scaled_h5,
        out_dir=experiment_dir / "ensemble",
        n_models=cfg.n_models,
        bag_fraction=cfg.bag_fraction,
        bag_split_mode="profile",
        seed=int(seeds["bag_generation_seed"]),
        member_seeds=seeds["member_training_seeds"],
        batch_size=cfg.batch_size,
        epochs=cfg.epochs,
        early_stopping_patience=cfg.early_stopping_patience,
        early_stopping_min_delta=cfg.early_stopping_min_delta,
        learning_rate=cfg.learning_rate,
        step_lr_step_size=cfg.step_lr_step_size,
        step_lr_gamma=cfg.step_lr_gamma,
        n_lstm=cfg.n_lstm,
        lstm_hidden=cfg.hidden_lstm,
        lstm_dropout=cfg.lstm_dropout,
        n_fc=cfg.n_fc,
        fc_hidden=tuple(cfg.hidden_fc),
        prefer_gpu=True,
        preload_train_to_device=cfg.preload_train_to_device,
        preload_val_to_device=cfg.preload_val_to_device,
        restore_best_weights=cfg.restore_best_weights,
        resume=cfg.resume,
        use_tqdm=cfg.ensemble_use_tqdm,
    )
    print(f"Saved trained LSTM ensemble to: {experiment_dir}")
    return experiment_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=paths.CONFIGS / "training.json",
                        help="Training config (default: configs/training.json).")
    parser.add_argument("--data-root", type=Path, default=None,
                        help=f"Data archive root (default: ${paths.DATA_ROOT_ENV_VAR}).")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output folder (default: outputs/training/<experiment_id>).")
    args = parser.parse_args()
    run(load_config(args.config), args.data_root, args.out)


if __name__ == "__main__":
    main()
