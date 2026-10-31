"""Fixed train/val/cal/test split of the 9,000 stochastic trajectories.

Exact split counts, stratified by simulation batch so each split keeps the batch proportions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SPLIT_SEED = 12345
SPLIT_COUNTS = {"train": 5000, "val": 1000, "cal": 1000, "test": 2000}
BATCHES = {
    "batch_0001": {"expected_count": 3000, "control_sampling_seed": 456},
    "batch_0002": {"expected_count": 1000, "control_sampling_seed": 789},
    "batch_0003": {"expected_count": 5000, "control_sampling_seed": 123},
}
CSV_PATTERN = "results_drum_profile*.csv"


def list_profiles(sim_root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Trajectory names and their batch labels, checked against the expected batch sizes."""
    profile_names = []
    batch_labels = []
    for batch_name, metadata in BATCHES.items():
        csv_paths = sorted((Path(sim_root) / batch_name).glob(CSV_PATTERN))
        if len(csv_paths) != metadata["expected_count"]:
            raise ValueError(
                f"{batch_name}: expected {metadata['expected_count']} CSVs, found {len(csv_paths)}."
            )
        profile_names.extend(path.stem for path in csv_paths)
        batch_labels.extend([batch_name] * len(csv_paths))

    if len(profile_names) != len(set(profile_names)):
        raise ValueError("Duplicate profile names were found across batches.")
    return np.asarray(profile_names), np.asarray(batch_labels)


def split_profiles(profiles: np.ndarray, batches: np.ndarray, seed: int = SPLIT_SEED) -> dict[str, list[str]]:
    """Train, then val from the rest, then cal and test, each a stratified draw with its own seed."""
    from sklearn.model_selection import train_test_split

    n_train, n_val, n_cal, n_test = (SPLIT_COUNTS[s] for s in ("train", "val", "cal", "test"))
    train, remaining, _, remaining_batches = train_test_split(
        profiles, batches, train_size=n_train, test_size=n_val + n_cal + n_test,
        random_state=seed, shuffle=True, stratify=batches,
    )
    val, remaining, _, remaining_batches = train_test_split(
        remaining, remaining_batches, train_size=n_val, test_size=n_cal + n_test,
        random_state=seed + 1, shuffle=True, stratify=remaining_batches,
    )
    cal, test, _, _ = train_test_split(
        remaining, remaining_batches, train_size=n_cal, test_size=n_test,
        random_state=seed + 2, shuffle=True, stratify=remaining_batches,
    )
    splits = {
        "train": sorted(train.tolist()),
        "val": sorted(val.tolist()),
        "cal": sorted(cal.tolist()),
        "test": sorted(test.tolist()),
    }
    check_splits(splits)
    return splits


def check_splits(splits: dict[str, list[str]]) -> None:
    """Exact counts and no trajectory in two splits."""
    for split, expected in SPLIT_COUNTS.items():
        if len(splits[split]) != expected:
            raise AssertionError(f"{split}: expected {expected}, got {len(splits[split])}.")
    for left, left_names in splits.items():
        for right, right_names in splits.items():
            if left < right and set(left_names) & set(right_names):
                raise AssertionError(f"Profile leakage between {left} and {right}.")


def write_manifests(splits: dict[str, list[str]], output_dir: Path, seed: int = SPLIT_SEED) -> list[Path]:
    """One {split}_manifest.json per split plus a summary of the seeds and counts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for split, names in splits.items():
        output_path = output_dir / f"{split}_manifest.json"
        output_path.write_text(json.dumps({f"{split}_profiles": names}, indent=2) + "\n", encoding="utf-8")
        written.append(output_path)
    summary = {
        "manifest_generation_seed": seed,
        "total_profiles": sum(len(names) for names in splits.values()),
        "source_batches": BATCHES,
        "split_counts": {name: len(values) for name, values in splits.items()},
    }
    (output_dir / "manifest_generation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return written
