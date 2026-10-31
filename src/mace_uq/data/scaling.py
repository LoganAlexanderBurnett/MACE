"""Split the unscaled data set by the fixed trajectory manifests and min-max scale it.

The scaler is fitted on the training split (every window of every training trajectory)
and applied to all four splits.
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from mace_uq import paths

SPLITS = ("train", "val", "cal", "test")
SCALING_TYPE = "minmax"


class LSTMDatasetScalerSplitter:
    """Train = every trajectory not listed in the validation, calibration or test manifest."""

    def __init__(
        self,
        input_path: Path,
        test_manifest_path: Path,
        val_manifest_path: Path,
        cal_manifest_path: Path,
        output_dir: Path | None = None,
        output_name: str | None = None,
    ) -> None:
        self.input_path = Path(input_path)
        self.test_manifest_path = Path(test_manifest_path)
        self.val_manifest_path = Path(val_manifest_path)
        self.cal_manifest_path = Path(cal_manifest_path)
        self.output_dir = output_dir
        self.output_name = output_name

    def run(self) -> Path:
        if not self.input_path.exists():
            raise FileNotFoundError(f"Input dataset not found: {self.input_path}")

        with h5py.File(self.input_path, "r") as h5f:
            files_group = h5f.get("files")
            if files_group is None:
                raise ValueError("Input dataset is missing the 'files' group.")
            file_keys = sorted(files_group.keys())
            if not file_keys:
                raise ValueError("No per-file datasets found in the input HDF5.")

            split_payload = self._build_split_payload_from_manifests(file_keys)
            output_path = self._resolve_output_path(split_payload)
            print("[scale] Computing scaler statistics from the training split.")
            train_stats = self._compute_stats(files_group, split_payload["train"])

            output_path.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(output_path, "w") as out_h5f:
                self._write_metadata(h5f, out_h5f, train_stats, split_payload)
                for split in SPLITS:
                    self._write_split(out_h5f, split, files_group, split_payload[split], train_stats)

        return output_path

    def _resolve_output_path(self, split_payload: dict[str, list[str]]) -> Path:
        base_dir = Path(self.output_dir or self.input_path.parent.parent / "scaled_split")
        base_dir.mkdir(parents=True, exist_ok=True)
        if self.output_name:
            return base_dir / self.output_name
        return base_dir / output_name(self.input_path, {split: len(split_payload[split]) for split in SPLITS})

    @staticmethod
    def _read_manifest(path: Path, split: str, file_keys: list[str]) -> list[str]:
        if not path.exists():
            raise FileNotFoundError(f"{split} manifest not found: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get(f"{split}_profiles"), list):
            raise ValueError(f"{split} manifest must be a JSON object with list field {split}_profiles.")
        keys = [str(key) for key in data[f"{split}_profiles"]]
        unknown = sorted(set(keys) - set(file_keys))
        if unknown:
            raise ValueError(f"{split} manifest contains unknown profile keys: {unknown[:10]}")
        if not keys:
            raise ValueError(f"{split} manifest is empty.")
        return keys

    def _build_split_payload_from_manifests(self, file_keys: list[str]) -> dict[str, list[str]]:
        test_keys = self._read_manifest(self.test_manifest_path, "test", file_keys)
        val_keys = self._read_manifest(self.val_manifest_path, "val", file_keys)
        cal_keys = self._read_manifest(self.cal_manifest_path, "cal", file_keys)

        overlap = sorted(
            set(test_keys).intersection(val_keys)
            | set(test_keys).intersection(cal_keys)
            | set(val_keys).intersection(cal_keys)
        )
        if overlap:
            raise ValueError(f"Fixed split manifests overlap: {overlap[:10]}")

        held_out = set(test_keys) | set(val_keys) | set(cal_keys)
        train_keys = sorted(key for key in file_keys if key not in held_out)
        if not train_keys:
            raise ValueError("Fixed split manifests leave no profiles for training.")
        return {"train": train_keys, "val": val_keys, "cal": cal_keys, "test": test_keys}

    @staticmethod
    def _compute_stats(files_group: h5py.Group, keys: list[str]) -> dict:
        x_stats: dict | None = None
        y_stats: dict | None = None

        for key in keys:
            file_group = files_group[key]
            x_flat = file_group["X"][()].reshape(-1, file_group["X"].shape[-1])
            y_flat = file_group["Y"][()].reshape(-1, file_group["Y"].shape[-1])
            if x_stats is None:
                x_stats = _init_stats(features=x_flat.shape[-1])
            if y_stats is None:
                y_stats = _init_stats(features=y_flat.shape[-1])
            x_stats = _update_stats(x_stats, x_flat)
            y_stats = _update_stats(y_stats, y_flat)

        if x_stats is None or y_stats is None:
            raise ValueError("No samples available to compute scaling statistics.")
        return {"x": _finalize_stats(x_stats), "y": _finalize_stats(y_stats)}

    def _write_metadata(
        self,
        src_h5f: h5py.File,
        dst_h5f: h5py.File,
        stats: dict,
        split_payload: dict[str, list[str]],
    ) -> None:
        for key, value in src_h5f.attrs.items():
            dst_h5f.attrs[key] = value
        dst_h5f.attrs["scaling_type"] = SCALING_TYPE
        dst_h5f.attrs["scaling_stats_source"] = "computed_train_split"
        dst_h5f.attrs["split_mode"] = "profile"
        dst_h5f.attrs["split_strategy"] = "fixed_manifest"
        dst_h5f.attrs["test_manifest_path"] = _display_path(self.test_manifest_path)
        dst_h5f.attrs["val_manifest_path"] = _display_path(self.val_manifest_path)
        dst_h5f.attrs["cal_manifest_path"] = _display_path(self.cal_manifest_path)

        split_group = dst_h5f.create_group("split_definition")
        for split in SPLITS:
            split_group.create_dataset(f"{split}_profiles", data=np.asarray(sorted(split_payload[split]), dtype="S"))

        scaling_group = dst_h5f.create_group("scaling")
        for axis in ("x", "y"):
            for key in ("min", "max", "span"):
                scaling_group.create_dataset(f"{axis}_{key}", data=stats[axis][key])

    @staticmethod
    def _write_split(
        dst_h5f: h5py.File,
        split_name: str,
        files_group: h5py.Group,
        keys: list[str],
        stats: dict,
    ) -> None:
        files_out = dst_h5f.create_group(split_name).create_group("files")
        for key in keys:
            file_group = files_group[key]
            out_group = files_out.create_group(key)
            out_group.create_dataset("X", data=apply_minmax(file_group["X"][()], stats["x"]), compression="gzip")
            out_group.create_dataset("Y", data=apply_minmax(file_group["Y"][()], stats["y"]), compression="gzip")
            for attr_key, attr_value in file_group.attrs.items():
                out_group.attrs[attr_key] = attr_value


def output_name(input_path: Path, split_counts: dict[str, int]) -> str:
    """Name of the scaled data set: input stem, scaling type and the trajectory count of each split."""
    split_suffix = "_".join(f"{split}{split_counts[split]}profiles" for split in SPLITS)
    return f"{Path(input_path).stem}_{SCALING_TYPE}_{split_suffix}.h5"


def _display_path(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(paths.REPO).as_posix()
    except ValueError:
        return Path(path).name


def _init_stats(features: int) -> dict:
    return {"min": np.full(features, np.inf), "max": np.full(features, -np.inf)}


def _update_stats(stats: dict, batch: np.ndarray) -> dict:
    stats["min"] = np.minimum(stats["min"], batch.min(axis=0))
    stats["max"] = np.maximum(stats["max"], batch.max(axis=0))
    return stats


def _finalize_stats(stats: dict) -> dict:
    min_vals = stats["min"]
    max_vals = stats["max"]
    span = max_vals - min_vals
    span[span == 0] = 1.0
    return {"min": min_vals, "max": max_vals, "span": span}


def apply_minmax(data: np.ndarray, stats: dict) -> np.ndarray:
    """(data - min) / span, with a zero span replaced by 1."""
    return (data - stats["min"]) / stats["span"]
