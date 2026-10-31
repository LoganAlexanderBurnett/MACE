"""Read the saved ensemble forecasts, the scaler, and the split manifests.

The four forecast sets (stochastic and operation-informed, calibration and test) are
read into one cache file on first use. Each set holds, per trajectory, the simulator
response (truth), ensemble mean and ensemble spread in scaled space, shape (N, 501, 15),
the drum angle, the trajectory name, and the maneuver family ('S' for stochastic).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from mace_uq import paths

SOURCES = {
    "stoch_cal": (paths.STOCHASTIC_CAL, "stochastic"),
    "stoch_test": (paths.STOCHASTIC_TEST, "stochastic"),
    "op_cal": (paths.OPERATIONAL_CAL, "operational"),
    "op_test": (paths.OPERATIONAL_TEST, "operational"),
}
FIELDS = ("truth", "mean", "spread", "control", "names", "family")


def decode_names(value: Any) -> list[str]:
    return [v.decode() if isinstance(v, bytes) else str(v) for v in np.atleast_1d(value).tolist()]


def read_set(path: Path, kind: str) -> tuple[dict[str, np.ndarray], list[str]]:
    truth, mean, spread, control, names, family = [], [], [], [], [], []
    with h5py.File(path, "r") as f:
        targets = decode_names(f.attrs["target_names"])
        for name in f.keys():
            g = f[name]
            if kind == "stochastic":
                truth.append(g["y_true_scaled"][()]); mean.append(g["ensemble_mean_scaled"][()])
                spread.append(g["ensemble_std_scaled"][()]); control.append(g["control"][()])
                family.append("S")
            else:
                truth.append(g["truth"][()]); mean.append(g["mean"][()])
                spread.append(g["spread"][()]); control.append(g["control_physical"][()])
                family.append(g.attrs["family"])
            names.append(name)
    return dict(truth=np.stack(truth).astype(np.float32), mean=np.stack(mean).astype(np.float32),
                spread=np.stack(spread).astype(np.float32), control=np.stack(control).astype(np.float64),
                names=np.array(names), family=np.array(family)), targets


def load_forecasts(root: Path | str | None = None) -> tuple[dict[str, dict[str, np.ndarray]], list[str]]:
    """All four forecast sets and the output names, from the cache if it exists."""
    cache = paths.output_dir("cache") / "forecasts.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        sets = {k: {f: z[f"{k}__{f}"] for f in FIELDS} for k in SOURCES}
        return sets, list(z["targets"])
    sets, targets = {}, None
    for key, (relative, kind) in SOURCES.items():
        path = paths.data(relative, root)
        print("reading", path.name, flush=True)
        sets[key], names = read_set(path, kind)
        if targets is not None and names != targets:
            raise ValueError(f"Output order differs in {path.name}")
        targets = names
    np.savez(cache, targets=np.array(targets),
             **{f"{k}__{f}": v for k, d in sets.items() for f, v in d.items()})
    return sets, targets


def read_scaler(path: Path | None = None) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Min-max scaler of the inputs (x) and outputs (y), fitted on the training split.

    Reads configs/scaler.json by default, which holds the `scaling` group of the
    scaled data set. An HDF5 data set with that group can be given instead.
    """
    path = Path(path) if path is not None else paths.CONFIGS / "scaler.json"
    if path.suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        stats = {axis: {key: np.asarray(raw[axis][key], dtype=np.float64) for key in ("min", "max", "span")}
                 for axis in ("x", "y")}
        return stats, {"target_names": raw["target_names"],
                       "input_feature_names": raw["target_names"] + raw["control_feature_names"]}
    with h5py.File(path, "r") as f:
        if "scaling" not in f or "y_span" not in f["scaling"]:
            raise ValueError(f"A min-max scaling group is required: {path}")
        stats = {axis: {key: f[f"scaling/{axis}_{key}"][()] for key in ("min", "max", "span")
                        if f"{axis}_{key}" in f["scaling"]} for axis in ("x", "y")}
        states = decode_names(f.attrs.get("state_feature_names", []))
        control = decode_names(f.attrs.get("control_feature_name", []))
    for axis in stats:
        for key in ("min", "span"):
            if key not in stats[axis] or stats[axis][key].ndim != 1:
                raise ValueError(f"Missing or invalid {axis}_{key} in {path}")
        if np.any(stats[axis]["span"] <= 0):
            raise ValueError(f"Nonpositive spans in {path}")
    return stats, {"target_names": states, "input_feature_names": states + control}


def profile_group(f: h5py.File, split: str, name: str) -> h5py.Group:
    """One trajectory's group in a split or unsplit data set."""
    for path in (f"{split}/files/{name}", f"files/{name}"):
        if path in f:
            return f[path]
    raise ValueError(f"Missing profile {split}/{name} in {f.filename}")


def manifest(split: str) -> list[str]:
    """Trajectory names of a split (train, val, cal, test) of the 9,000 stochastic runs."""
    data = json.loads((paths.CONFIGS / "splits" / f"{split}_manifest.json").read_text(encoding="utf-8"))
    return [str(n) for n in data[f"{split}_profiles"]]


def operational_manifest() -> dict[str, Any]:
    """The 3,000 operation-informed control trajectories and their prescribed moves."""
    return json.loads((paths.CONFIGS / "operational_manifest.json").read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    def convert(v: Any) -> Any:
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, Path):
            return str(v)
        raise TypeError(type(v).__name__)
    Path(path).write_text(json.dumps(value, indent=1, default=convert) + "\n", encoding="utf-8")
