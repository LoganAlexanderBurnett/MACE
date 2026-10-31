"""Build the unscaled LSTM data set (lookback windows and next-step targets) from the simulation CSVs."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from mace_uq import paths

STATE_COLUMNS = (
    "TN2",
    "Tm",
    "Thp",
    "Tf",
    "Tsg",
    "c[1]",
    "c[2]",
    "c[3]",
    "c[4]",
    "c[5]",
    "c[6]",
    "n",
    "rho_dollars",
    "T_steam_out",
    "x_steam_out",
)
CONTROL_COLUMN = "drumAngleDeg"
TIME_COLUMN = "t"
CSV_PATTERN = "results_drum_profile_*.csv"
_TIME_ATOL = 1e-5


@dataclass(frozen=True)
class ProfileData:
    csv_path: Path
    stem: str
    t: np.ndarray
    states: np.ndarray
    control: np.ndarray


def load_steady_state(path: Path | None = None) -> dict:
    """Plant steady state (states and drum angle) used to pad the start of each trajectory."""
    path = Path(path) if path is not None else paths.CONFIGS / "steady_state.json"
    steady_state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(steady_state, dict):
        raise SystemExit(f"Steady state must be a JSON object: {path}")
    return steady_state


def _collect_csv_files(batch_dirs: list[Path]) -> list[Path]:
    csv_files: list[Path] = []
    seen_paths: set[Path] = set()
    stems_seen: dict[str, Path] = {}
    duplicate_stems: set[str] = set()
    for batch_dir in batch_dirs:
        for csv_path in sorted(batch_dir.glob(CSV_PATTERN)):
            resolved = csv_path.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            stem = csv_path.stem
            if stem in stems_seen and stems_seen[stem] != resolved:
                duplicate_stems.add(stem)
            else:
                stems_seen[stem] = resolved
            csv_files.append(csv_path)
    if duplicate_stems:
        duplicates = ", ".join(sorted(duplicate_stems))
        print(f"Warning: duplicate result stems detected across batches: {duplicates}")
    return sorted(csv_files)


def _resolve_batch_dirs(sim_root: Path, batch_ids: list[str]) -> list[Path]:
    if not sim_root.exists():
        raise SystemExit(f"Simulation directory not found: {sim_root}")
    if not batch_ids:
        raise SystemExit("At least one batch id must be provided.")

    batch_dirs = []
    for batch_id in batch_ids:
        if not isinstance(batch_id, str):
            raise SystemExit(f"Invalid batch id: {batch_id}")
        batch_id = batch_id.strip()
        if not (batch_id.isdigit() and len(batch_id) == 4):
            raise SystemExit(f"Invalid batch id: {batch_id}")
        batch_dir = sim_root / f"batch_{batch_id}"
        if not batch_dir.is_dir():
            raise SystemExit(f"Batch directory not found: {batch_dir}")
        batch_dirs.append(batch_dir)
    return batch_dirs


def _read_csv_columns(csv_path: Path, columns: tuple[str, ...]) -> np.ndarray:
    with csv_path.open(newline="") as fp:
        reader = csv.DictReader(fp)
        missing = [col for col in columns if col not in reader.fieldnames]
        if missing:
            raise SystemExit(f"Missing columns in {csv_path.name}: {missing}")

        rows = []
        for row in reader:
            rows.append([float(row[col]) for col in columns])

    if not rows:
        raise SystemExit(f"No data rows found in {csv_path}")

    return np.asarray(rows, dtype=float)


def _read_profile_data(csv_path: Path) -> ProfileData:
    data = _read_csv_columns(csv_path, (TIME_COLUMN,) + STATE_COLUMNS + (CONTROL_COLUMN,))
    t = data[:, 0]
    if np.any(np.diff(t) < -_TIME_ATOL):
        raise SystemExit(f"Time column is not non-decreasing in {csv_path}")
    return ProfileData(
        csv_path=csv_path,
        stem=csv_path.stem,
        t=t,
        states=data[:, 1 : 1 + len(STATE_COLUMNS)],
        control=data[:, 1 + len(STATE_COLUMNS) : 1 + len(STATE_COLUMNS) + 1],
    )


def _build_sequences(states: np.ndarray, control: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Windows of k+1 states with the control shifted one step ahead, and the next state as target."""
    num_steps = states.shape[0]
    if control.shape[0] != num_steps:
        raise ValueError("State/control arrays must have the same length.")
    if num_steps < k + 2:
        return np.empty((0, k + 1, states.shape[1] + 1)), np.empty((0, states.shape[1]))

    x_list = []
    y_list = []
    for t in range(k, num_steps - 1):
        state_window = states[t - k : t + 1]
        control_window = control[t - k + 1 : t + 2]
        merged = np.concatenate([state_window, control_window], axis=1)
        x_list.append(merged)
        y_list.append(states[t + 1])

    return np.asarray(x_list, dtype=float), np.asarray(y_list, dtype=float)


def _steady_state_rows(steady_state: dict, k: int) -> tuple[np.ndarray, np.ndarray]:
    missing = [key for key in STATE_COLUMNS + (CONTROL_COLUMN,) if key not in steady_state]
    if missing:
        raise SystemExit(f"Steady state is missing keys: {missing}")

    state_row = np.asarray([steady_state[key] for key in STATE_COLUMNS], dtype=float)
    control_row = np.asarray([steady_state[CONTROL_COLUMN]], dtype=float)
    state_pad = np.repeat(state_row[None, :], k + 1, axis=0)
    control_pad = np.repeat(control_row[None, :], k + 1, axis=0)
    return state_pad, control_pad


def _validate_lookback(k: int) -> int:
    if not isinstance(k, int) or k < 1:
        raise SystemExit("Lookback must be a positive integer.")
    return k


def build_dataset(
    sim_root: Path,
    output_dir: Path,
    steady_state: dict,
    k: int,
    batch_ids: list[str],
    *,
    output_name: str | None = None,
    names: list[str] | None = None,
    verbose: bool = False,
) -> Path:
    """Write one group per trajectory (files/<name>/X, Y) and return the output path.

    Each trajectory is preceded by k+1 steady-state rows, so the first window starts at rest.
    `names` restricts the build to the given trajectories.
    """
    k = _validate_lookback(k)

    batch_dirs = _resolve_batch_dirs(sim_root, batch_ids)
    csv_files = _collect_csv_files(batch_dirs)
    if names is not None:
        wanted = set(names)
        csv_files = [path for path in csv_files if path.stem in wanted]
        missing = sorted(wanted - {path.stem for path in csv_files})
        if missing:
            raise SystemExit(f"Trajectories not found in batches {batch_ids}: {missing}")
    if not csv_files:
        raise SystemExit(
            f"No CSV files found in requested batches under {sim_root} matching {CSV_PATTERN}."
        )
    formatted_batches = "-".join(batch_ids)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / (output_name or f"lstm_merged_batches_{formatted_batches}_k{k}.h5")

    with h5py.File(output_path, "w") as h5f:
        h5f.attrs["k_lookback"] = k
        h5f.attrs["state_feature_names"] = np.asarray(STATE_COLUMNS, dtype="S")
        h5f.attrs["control_feature_name"] = CONTROL_COLUMN
        files_group = h5f.create_group("files")

        total_samples = 0
        state_pad, control_pad = _steady_state_rows(steady_state, k)
        for csv_path in csv_files:
            profile = _read_profile_data(csv_path)
            padded_states = np.vstack([state_pad, profile.states])
            padded_control = np.vstack([control_pad, profile.control])
            x_seq, y_seq = _build_sequences(padded_states, padded_control, k)
            if not x_seq.size:
                continue

            file_group = files_group.create_group(profile.stem)
            file_group.create_dataset("X", data=x_seq, compression="gzip")
            file_group.create_dataset("Y", data=y_seq, compression="gzip")
            file_group.attrs["source_file"] = profile.csv_path.relative_to(sim_root.parent).as_posix()
            file_group.attrs["num_samples"] = x_seq.shape[0]
            file_group.attrs["history_rows_prepended"] = int(state_pad.shape[0])
            total_samples += x_seq.shape[0]
            if verbose:
                print(f"{profile.csv_path.name}: {x_seq.shape[0]} samples")

    if total_samples == 0:
        raise SystemExit("No samples generated; check lookback size or input CSV lengths.")

    print(f"Found {len(csv_files)} CSV files in batches {formatted_batches}.")
    print(f"Generated {total_samples} samples across {len(csv_files)} files.")
    print(f"Saved dataset to {output_path}")
    return output_path
