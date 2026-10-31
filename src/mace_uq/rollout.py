"""Recursive ensemble forecasts in which each member feeds back its own prediction.

Inputs (x) and outputs (y) are min-max scaled with separate scalers. Each prediction
is mapped from y to x coordinates before it enters that member's history window.
Simulator states after the initial window are never used.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import h5py
import numpy as np

from mace_uq import paths
from mace_uq.controls.operational import TIME, control

FEEDBACK = "native-Y-to-X-affine-float32-v1"
WINDOW = 13
MEMBERS = 10


def raw_to_scaled(raw, stats, axis):
    return (np.asarray(raw)-stats[axis]["min"])/stats[axis]["span"]


def target_to_input(values, stats):
    """Map output Y coordinates to input X coordinates using the native scaler values.

    The affine form preserves the exact identity when the frames are identical.
    Cast only after the coordinate mapping, at the model input boundary.
    """
    n = len(stats["y"]["min"])
    factor = stats["y"]["span"]/stats["x"]["span"][:n]
    offset = (stats["y"]["min"]-stats["x"]["min"][:n])/stats["x"]["span"][:n]
    return (np.asarray(values, dtype=np.float64)*factor+offset).astype(np.float32)


def corrected_rollout(model, x, stats):
    """Own-member recurrence; future measured states are never consumed.

    Outputs remain Y-scaled; only recurrent input states are converted to X.
    """
    import torch
    x = np.asarray(x, dtype=np.float32)
    n = len(stats["y"]["min"])
    if x.ndim != 3 or x.shape[2] != n+1 or not np.all(np.isfinite(x)):
        raise ValueError("Expected finite (steps,window,states+one control) inputs")
    history = x[0, :, :n].copy()
    predictions = np.empty((len(x), n), dtype=np.float32)
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        for t in range(len(x)):
            frame = np.concatenate([history, x[t, :, n:]], axis=1)
            pred = model(torch.from_numpy(frame[None]).to(device)).detach().cpu().numpy()[0]
            if pred.shape != (n,) or not np.all(np.isfinite(pred)):
                raise ValueError("Invalid member prediction")
            predictions[t] = pred
            if t+1 < len(x):
                history = np.vstack([history[1:], target_to_input(pred, stats)])
    return predictions


def ensemble(models, x, stats):
    if len(models) != MEMBERS:
        raise ValueError(f"Requires exactly {MEMBERS} members")
    members = np.stack([corrected_rollout(model, x, stats) for model in models])
    return members, members.mean(axis=0), members.std(axis=0, ddof=0)


def steady_state_window(feature_names, window=WINDOW, path=None):
    """Physical input window at the 45-degree steady state (configs/steady_state.json)."""
    path = Path(path) if path is not None else paths.CONFIGS/"steady_state.json"
    values = json.loads(path.read_text(encoding="utf-8"))
    row = np.asarray([values[name] for name in feature_names], dtype=np.float64)
    return np.repeat(row[None], window, axis=0)


def operational_input(angle, seed_x, stats):
    """Steady-state history; shifted controls match the data set builder's timing."""
    n = len(stats["y"]["min"])
    window = seed_x.shape[0]
    angle = np.asarray(angle, dtype=np.float64)
    raw = np.zeros((len(angle), window, n+1), dtype=np.float64)
    raw[0, :, :n] = seed_x[:, :n]
    controls = np.concatenate([seed_x[:window-1, n], angle])
    for t in range(len(angle)):
        raw[t, :, n] = controls[t:t+window]
    return raw_to_scaled(raw, stats, "x").astype(np.float32)


def runtime_settings(device="auto", threads=1):
    import torch
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    resolved = torch.device(device)
    if resolved.type not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu, cuda, or auto")
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if isinstance(threads, bool) or int(threads) != threads or threads < 1:
        raise ValueError("torch_threads must be a positive integer")
    torch.set_num_threads(int(threads))
    result = {"numpy": np.__version__, "h5py": h5py.__version__, "torch": torch.__version__,
              "device": str(resolved), "torch_threads": torch.get_num_threads(),
              "cudnn_deterministic": torch.backends.cudnn.deterministic,
              "cudnn_benchmark": torch.backends.cudnn.benchmark,
              "float32_matmul_precision": torch.get_float32_matmul_precision()}
    if resolved.type == "cuda":
        result.update(cuda_version=torch.version.cuda,
                      cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                      cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)
    return resolved, result


def frozen_inputs(device="auto", threads=1):
    """The ten checkpoints, the scaler, the output names and the steady-state window."""
    from mace_uq.io import read_scaler
    from mace_uq.model import load_ensemble
    device, runtime = runtime_settings(device, threads)
    stats, meta = read_scaler()
    names = list(meta["target_names"])
    if len(stats["x"]["min"]) != len(names)+1 or len(stats["y"]["min"]) != len(names):
        raise ValueError("Scaler feature order mismatch")
    models = load_ensemble(device=device)
    if len(models) != MEMBERS:
        raise ValueError(f"Requires exactly {MEMBERS} members")
    seed_x = steady_state_window(meta["input_feature_names"])
    return models, stats, names, seed_x, runtime


def read_simulation(path, *, names, moves):
    """Simulator outputs and applied angle of one operation-informed run, checked against the command."""
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    required = ["t", "drumAngleDeg"]+names
    if not rows or any(k not in rows[0] for k in required):
        raise ValueError(f"Missing simulation columns: {path}")
    a = np.asarray([[float(row[k]) for k in required] for row in rows], dtype=np.float64)
    if a.shape != (501, len(required)) or not np.all(np.isfinite(a)):
        raise ValueError(f"Requires 501 finite rows on the 0-200 s grid: {path}")
    time_delta = float(np.max(np.abs(a[:, 0]-TIME)))
    expected = control(moves)[0]
    differences = np.abs(a[:, 1]-expected)
    storage = None
    match = re.fullmatch(r"results_drum_profile_(\d{5})", Path(path).stem)
    if match:
        raw = Path(path).with_name("run_"+match.group(1)+".mat")
        if raw.is_file():
            from scipy.io import loadmat
            data = loadmat(raw, variable_names=["data_2"])
            if "data_2" not in data or data["data_2"].dtype.kind != "f":
                raise ValueError(f"Missing numeric Dymola data_2 matrix: {raw}")
            storage = data["data_2"].dtype.name
    bounds = np.full(len(TIME), 1e-8, dtype=np.float64)
    if storage == "float32":
        # Bound float32 angle and time rounding of the stored trajectory, in degrees.
        def half_ulp32(values):
            v = np.asarray(values, np.float32)
            above = np.nextafter(v, np.float32(np.inf)).astype(float)-v.astype(float)
            below = v.astype(float)-np.nextafter(v, np.float32(-np.inf)).astype(float)
            return np.maximum(above, below)/2
        max_rate = max(abs(m["speed_deg_s"]) for m in moves)
        angle_rounding = float(half_ulp32(np.max(np.abs(expected))))
        time_rounding = half_ulp32(np.minimum(TIME+.4, 200.))
        arithmetic = 16*np.finfo(float).eps*np.maximum(1., np.abs(expected))
        bounds = angle_rounding+max_rate*time_rounding+arithmetic
    if time_delta > 1e-8 or np.any(differences > bounds):
        raise ValueError(f"Simulation grid/applied angle disagrees with input: {path}: "
                         f"{time_delta}, {float(differences.max())}")
    return a[:, 2:], a[:, 1]


def forecast_stage(profiles, simulations, out, *, models, stats, names, seed_x, identity=None, limit=None):
    """Forecast the operation-informed calibration and test runs.

    Writes operational_{cal,test}.h5 in `out`; simulation CSVs are read from
    `simulations`/{split}/{id}.csv.
    """
    out, simulations = Path(out), Path(simulations)
    written = {}
    for split in ("cal", "test"):
        chosen = [p for p in profiles if p["split"] == split][:limit]
        path = out/f"operational_{split}.h5"
        with h5py.File(path, "w") as f:
            f.attrs.update(completed=False, feedback=FEEDBACK, member_count=MEMBERS, ensemble_std_ddof=0,
                           target_names=np.asarray(names, dtype="S"))
            if identity is not None:
                f.attrs["manifest_identity"] = identity
            for i, p in enumerate(chosen):
                y, angle = read_simulation(simulations/split/(p["id"]+".csv"), names=names, moves=p["moves"])
                x = operational_input(angle, seed_x, stats)
                members, mean, spread = ensemble(models, x, stats)
                g = f.create_group(p["id"])
                for key, value in dict(member_predictions_scaled=members, mean=mean, spread=spread,
                                       truth=raw_to_scaled(y, stats, "y").astype(np.float32),
                                       truth_physical=y, control_physical=angle, time_seconds=TIME).items():
                    g.create_dataset(key, data=value, compression="gzip")
                g.attrs.update(family=p["family"], split=split)
                if i % 20 == 0:
                    print(f"Operational {split} forecasts: {i+1}/{len(chosen)}", flush=True)
            f.attrs["completed"] = True
        written[split] = path
    return written
