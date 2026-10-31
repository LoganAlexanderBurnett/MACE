"""Wall-clock time of one 200 s recursive forecast from a single LSTM member.

Twenty evenly spaced stochastic test trajectories (sorted names). Batch size 1, one
member (model_0), 501 recursive steps including the Y-to-X feedback mapping, the same
loop as mace_uq.rollout.corrected_rollout. Excluded from the timed region: loading the
checkpoint, scaler and data, and building the scaled control windows. Warm-up rollouts
run before timing. The first repeat of each trajectory is checked against the archived
member-0 forecast.
Writes: outputs/timing/surrogate_timing.csv.
Run: python scripts/timing/time_surrogate.py --profiles 20 --repeats 5 --threads 1
"""
from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path

import numpy as np

from mace_uq import paths


def test_profiles(count):
    """Evenly spaced stochastic test trajectories (sorted names), no performance input."""
    from mace_uq.io import manifest
    names = sorted(manifest("test"))
    return [names[i] for i in np.linspace(0, len(names)-1, count, dtype=int)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profiles", type=int, default=20)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--threads", type=int, default=1, help="torch CPU threads (Dymola runs one thread)")
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    import h5py
    import torch
    from mace_uq.io import read_scaler
    from mace_uq.model import load_ensemble
    from mace_uq.rollout import operational_input, steady_state_window, target_to_input

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    native, meta = read_scaler()
    n = len(meta["target_names"])
    seed_x = steady_state_window(meta["input_feature_names"])
    model = load_ensemble(device=device)[0]
    model.eval()

    names = test_profiles(args.profiles)
    with h5py.File(paths.data(paths.STOCHASTIC_TEST), "r") as f:
        inputs = {k: operational_input(f[k]["control"][()].astype(np.float64), seed_x, native) for k in names}
        reference = {k: f[k]["member_predictions_scaled"][0] for k in names}

    def rollout(x):
        history = x[0, :, :n].copy()
        out = np.empty((len(x), n), dtype=np.float32)
        with torch.inference_mode():
            for t in range(len(x)):
                frame = np.concatenate([history, x[t, :, n:]], axis=1)
                out[t] = model(torch.from_numpy(frame[None]).to(device)).cpu().numpy()[0]
                if t+1 < len(x):
                    history = np.vstack([history[1:], target_to_input(out[t], native)])
        return out

    for _ in range(args.warmup):
        rollout(inputs[names[0]])
    rows = []
    for name in names:
        for r in range(args.repeats):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred = rollout(inputs[name])
            if device.type == "cuda":
                torch.cuda.synchronize()
            wall = time.perf_counter()-t0
            diff = float(np.max(np.abs(pred-reference[name]))) if r == 0 else None
            rows.append(dict(profile=name, repeat=r, wall_s=wall, per_step_ms=1e3*wall/len(pred),
                             max_abs_diff_vs_saved_member0=diff))
            print(f"{name} r{r}: {wall:.3f} s", flush=True)

    out = args.out or paths.output_dir("timing")/"surrogate_timing.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    walls = [r["wall_s"] for r in rows]
    print(f"\nSurrogate member 0, {args.device}, {args.threads} thread(s), batch 1, {len(names)} trajectories x {args.repeats}")
    print(f"median wall per 200 s forecast {statistics.median(walls):.3f} s  "
          f"(IQR {np.percentile(walls, 25):.3f}-{np.percentile(walls, 75):.3f})")
    print(f"max |diff| vs saved member-0 forecast: "
          f"{max(r['max_abs_diff_vs_saved_member0'] for r in rows if r['max_abs_diff_vs_saved_member0'] is not None):.2e}")
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}")


if __name__ == "__main__":
    main()
