"""Enforce the reactivity relation inside the recursive rollout, on all four forecast sets.

The surrogate feeds all 15 predicted outputs, rho$ included, back as input history.
Two variants are run with the same batched recurrence as mace_uq.rollout:
  original  the unmodified rollout
  inloop    rho$ is replaced at every step, before the prediction is fed back, by
            rho$ = [rho_d(theta) + alpha_f (T_f - T_f0) + alpha_m (T_m - T_m0)] / beta
            evaluated at the drum angle and that member's predicted T_f and T_m
Sets: stochastic calibration (1,000) and test (2,000) from the scaled data set, and
operation-informed calibration (1,000) and test (2,000) from the archived forecast files.
All trajectories start from the 45-degree steady state of configs/steady_state.json.
Writes: outputs/reactivity/<set>_<variant>.npz (ensemble mean and spread, truth, theta,
names, targets, per-member max |T_f error| per trajectory) and runtime.json.
Run: python scripts/analysis/reactivity_rollout.py [--sets stochastic_cal ...] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from mace_uq import paths

# Plant neutronics constants (Appendix A).
BETA = 6.639069e-3
ALPHA_F, ALPHA_M = -4.59e-5, -2.21e-5
N_D, RHO1 = 12, -1.0978333e-2
RHO_SS = -1.9292876e-2
SETS = ("stochastic_cal", "stochastic_test", "operational_cal", "operational_test")


def rho_dollars(theta, Tf, Tm, Tf0, Tm0):
    drum = N_D*RHO1*(1-np.cos(np.pi*theta/180))/2-RHO_SS
    return (drum+ALPHA_F*(Tf-Tf0)+ALPHA_M*(Tm-Tm0))/BETA


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--batch", type=int, default=500)
    p.add_argument("--sets", nargs="*", choices=SETS, default=list(SETS))
    p.add_argument("--limit", type=int, default=None, help="only the first N trajectories of each set")
    args = p.parse_args()

    import h5py
    import torch
    from mace_uq.io import profile_group, read_scaler
    from mace_uq.model import load_ensemble
    from mace_uq.rollout import operational_input, steady_state_window, target_to_input

    torch.set_num_threads(args.threads)
    native, meta = read_scaler()
    T = list(meta["target_names"])
    n = len(T)
    jr, jf, jm = T.index("rho_dollars"), T.index("Tf"), T.index("Tm")
    ys, ym = native["y"]["span"].astype(np.float64), native["y"]["min"].astype(np.float64)
    xs, xm = native["x"]["span"].astype(np.float64), native["x"]["min"].astype(np.float64)
    seed_x = steady_state_window(meta["input_feature_names"])
    Tf0, Tm0 = float(seed_x[-1, jf]), float(seed_x[-1, jm])
    models = load_ensemble(device=torch.device("cpu"))
    for m in models:
        m.eval()
    out_dir = paths.output_dir("reactivity")

    def enforce(pred, theta_t):
        Tf = pred[:, jf].astype(np.float64)*ys[jf]+ym[jf]
        Tm = pred[:, jm].astype(np.float64)*ys[jm]+ym[jm]
        pred[:, jr] = ((rho_dollars(theta_t, Tf, Tm, Tf0, Tm0)-ym[jr])/ys[jr]).astype(np.float32)
        return pred

    def rollout(model, x, theta, inloop):
        B, H = x.shape[:2]
        history = x[:, 0, :, :n].copy()
        out = np.empty((B, H, n), dtype=np.float32)
        with torch.inference_mode():
            for t in range(H):
                frame = np.concatenate([history, x[:, t, :, n:]], axis=2)
                pred = model(torch.from_numpy(frame)).numpy().copy()
                if inloop:
                    pred = enforce(pred, theta[:, t])
                out[:, t] = pred
                if t+1 < H:
                    history = np.concatenate([history[:, 1:], target_to_input(pred, native)[:, None]], axis=1)
        return out

    def load(key):
        if key.startswith("stochastic"):
            split = key.split("_")[1]
            with h5py.File(paths.data(paths.SCALED_DATASET), "r") as f:
                names = sorted(f[f"{split}/files"].keys())[:args.limit]
                x = np.stack([profile_group(f, split, k)["X"][()] for k in names]).astype(np.float32)
                y = np.stack([profile_group(f, split, k)["Y"][()] for k in names]).astype(np.float32)
            theta = x[:, :, -1, -1].astype(np.float64)*xs[-1]+xm[-1]
        else:
            path = paths.data(paths.OPERATIONAL_CAL if key.endswith("cal") else paths.OPERATIONAL_TEST)
            with h5py.File(path, "r") as f:
                names = sorted(f.keys())[:args.limit]
                theta = np.stack([f[k]["control_physical"][()] for k in names]).astype(np.float64)
                y = np.stack([f[k]["truth"][()] for k in names]).astype(np.float32)
            x = np.stack([operational_input(a, seed_x, native) for a in theta])
        return names, x, y, theta

    runtime = {}
    for key in args.sets:
        names, x, y, theta = load(key)
        print(f"{key}: {len(names)} trajectories", flush=True)
        for variant, inloop in (("original", False), ("inloop", True)):
            t0 = time.perf_counter()
            members = np.empty((len(models), *y.shape), dtype=np.float32)
            for b in range(0, len(names), args.batch):
                sl = slice(b, b+args.batch)
                for mi, m in enumerate(models):
                    members[mi, sl] = rollout(m, x[sl], theta[sl], inloop)
            wall = time.perf_counter()-t0
            mean, spread = members.mean(axis=0), members.std(axis=0)
            tf_member_max = (np.abs(members[..., jf]-y[None, ..., jf]).max(axis=2)*ys[jf]).astype(np.float32)
            np.savez(out_dir/f"{key}_{variant}.npz", names=np.array(names), truth=y, theta=theta,
                     mean=mean, spread=spread, tf_member_max_abs_err_K=tf_member_max, targets=np.array(T))
            runtime[f"{key}/{variant}"] = dict(wall_s=wall, trajectories=len(names),
                                               s_per_trajectory_all_members=wall/len(names))
            print(f"  {variant}: {wall:.1f} s", flush=True)
            del members
    runtime.update(threads=args.threads, batch=args.batch, limit=args.limit, device="cpu", torch=torch.__version__)
    path = out_dir/"runtime.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(runtime)
    path.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
