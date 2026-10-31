"""Numbers for the transfer of the stochastic calibration to the operation-informed controls.

On the 2,000 operation-informed test trajectories:
  1. Per output, MACE and Abs Trajectory coverage and mean scaled width, transferred (stochastic
     calibration) and recalibrated (operation-informed calibration), and the MACE-Trajectory
     quantiles of both calibrations.
  2. After a change in drum velocity: mean |error| of the ensemble mean and mean ensemble spread at
     each 0.4 s step since the change, each divided by its settled level (mean over 20-30 s after
     the change), for P, T_f and rho$. Each change starts a window that ends at the next change.
  3. Pointwise miss rate of MACE-Horizon with the stochastic calibration, by time since the last
     change: the fraction of points outside the band, pooled over all post-change windows, for
     [0, 10) s, [10, 30) s and 30 s or later, and the largest 0.4 s bin in [10, 30) s.
Writes: outputs/numbers/transfer_mechanism.json.
Run: python scripts/analysis/transfer_mechanism.py
"""
from __future__ import annotations

import numpy as np

from mace_uq import paths
from mace_uq.conformal import abs_covered, abs_quantiles, covered, half_widths, quantiles
from mace_uq.controls.operational import steps_since_change
from mace_uq.io import load_forecasts, write_json
from mace_uq.plotting import DT

NAMES = ("n", "Tf", "rho_dollars")
MAXLAG = 76                 # 30 s
EARLY = 15                  # 0-5.6 s, where the post-change error peaks
LATE = slice(50, 76)        # 20-30 s, the settled level
WINDOWS = {"0-10 s": (0, 25), "10-30 s": (25, 75), "30 s and later": (75, None)}  # steps since the change


def main():
    sets, T = load_forecasts()
    op = sets["op_test"]
    since = steps_since_change(op["control"])
    t = np.arange(MAXLAG) * DT
    prof = lambda v: np.array([v[since == k].mean() for k in range(MAXLAG)], dtype=np.float64)
    out = {"per_output": {}, "mechanism": {}, "miss_rate_after_change": {}}

    q = {label: quantiles(sets[key]) for label, key in (("transferred", "stoch_cal"), ("recalibrated", "op_cal"))}
    qa = {label: abs_quantiles(sets[key]) for label, key in (("transferred", "stoch_cal"), ("recalibrated", "op_cal"))}
    for label, key in (("transferred", "stoch_cal"), ("recalibrated", "op_cal")):
        h = half_widths(sets[key], op)
        mace = covered(op, q[label]["trajectory"]).all(axis=1).mean(axis=0)
        absolute = abs_covered(op, qa[label]["trajectory"]).all(axis=1).mean(axis=0)
        w_mace = (2 * h["MACE-Trajectory"]).astype(np.float64).mean(axis=(0, 1))
        w_abs = (2 * h["Abs-Trajectory"]).astype(np.float64).mean(axis=(0, 1))
        for j, name in enumerate(T):
            out["per_output"].setdefault(name, {}).update({
                f"mace_coverage_{label}": float(mace[j]), f"mace_width_{label}": float(w_mace[j]),
                f"abs_coverage_{label}": float(absolute[j]), f"abs_width_{label}": float(w_abs[j]),
                f"mace_trajectory_quantile_{label}": float(q[label]["trajectory"][j])})

    err = np.abs(op["truth"] - op["mean"])
    for name in NAMES:
        j = T.index(name)
        e, s = prof(err[..., j]), prof(op["spread"][..., j])
        er, sr = e / e[LATE].mean(), s / s[LATE].mean()
        k = int(er[:EARLY].argmax())
        out["mechanism"][name] = dict(
            err_peak_over_settled=float(er[k]), err_peak_time_s=float(t[k]),
            spread_at_err_peak_over_settled=float(sr[k]),
            spread_over_settled_range_0_30s=[float(sr.min()), float(sr.max())],
            err_over_settled_range_0_30s=[float(er.min()), float(er.max())],
            spread_over_err_range_0_30s=[float((s / e).min()), float((s / e).max())])

    miss = ~covered(op, q["transferred"]["horizon"])
    for name in NAMES:
        j = T.index(name)
        m = miss[..., j]
        curve = np.array([m[since == k].mean() for k in range(int(since.max()) + 1)])
        rates = {}
        for label, (a, b) in WINDOWS.items():
            sel = (since >= a) & (since < b) if b is not None else since >= a
            rates[label] = float(m[sel].mean())
        k = 25 + int(curve[25:75].argmax())
        rates["largest_bin_10_30s"] = dict(rate=float(curve[k]), time_s=float(k * DT))
        out["miss_rate_after_change"][name] = rates
    write_json(paths.output_dir("numbers") / "transfer_mechanism.json", out)
    for name in NAMES:
        print(name, out["mechanism"][name])
        print(name, out["miss_rate_after_change"][name])


if __name__ == "__main__":
    main()
