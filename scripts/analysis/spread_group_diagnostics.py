"""Diagnostics for the MACE-Horizon coverage across the ten spread groups of Fig. 9.

Same groups and calibration as scripts/figures/fig09_spread_error.py (stochastic test set,
eps = 1e-3). Per group:
  1. fraction of points with spread below eps, and the share of the MACE-Horizon width that comes
     from eps, sum(q eps) / sum(q (spread + eps)), with q the quantile of each point's step and output;
  2. 95th percentile of the MACE score, next to the mean and median of q over the group's points;
  3. quantiles of t = |error| / spread (no floor) and the tail ratios p95/p50 and p99/p50
     (2.91 and 3.82 for a normal error with standard deviation proportional to the spread);
  4. coverage with the floor reduced to 1e-6 and the quantiles recalibrated.
Writes: outputs/numbers/spread_group_diagnostics.json.
Run: python scripts/analysis/spread_group_diagnostics.py
"""
from __future__ import annotations

import numpy as np

from mace_uq import paths
from mace_uq.conformal import EPS, quantiles
from mace_uq.io import load_forecasts, write_json
from mace_uq.metrics import spread_groups

N_GROUPS = 10
KEYS = ("group", "fraction_spread_below_eps", "eps_share_of_width", "score_p95", "q_mean", "q_median", "coverage",
        "t_p50", "t_p95", "t_p99", "t_p999", "p95_over_p50", "p99_over_p50", "coverage_eps_1e-6", "zero_spread_points")


def main():
    sets, _ = load_forecasts()
    cal, te = sets["stoch_cal"], sets["stoch_test"]
    y, mu, sd = te["truth"], te["mean"], te["spread"]
    g = spread_groups(sd, N_GROUPS).ravel()
    err = np.abs(y - mu)
    q = np.broadcast_to(np.float32(quantiles(cal)["horizon"]), y.shape)
    s = (err / (sd + EPS)).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (err / sd).ravel()
    q6 = np.float32(quantiles(cal, eps=np.float32(1e-6))["horizon"])
    cov6 = ((err / (sd + np.float32(1e-6))) <= q6).ravel()
    sdf, qf = sd.ravel().astype(np.float64), q.ravel().astype(np.float64)
    order = np.argsort(g, kind="stable")
    rows = []
    for k, idx in enumerate(np.array_split(order, N_GROUPS)):
        tk = t[idx][np.isfinite(t[idx])]
        p50, p95, p99, p999 = np.percentile(tk, [50, 95, 99, 99.9])
        values = (k + 1, np.mean(sdf[idx] < EPS), np.sum(qf[idx] * EPS) / np.sum(qf[idx] * (sdf[idx] + EPS)),
                  np.percentile(s[idx], 95), qf[idx].mean(), np.median(qf[idx]), np.mean(s[idx] <= qf[idx]),
                  p50, p95, p99, p999, p95 / p50, p99 / p50, cov6[idx].mean(), int(np.sum(~np.isfinite(t[idx]))))
        rows.append(dict(zip(KEYS, [float(v) for v in values])))
    out = dict(groups=rows, pooled_coverage_eps_1e6=float(cov6.mean()))
    write_json(paths.output_dir("numbers") / "spread_group_diagnostics.json", out)
    for r in rows:
        print(" ".join(f"{k}={v:.4g}" for k, v in r.items()))


if __name__ == "__main__":
    main()
