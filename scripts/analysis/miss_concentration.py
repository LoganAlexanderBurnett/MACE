"""How the pointwise misses of the two Horizon bands are spread across output trajectories.

Stochastic calibration and test sets, eps = 1e-3. For each (test trajectory, output) pair, the
number of steps outside the band. Reports the fraction of pairs with no miss (the whole-trajectory
coverage), the mean miss count among pairs with at least one miss, and the share of all misses in
the worst 10% of pairs.
Writes: outputs/numbers/miss_concentration.json.
Run: python scripts/analysis/miss_concentration.py
"""
from __future__ import annotations

import numpy as np

from mace_uq import paths
from mace_uq.conformal import EPS, abs_quantiles, quantiles
from mace_uq.io import load_forecasts, write_json


def main():
    sets, _ = load_forecasts()
    cal, te = sets["stoch_cal"], sets["stoch_test"]
    y, mu, sd = te["truth"], te["mean"], te["spread"]
    halves = {"MACE-Horizon": np.float32(quantiles(cal)["horizon"]) * (sd + EPS),
              "Abs-Horizon": np.broadcast_to(np.float32(abs_quantiles(cal)["horizon"]), y.shape)}
    out = {}
    for m, h in halves.items():
        miss = ~((y >= mu - h) & (y <= mu + h))
        count = miss.sum(axis=1).ravel()
        out[m] = dict(pointwise_miss=float(miss.mean()), no_miss=float(np.mean(count == 0)),
                      mean_misses_if_any=float(count[count > 0].mean()),
                      share_in_worst_10pct=float(np.sort(count)[::-1][:count.size // 10].sum() / count.sum()))
        print(m, out[m])
    write_json(paths.output_dir("numbers") / "miss_concentration.json", out)


if __name__ == "__main__":
    main()
