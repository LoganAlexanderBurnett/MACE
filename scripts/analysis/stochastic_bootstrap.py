"""Paired bootstrap comparisons of MACE and absolute-error bands on the stochastic test set.

For each event (Horizon, Trajectory, Joint), the relative reduction in mean scaled width and in
mean interval score of the MACE band against the absolute-error band, 1 - MACE / Abs, with 95%
percentile intervals from 10,000 resamples of whole test trajectories (seed 20261009), shared by
all methods; calibration is held fixed. Also the whole-trajectory and joint coverage of the
Horizon bands, which they are not calibrated for.
Writes: outputs/numbers/stochastic_bootstrap.json.
Run: python scripts/analysis/stochastic_bootstrap.py
"""
from __future__ import annotations

import numpy as np

from mace_uq import paths
from mace_uq.conformal import METHODS, evaluate, half_widths
from mace_uq.io import load_forecasts, write_json
from mace_uq.metrics import bootstrap_indices, bootstrap_means, interval

SEED = 20261009


def main():
    sets, _ = load_forecasts()
    te = sets["stoch_test"]
    halves = half_widths(sets["stoch_cal"], te)
    stats, out = {}, {"methods": {}, "reduction": {}}
    for m in METHODS:
        ev = evaluate(te, halves[m])
        mask = ev["mask"]
        stats[m] = np.column_stack([ev["width"].mean(axis=(1, 2)), ev["score"].mean(axis=(1, 2))])
        out["methods"][m] = dict(width=float(ev["width"].mean()), interval_score=float(ev["score"].mean()),
                                 pointwise_coverage=float(mask.mean()),
                                 trajectory_coverage=float(mask.all(axis=1).mean()),
                                 joint_coverage=float(mask.all(axis=(1, 2)).mean()))
        del ev
    idx = bootstrap_indices(len(te["truth"]), seed=SEED)
    for event in ("Horizon", "Trajectory", "Joint"):
        mace, absolute = stats[f"MACE-{event}"], stats[f"Abs-{event}"]
        point = 1 - mace.mean(axis=0) / absolute.mean(axis=0)
        draws = 1 - bootstrap_means(mace, idx) / bootstrap_means(absolute, idx)
        lo, hi = interval(draws)
        out["reduction"][event] = {k: dict(estimate=float(point[i]), ci=[float(lo[i]), float(hi[i])])
                                   for i, k in enumerate(("width", "interval_score"))}
    write_json(paths.output_dir("numbers") / "stochastic_bootstrap.json", out)
    for event, r in out["reduction"].items():
        print(f"{event:10s} " + "  ".join(f"{k} {100*v['estimate']:.1f}% [{100*v['ci'][0]:.1f}, {100*v['ci'][1]:.1f}]"
                                         for k, v in r.items()))
    for m in ("MACE-Horizon", "Abs-Horizon"):
        v = out["methods"][m]
        print(f"{m:13s} whole-trajectory coverage {v['trajectory_coverage']:.4f}  joint {v['joint_coverage']:.4f}")


if __name__ == "__main__":
    main()
