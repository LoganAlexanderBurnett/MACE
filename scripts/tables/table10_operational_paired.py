"""Table 10: recalibrated minus transferred results on the operation-informed test set.

For each band, the pooled coverage, mean scaled width and mean interval score with the
operation-informed calibration minus the same with the stochastic calibration, on the same 2,000
test forecasts, with 95% paired bootstrap intervals from 10,000 resamples of whole test
trajectories (seed 20261011). Every row uses the same resamples.
Writes: outputs/tables/table10_operational_paired.{tex,csv}.
Run: python scripts/tables/table10_operational_paired.py
"""
from __future__ import annotations

import numpy as np

from mace_uq.conformal import evaluate, half_widths
from mace_uq.io import load_forecasts
from mace_uq.metrics import bootstrap_indices, bootstrap_means, interval
from mace_uq.tables import EVENT, SHORT, write

ORDER = ("MACE-Horizon", "Abs-Horizon", "MACE-Trajectory", "Abs-Trajectory", "MACE-Joint", "Abs-Joint")
SEED = 20261011


def per_trajectory(test, half, event):
    """Per test trajectory: coverage of the targeted event, mean width and mean interval score."""
    ev = evaluate(test, half)
    m = ev["mask"]
    cov = (m.mean(axis=(1, 2)) if event == "horizon" else m.all(axis=1).mean(axis=1) if event == "trajectory"
           else m.all(axis=(1, 2)).astype(np.float64))
    return np.column_stack([cov, ev["width"].mean(axis=(1, 2)), ev["score"].mean(axis=(1, 2))])


def signed(v):
    return f"{v:+.4f}"


def main():
    sets, T = load_forecasts()
    te = sets["op_test"]
    transferred, recalibrated = half_widths(sets["stoch_cal"], te), half_widths(sets["op_cal"], te)
    n = len(te["truth"])
    indices = bootstrap_indices(n, seed=SEED)
    lines = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"Method & $\Delta$ coverage & $\Delta$ width & $\Delta$ interval score  \\", r"\midrule"]
    rows = []
    for m in ORDER:
        event = EVENT[m]
        diff = per_trajectory(te, recalibrated[m], event) - per_trajectory(te, transferred[m], event)
        point = diff.mean(axis=0)
        lo, hi = interval(bootstrap_means(diff, indices))
        cells = [f"{signed(p)} [{signed(a)}, {signed(b)}]" for p, a, b in zip(point, lo, hi)]
        lines.append(f"{SHORT[m]} & " + " & ".join(cells) + r" \\")
        for k, metric in enumerate(("coverage", "width", "interval_score")):
            rows.append(dict(method=m, metric=metric, difference=point[k], ci_lower=lo[k], ci_upper=hi[k]))
    write("table10_operational_paired", "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n", rows)


if __name__ == "__main__":
    main()
