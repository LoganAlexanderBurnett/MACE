"""Table 6: Joint bands on the stochastic test set.

Joint coverage requires all 15 outputs to stay inside the band at all 501 steps. Calibration on the
1,000 stochastic calibration trajectories, test on the 2,000 stochastic test trajectories.
Writes: outputs/tables/table06_joint_uq.{tex,csv}.
Run: python scripts/tables/table06_joint_uq.py
"""
from __future__ import annotations

from mace_uq.io import load_forecasts
from mace_uq.tables import band_summary, f4, write

METHODS = ("MACE-Joint", "Abs-Joint")


def main():
    sets, T = load_forecasts()
    s = band_summary(sets["stoch_cal"], sets["stoch_test"], T, METHODS)
    lines = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule", r"Method & Coverage & Mean width & Interval score  \\", r"\midrule"]
    rows = []
    for m in METHODS:
        p = s[m]["pooled"]
        lines.append(f"{m} & {f4(p['coverage'])} & {f4(p['width'])} & {f4(p['score'])} \\\\")
        rows.append(dict(method=m, coverage=p["coverage"], width=p["width"], interval_score=p["score"]))
    write("table06_joint_uq", "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n", rows)


if __name__ == "__main__":
    main()
