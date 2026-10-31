"""Table 8: Joint bands on the operation-informed test set, transferred and recalibrated.

Joint coverage of all 15 outputs over the whole forecast on the 2,000 operation-informed test
trajectories, with quantiles from the 1,000 stochastic calibration trajectories (transferred) and
from the 1,000 operation-informed calibration trajectories (recalibrated). Width is the mean scaled
width and the interval score is in scaled space.
Writes: outputs/tables/table08_operational_joint.{tex,csv}.
Run: python scripts/tables/table08_operational_joint.py
"""
from __future__ import annotations

from mace_uq.io import load_forecasts
from mace_uq.tables import band_summary, f4, write

METHODS = ("MACE-Joint", "Abs-Joint")


def main():
    sets, T = load_forecasts()
    s = {label: band_summary(sets[cal], sets["op_test"], T, METHODS)
         for label, cal in (("transferred", "stoch_cal"), ("recalibrated", "op_cal"))}
    lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{Transferred} & \multicolumn{3}{c}{Recalibrated} \\",
             r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
             r"Method & Coverage & Mean width & Interval score & Coverage & Mean width & Interval score \\", r"\midrule"]
    rows = []
    for m in METHODS:
        cells = []
        for label in ("transferred", "recalibrated"):
            p = s[label][m]["pooled"]
            cells += [f4(p["coverage"]), f4(p["width"]), f4(p["score"])]
            rows.append(dict(method=m, calibration=label, coverage=p["coverage"], width=p["width"], interval_score=p["score"]))
        lines.append(f"{m} & " + " & ".join(cells) + r" \\")
    write("table08_operational_joint", "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n", rows)


if __name__ == "__main__":
    main()
