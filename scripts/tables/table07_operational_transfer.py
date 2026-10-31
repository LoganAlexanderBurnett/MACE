"""Table 7: original stochastic calibration applied to the operation-informed test set (transferred).

Quantiles from the 1,000 stochastic calibration trajectories, applied to the 2,000
operation-informed test forecasts, for the Horizon and Trajectory bands. Coverage is pointwise
(Horizon) or whole-trajectory (Trajectory). The Joint bands are in Table 8.
Coverages below 0.90 are in bold.
Writes: outputs/tables/table07_operational_transfer.{tex,csv}.
Run: python scripts/tables/table07_operational_transfer.py
"""
from __future__ import annotations

from mace_uq.io import load_forecasts
from mace_uq.tables import band_summary, summary_rows, uq_tabular, write

ORDER = ("MACE-Horizon", "Abs-Horizon", "MACE-Trajectory", "Abs-Trajectory")


def main():
    sets, T = load_forecasts()
    s = band_summary(sets["stoch_cal"], sets["op_test"], T, ORDER)
    write("table07_operational_transfer", uq_tabular(s, ORDER, bold_below=0.90), summary_rows(s, ORDER))


if __name__ == "__main__":
    main()
