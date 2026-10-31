"""Table 9: operation-informed calibration applied to the operation-informed test set (recalibrated).

Quantiles from the 1,000 operation-informed calibration trajectories, applied to the 2,000
operation-informed test forecasts, for the Horizon and Trajectory bands. Coverage is pointwise
(Horizon) or whole-trajectory (Trajectory). The Joint bands are in Table 8.
Writes: outputs/tables/table09_operational_recalibration.{tex,csv}.
Run: python scripts/tables/table09_operational_recalibration.py
"""
from __future__ import annotations

from mace_uq.io import load_forecasts
from mace_uq.tables import band_summary, summary_rows, uq_tabular, write

ORDER = ("MACE-Horizon", "Abs-Horizon", "MACE-Trajectory", "Abs-Trajectory")


def main():
    sets, T = load_forecasts()
    s = band_summary(sets["op_cal"], sets["op_test"], T, ORDER)
    write("table09_operational_recalibration", uq_tabular(s, ORDER), summary_rows(s, ORDER))


if __name__ == "__main__":
    main()
