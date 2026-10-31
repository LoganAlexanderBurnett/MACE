"""Table 5: Horizon and Trajectory bands on the stochastic test set, all 15 outputs.

Calibration on the 1,000 stochastic calibration trajectories, test on the 2,000 stochastic test
trajectories, at the 95% target. Coverage is pointwise for the Horizon bands and whole-trajectory for
the Trajectory bands; width is the mean scaled width and the interval score is in scaled space.
Writes: outputs/tables/table05_stochastic_uq.{tex,csv}.
Run: python scripts/tables/table05_stochastic_uq.py
"""
from __future__ import annotations

from mace_uq.io import load_forecasts
from mace_uq.tables import band_summary, summary_rows, uq_tabular, write

METHODS = ("MACE-Horizon", "Abs-Horizon", "MACE-Trajectory", "Abs-Trajectory")


def main():
    sets, T = load_forecasts()
    s = band_summary(sets["stoch_cal"], sets["stoch_test"], T, METHODS)
    write("table05_stochastic_uq", uq_tabular(s, METHODS), summary_rows(s, METHODS))


if __name__ == "__main__":
    main()
