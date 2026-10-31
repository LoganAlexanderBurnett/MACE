"""Table C.1: run time of one 200 s trajectory.

Assembled from the timing CSVs: scripts/timing/time_dymola.py (needs Dymola),
time_surrogate.py (needs torch) and time_conformal.py. Each value is the median over
20 stochastic test trajectories with 5 repeats each, with the interquartile range where measured.
Times depend on the machine. By default the CSVs measured for the paper (results/timing/) are
used; pass --measured to use the ones in outputs/timing/ written by the timing scripts.
Writes: outputs/tables/tableC1_timing.{tex,json}.
Run: python scripts/tables/tableC1_timing.py [--measured]
"""
from __future__ import annotations

import argparse
import csv

import numpy as np

from mace_uq import paths
from mace_uq.tables import write


def column(folder, name, key):
    with open(folder / name, newline="") as f:
        return np.array([float(r[key]) for r in csv.DictReader(f) if r[key] != ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--measured", action="store_true")
    folder = paths.output_dir("timing") if parser.parse_args().measured else paths.RESULTS / "timing"
    dymola = column(folder, "dymola_timing.csv", "wall_s")
    member = column(folder, "surrogate_timing.csv", "wall_s")
    per_step = column(folder, "surrogate_timing.csv", "per_step_ms")
    band = column(folder, "conformal_timing.csv", "band_per_traj_ms")
    calibrate = column(folder, "conformal_timing.csv", "calibrate_1000_traj_s")
    q = lambda a: np.percentile(a, [50, 25, 75])
    d, s = q(dymola), q(member)
    data = dict(dymola_s=d.tolist(), member_s=s.tolist(), ensemble_s=10 * s[0], per_step_ms=float(np.median(per_step)),
                band_ms=float(np.median(band)), calibrate_ms=[1e3 * calibrate.min(), 1e3 * calibrate.max()])
    rows = [(r"Dymola simulation (DASSL, tolerance $10^{-4}$)", f"{d[0]:.3f}~s ({d[1]:.3f}--{d[2]:.3f}~s)"),
            ("Surrogate, one member (one CPU thread)", f"{s[0]:.3f}~s ({s[1]:.3f}--{s[2]:.3f}~s)"),
            ("Surrogate, ten-member ensemble", f"about {10 * s[0]:.2f}~s"),
            ("MACE bands from computed forecasts", f"{np.median(band):.2f}~ms"),
            (r"MACE quantiles, 1{,}000 calibration trajectories (once)",
             f"{1e3 * calibrate.min():.0f}--{1e3 * calibrate.max():.0f}~ms")]
    tex = "\n".join([r"\begin{tabular}{@{}ll@{}}", r"\toprule", r"Step & Time per trajectory \\", r"\midrule",
                     *[f"{a} & {b} \\\\" for a, b in rows], r"\bottomrule", r"\end{tabular}"]) + "\n"
    write("tableC1_timing", tex, data=data)


if __name__ == "__main__":
    main()
