"""Largest drum velocity over all 9,000 stochastic control trajectories (batches 1-3).

Reads the interval velocities of every stored control table and reports the maximum |v| per
batch and overall, and the number of trajectories with |v| >= 1 deg/s.
Writes: outputs/numbers/control_velocity.json.
Run: python scripts/analysis/control_velocity_check.py
"""
from __future__ import annotations

import csv

import numpy as np

from mace_uq import paths
from mace_uq.io import write_json


def max_velocity(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [s.strip() for s in reader.fieldnames]
        v = [abs(float(r["Drum_Velocity(deg/s)"])) for r in reader if r["Drum_Velocity(deg/s)"].strip()]
    return max(v)


def main():
    out = {}
    for batch in (1, 2, 3):
        files = sorted(paths.data(paths.CONTROLS / f"batch_{batch:04d}").glob("drum_profile_*.csv"))
        vmax = np.array([max_velocity(f) for f in files])
        out[f"batch_{batch:04d}"] = dict(trajectories=len(files), max_abs_velocity_deg_s=float(vmax.max()),
                                         at_or_above_1_deg_s=int((vmax >= 1).sum()))
        print(out[f"batch_{batch:04d}"], flush=True)
    out["all"] = dict(trajectories=sum(b["trajectories"] for b in out.values()),
                      max_abs_velocity_deg_s=max(b["max_abs_velocity_deg_s"] for b in out.values()),
                      at_or_above_1_deg_s=sum(b["at_or_above_1_deg_s"] for b in out.values()))
    write_json(paths.output_dir("numbers") / "control_velocity.json", out)
    print(out["all"])


if __name__ == "__main__":
    main()
