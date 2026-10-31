"""Run every figure, table and analysis script that needs only the saved forecasts (level 1).

Outputs go to outputs/ (or MACE_OUTPUT_DIR): figures/, tables/, numbers/. Scripts that need torch,
Dymola or the forecasts of the reactivity diagnostic are listed at the end and not run.
Run: python scripts/reproduce.py [--skip-slow]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEVEL_1 = ["figures/fig04_control_sampling.py", "figures/fig05_training_dataset.py",
           "figures/fig06_operational_controls.py", "figures/fig07_stochastic_representative.py",
           "figures/fig08_stochastic_uq.py", "figures/fig09_spread_error.py",
           "figures/fig10_operational_representatives.py", "figures/fig11_transfer_failure.py",
           "tables/table04_forecast_accuracy.py", "tables/table05_stochastic_uq.py", "tables/table06_joint_uq.py",
           "tables/table07_operational_transfer.py", "tables/table08_operational_joint.py",
           "tables/table09_operational_recalibration.py", "tables/table10_operational_paired.py", "tables/tableB1_floor_selection.py", "tables/tableC1_timing.py",
           "analysis/stochastic_bootstrap.py", "analysis/miss_concentration.py",
           "analysis/spread_group_diagnostics.py", "analysis/transfer_mechanism.py",
           "analysis/control_velocity_check.py"]
SLOW = {"figures/fig05_training_dataset.py", "analysis/control_velocity_check.py"}
NOT_RUN = ["analysis/reactivity_rollout.py, then tables/tableE1_reactivity.py (torch)",
           "analysis/validation_outlier.py (torch, scaled data set)",
           "timing/time_dymola.py, timing/solver_accuracy.py (Dymola)",
           "timing/time_surrogate.py (torch), timing/time_conformal.py",
           "pipeline/01_controls.py ... 07_operational.py (full pipeline)"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-slow", action="store_true", help="skip the scripts that read all simulation or control files")
    args = parser.parse_args()
    failed = []
    for script in LEVEL_1:
        if args.skip_slow and script in SLOW:
            continue
        t0 = time.perf_counter()
        print(f"== {script}", flush=True)
        if subprocess.run([sys.executable, str(HERE / script)]).returncode:
            failed.append(script)
        print(f"   {time.perf_counter() - t0:.0f} s", flush=True)
    print("\nNot run here:", *NOT_RUN, sep="\n  ")
    if failed:
        print("\nFailed:", *failed, sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
