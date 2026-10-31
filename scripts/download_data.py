"""Fetch the data archive into MACE_DATA_ROOT, or check what is already there.

The archive will be published on Zenodo with the article; until then only the check runs.
With --check (the default while no record is set), the script lists which of the files used by
the figure, table and analysis scripts are present under the data root.
Run: python scripts/download_data.py [--check]
"""
from __future__ import annotations

import argparse
import sys

from mace_uq import paths

ZENODO_RECORD = None          # set to the record ID when the archive is published
ZENODO_DOI = "10.5281/zenodo.0000000"

# Data used by each reproduction level, relative to the data root.
LEVEL_1 = {"stochastic forecasts (calibration)": paths.STOCHASTIC_CAL,
           "stochastic forecasts (test)": paths.STOCHASTIC_TEST,
           "operation-informed forecasts (calibration)": paths.OPERATIONAL_CAL,
           "operation-informed forecasts (test)": paths.OPERATIONAL_TEST,
           "stochastic simulations, batch 1": paths.SIMULATIONS / "batch_0001",
           "stochastic simulations, batch 2": paths.SIMULATIONS / "batch_0002",
           "stochastic simulations, batch 3": paths.SIMULATIONS / "batch_0003",
           "stochastic controls, batch 1": paths.CONTROLS / "batch_0001",
           "stochastic controls, batch 2": paths.CONTROLS / "batch_0002",
           "stochastic controls, batch 3": paths.CONTROLS / "batch_0003"}
LEVEL_2 = {"scaled data set": paths.SCALED_DATASET}
LEVEL_3 = {"operation-informed controls and simulations": paths.OPERATIONAL / "simulation"}


def check():
    root = paths.data_root()
    print(f"data root: {root}")
    missing = 0
    for level, files in (("1 figures and tables", LEVEL_1), ("2 forecasts", LEVEL_2), ("3 pipeline", LEVEL_3)):
        print(f"level {level}")
        for label, rel in files.items():
            ok = (root / rel).exists()
            missing += not ok and level.startswith("1")
            print(f"  [{'ok' if ok else 'missing'}] {label}: {rel.as_posix()}")
    return missing


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="only list which files are present")
    args = parser.parse_args()
    if not args.check and ZENODO_RECORD is None:
        print(f"The data archive ({ZENODO_DOI}) is not published yet. Checking the data root instead.\n")
    elif not args.check:
        raise NotImplementedError("Download from the published record")
    sys.exit(1 if check() else 0)


if __name__ == "__main__":
    main()
