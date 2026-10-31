"""Split the 9,000 stochastic trajectories into the fixed train/val/cal/test manifests.

Writes {train,val,cal,test}_manifest.json to --out. With --check, compares them with
configs/splits/ and exits with status 1 if any split differs. Requires scikit-learn.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mace_uq import paths
from mace_uq.data import splits as split_lib


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=None,
                        help=f"Data archive root (default: ${paths.DATA_ROOT_ENV_VAR}).")
    parser.add_argument("--out", type=Path, default=None,
                        help="Folder for the manifests (default: <output dir>/splits).")
    parser.add_argument("--check", action="store_true",
                        help="Compare the new manifests with configs/splits/.")
    args = parser.parse_args()

    sim_root = paths.data(paths.SIMULATIONS, args.data_root)
    profiles, batches = split_lib.list_profiles(sim_root)
    splits = split_lib.split_profiles(profiles, batches)
    out = args.out if args.out is not None else paths.output_dir("splits")
    for names, path in zip(splits.values(), split_lib.write_manifests(splits, out)):
        print(f"Saved {len(names):,} profiles to {path}")

    if args.check:
        reference = paths.CONFIGS / "splits"
        differ = []
        for split, names in splits.items():
            stored = json.loads((reference / f"{split}_manifest.json").read_text(encoding="utf-8"))
            same = stored[f"{split}_profiles"] == names
            print(f"{split}: {len(names):,} profiles, {'matches' if same else 'DIFFERS FROM'} configs/splits")
            if not same:
                differ.append(split)
        if differ:
            sys.exit(1)


if __name__ == "__main__":
    main()
