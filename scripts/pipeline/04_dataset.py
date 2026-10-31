"""Build the LSTM data set from the simulation CSVs, then split and min-max scale it.

Settings are read from configs/dataset.json (lookback, batches, scaling) and the split
manifests from configs/splits/. Outputs go to the data archive at the locations the
other scripts read, or under --out with the same relative layout. With --names, only
the given trajectories are built (unscaled, under --out), which is a quick check of
the builder against the archived data set.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py

from mace_uq import io, paths
from mace_uq.data import build, scaling


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=None,
                        help=f"Data archive root (default: ${paths.DATA_ROOT_ENV_VAR}).")
    parser.add_argument("--out", type=Path, default=None,
                        help="Write the data sets under this folder instead of the data archive.")
    parser.add_argument("--names", nargs="+", default=None,
                        help="Build only these trajectories (unscaled; requires --out).")
    parser.add_argument("--skip-build", action="store_true",
                        help="Split and scale an existing unscaled data set.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output files.")
    parser.add_argument("--quiet", action="store_true", help="No per-trajectory messages.")
    args = parser.parse_args()

    config = json.loads((paths.CONFIGS / "dataset.json").read_text(encoding="utf-8"))
    if (config["scaling_type"], config["scaler_fit_split"], config["split_strategy"]) != (
            scaling.SCALING_TYPE, "train", "fixed_manifest"):
        raise SystemExit("Only min-max scaling fitted on the training split of fixed manifests is supported.")
    if args.names and args.out is None:
        raise SystemExit("--names requires --out.")

    base = args.out if args.out is not None else paths.data_root(args.data_root)
    unscaled_dir = base / paths.UNSCALED_DATASET.parent
    lookback, batches = int(config["lookback"]), [str(b) for b in config["batches"]]
    unscaled_path = unscaled_dir / f"lstm_merged_batches_{'-'.join(batches)}_k{lookback}.h5"

    if not args.skip_build:
        if unscaled_path.exists() and not args.overwrite:
            raise SystemExit(f"{unscaled_path} exists; use --overwrite or --skip-build.")
        build.build_dataset(
            paths.data(paths.SIMULATIONS, args.data_root),
            unscaled_dir,
            build.load_steady_state(),
            lookback,
            batches,
            output_name=unscaled_path.name,
            names=args.names,
            verbose=not args.quiet,
        )
    if args.names:
        return

    manifests = {split: paths.CONFIGS / config["manifests"] / f"{split}_manifest.json" for split in scaling.SPLITS}
    counts = {split: len(io.manifest(split)) for split in scaling.SPLITS}
    scaled_path = base / paths.SCALED_DATASET.parent / scaling.output_name(unscaled_path, counts)
    if scaled_path.exists() and not args.overwrite:
        raise SystemExit(f"{scaled_path} exists; use --overwrite.")
    scaling.LSTMDatasetScalerSplitter(
        input_path=unscaled_path,
        test_manifest_path=manifests["test"],
        val_manifest_path=manifests["val"],
        cal_manifest_path=manifests["cal"],
        output_dir=scaled_path.parent,
        output_name=scaled_path.name,
    ).run()
    print(f"Saved scaled dataset to {scaled_path}")

    with h5py.File(scaled_path, "r") as f:
        for split in scaling.SPLITS:
            if set(f[f"{split}/files"].keys()) != set(io.manifest(split)):
                raise SystemExit(f"Split {split} of {scaled_path.name} differs from configs/splits.")
            print(f"{split}: {len(f[f'{split}/files']):,} trajectories")


if __name__ == "__main__":
    main()
