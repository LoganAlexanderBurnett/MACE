"""Simulate one batch of stochastic control trajectories with the Modelica plant model in Dymola.

Reads drum_profile_*.mat from variography_profiles/batch_000N/ and writes
results_drum_profile_NNNNN.csv/.mat and a batch summary CSV to sim_profiles/batch_000N/
(data archive, or --out with the same layout). Solver settings come from the batch
config: Dassl, tolerance 1e-4, output every 0.4 s, 0 to 200 s. Trajectories with an
existing result are skipped, so an interrupted batch can be resumed.
Requires Dymola and its Python interface.
Run: python scripts/pipeline/02_simulate.py --config configs/controls_batch_0003.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mace_uq import paths
from mace_uq.simulate.dymola import BatchConfig, DymolaBatchRunner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="Batch config (configs/controls_batch_000N.json).")
    parser.add_argument("--data-root", type=Path, default=None,
                        help=f"Data archive root (default: ${paths.DATA_ROOT_ENV_VAR}).")
    parser.add_argument("--profiles", type=Path, default=None,
                        help="Folder of control MAT files (default: the batch folder in the data archive).")
    parser.add_argument("--out", type=Path, default=None,
                        help="Write under this folder instead of the data archive.")
    args = parser.parse_args()

    config_path = args.config if args.config.exists() or args.config.is_absolute() else paths.REPO / args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    batch = f"batch_{config['batch_number']:04d}"
    profiles_dir = args.profiles or paths.data(paths.CONTROLS / batch, args.data_root)
    base = args.out if args.out is not None else paths.data_root(args.data_root)
    out_dir = base / paths.SIMULATIONS / batch

    cfg = BatchConfig(
        profiles_dir=str(profiles_dir),
        out_dir=str(out_dir),
        output_interval=config["dymola_output_interval"],
        method=config["dymola_method"],
        tolerance=config["dymola_tolerance"],
        summary_csv=(f"batch_summary_sigmatheta{config['sigma_theta_target']}"
                     f"-ell{config['ell']}-seed{config['seed']}.csv"),
    )
    runner = DymolaBatchRunner(cfg)
    try:
        runner.start()
        runner.run_all()
    finally:
        runner.close()


if __name__ == "__main__":
    main()
