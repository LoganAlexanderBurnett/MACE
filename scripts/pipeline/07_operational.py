"""Generate, simulate and forecast the operation-informed B/C/D/F drum maneuvers.

Stages (run in order, each with --stage):
  generate  draw 1,000 calibration and 2,000 test maneuvers (seed 20261010) and write
            one MAT control table per trajectory and operational_manifest.json in --study
  simulate  run the plant model in Dymola on every MAT table; CSVs go to --study/simulation/{cal,test}
  forecast  run the ten-member recursive forecast on every simulated trajectory, starting
            from the 45-degree steady state; writes operational_{cal,test}.h5
With --archive, forecast reads the simulations stored in the data archive instead of --study.
Metrics are computed by the table scripts. No training, scaler fitting or outcome-based selection.
Config: configs/operational.json.
Run: python scripts/pipeline/07_operational.py --stage forecast --archive [--limit N]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mace_uq import paths
from mace_uq.controls import operational
from mace_uq.io import operational_manifest, write_json
from mace_uq.rollout import forecast_stage, frozen_inputs, read_simulation


def generate_stage(c, study):
    m = operational.generate(study, calibration_count=c["operational_calibration_count"],
                             test_count=c["operational_test_count"], seed=c["profile_seed"],
                             settling_seconds=c["early_settling_seconds"])
    same = m["identity"] == operational_manifest()["identity"]
    print(f"Generated {len(m['profiles'])} maneuvers; identical to configs/operational_manifest.json: {same}",
          flush=True)
    return m


def simulate_stage(c, study):
    from mace_uq.simulate.dymola import BatchConfig, DymolaBatchRunner
    from mace_uq.io import read_scaler
    manifest = operational.load_manifest(study)
    names = list(read_scaler()[1]["target_names"])
    metapath = study/"simulation_metadata.json"
    metadata = dict(completed=False, manifest_identity=manifest["identity"], model_name=c["model_name"],
                    output_interval=c["output_interval"], package=paths.MODELICA_PACKAGE.relative_to(paths.REPO).as_posix())
    write_json(metapath, metadata)
    for split in ("cal", "test"):
        results = study/"simulation"/split
        results.mkdir(parents=True, exist_ok=True)
        chosen = [p for p in manifest["profiles"] if p["split"] == split]
        done = [p for p in chosen if (results/(p["id"]+".csv")).exists()]
        print(f"Existing {split} simulations: {len(done)}/{len(chosen)}", flush=True)
        if len(done) < len(chosen):
            cfg = BatchConfig(package_mo=str(paths.MODELICA_PACKAGE), model_name=c["model_name"],
                              profiles_dir=str(study/"profiles"/split), out_dir=str(results),
                              table_name="profile", output_interval=c["output_interval"], skip_existing=True)
            runner = DymolaBatchRunner(cfg)
            try:
                runner.start()
                runner.run_all()
            finally:
                runner.close()
        for p in chosen:
            read_simulation(results/(p["id"]+".csv"), names=names, moves=p["moves"])
    metadata["completed"] = True
    write_json(metapath, metadata)
    return metadata


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=("generate", "simulate", "forecast"))
    p.add_argument("--config", type=Path, default=paths.CONFIGS/"operational.json")
    p.add_argument("--study", type=Path, default=None, help="study folder (default outputs/operational)")
    p.add_argument("--archive", action="store_true", help="forecast from the simulations in the data archive")
    p.add_argument("--out", type=Path, default=None, help="forecast folder (default <study>/forecasts)")
    p.add_argument("--limit", type=int, default=None, help="forecast only the first N trajectories of each split")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None, help="overrides the config")
    args = p.parse_args()
    c = json.loads(args.config.read_text(encoding="utf-8"))
    study = (args.study or paths.output_dir("operational")).resolve()
    if args.stage == "generate":
        generate_stage(c, study)
    elif args.stage == "simulate":
        simulate_stage(c, study)
    else:
        if args.archive:
            simulations, manifest = paths.data(paths.OPERATIONAL/"simulation"), operational_manifest()
        else:
            simulations = study/"simulation"
            manifest = (operational.load_manifest(study, check_files=False)
                        if (study/"operational_manifest.json").exists() else operational_manifest())
        out = (args.out or study/"forecasts").resolve()
        root = paths.data_root()
        if out == root or root in out.parents:
            raise ValueError(f"Write outputs outside the data archive: {out}")
        existing = [out/f"operational_{s}.h5" for s in ("cal", "test") if (out/f"operational_{s}.h5").exists()]
        if existing and not args.overwrite:
            raise FileExistsError(f"Existing outputs (use --overwrite): {existing}")
        out.mkdir(parents=True, exist_ok=True)
        models, stats, names, seed_x, runtime = frozen_inputs(args.device or c["device"], c["torch_threads"])
        metadata = dict(completed=False, target_names=names, member_count=len(models), limit=args.limit,
                        manifest_identity=manifest["identity"], runtime=runtime,
                        initial_history="configs/steady_state.json", initial_history_physical=seed_x)
        write_json(out/"forecast_metadata.json", metadata)
        forecast_stage(manifest["profiles"], simulations, out, models=models, stats=stats, names=names,
                       seed_x=seed_x, identity=manifest["identity"], limit=args.limit)
        metadata["completed"] = True
        write_json(out/"forecast_metadata.json", metadata)
    print(f"Completed {args.stage}: {study if args.stage != 'forecast' else out}", flush=True)


if __name__ == "__main__":
    main()
