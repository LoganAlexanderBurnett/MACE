"""Wall-clock time of one 200 s Dymola simulation, compile excluded.

Needs Dymola and its Python interface.
    python scripts/timing/time_dymola.py --profiles 20 --repeats 5

The model is translated once with a fixed profile file name. Before each run
the selected control MAT is copied over that file, and simulateModel is called
with the identical problem string, so Dymola reuses the compiled dymosim.
dymosim.exe's mtime is checked before and after to show that nothing was retranslated.

Solver settings match the data generation (mace_uq.simulate.dymola): Dassl,
tolerance 1e-4, output interval 0.4 s. The first repeat of each trajectory is
compared with the archived simulation.
Writes: outputs/timing/dymola_timing.csv.
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from mace_uq import paths

MODEL = 'MicroreactorPK.Experiments.RunOneProfile'
PROFILE_FILE = 'timing_profile.mat'
PROBLEM = (f'{MODEL}(profileFile="{PROFILE_FILE}", tableName="profile", '
           'angleColumn=2, velColumn=3, accColumn=4)')
SETTINGS = dict(startTime=0.0, stopTime=200.0, outputInterval=0.4,
                method='Dassl', tolerance=1e-4)
CHECK_VARS = ['TN2', 'Tm', 'Thp', 'Tf', 'Tsg', 'n', 'rho_dollars', 'T_steam_out', 'x_steam_out']


def test_profiles(count):
    """Evenly spaced stochastic test trajectories (sorted names), no performance input."""
    from mace_uq.io import manifest
    names = sorted(manifest('test'))
    return [names[i] for i in np.linspace(0, len(names)-1, count, dtype=int)]


def control_mat(result_name):
    number = int(re.search(r'(\d{5})$', result_name).group(1))
    batch = paths.simulation_dir(result_name).name
    return paths.data(paths.CONTROLS/batch/f'drum_profile_{number:05d}.mat')


def stored_result(result_name):
    with open(paths.simulation_dir(result_name)/f'{result_name}.csv', newline='') as fh:
        rows = list(csv.DictReader(fh))
    return {v: np.array([float(r[v]) for r in rows]) for v in CHECK_VARS}


def integration_cpu_seconds(workdir):
    log = Path(workdir)/'dslog.txt'
    if not log.exists():
        return None
    m = re.search(r'CPU-time for integration\s*:\s*([\d.eE+-]+)', log.read_text(errors='ignore'))
    return float(m.group(1)) if m else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--profiles', type=int, default=20)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--workdir', type=Path, default=None, help='Dymola working folder (default outputs/timing/dymola_work)')
    p.add_argument('--out', type=Path, default=None)
    args = p.parse_args()

    from dymola.dymola_interface import DymolaInterface
    workdir = (args.workdir or paths.output_dir('timing', 'dymola_work')).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    out = args.out or paths.output_dir('timing')/'dymola_timing.csv'
    names = test_profiles(args.profiles)
    dymola = DymolaInterface()
    try:
        dymola.openModel(paths.MODELICA_PACKAGE.as_posix())
        dymola.cd(workdir.as_posix())
        shutil.copy2(control_mat(names[0]), workdir/PROFILE_FILE)
        if not dymola.translateModel(PROBLEM):
            sys.exit(dymola.getLastErrorLog())
        exe = workdir/'dymosim.exe'
        exe_mtime = exe.stat().st_mtime_ns

        def simulate(name, tag):
            shutil.copy2(control_mat(name), workdir/PROFILE_FILE)
            t0 = time.perf_counter()
            ok = dymola.simulateModel(PROBLEM, resultFile=f'timing_{tag}', **SETTINGS)
            wall = time.perf_counter() - t0
            if not ok:
                sys.exit(dymola.getLastErrorLog())
            return wall, dymola.getLastResultFileName()

        for i in range(args.warmup):
            simulate(names[0], f'warmup{i}')

        rows = []
        for name in names:
            for r in range(args.repeats):
                wall, result = simulate(name, 'run')
                cpu = integration_cpu_seconds(workdir)
                diff = None
                if r == 0:
                    size = dymola.readTrajectorySize(result)
                    sim = dict(zip(['t']+CHECK_VARS, dymola.readTrajectory(result, ['Time']+CHECK_VARS, size)))
                    ref = stored_result(name)
                    grid = np.arange(0, 200.0001, 0.4)
                    diff = max(float(np.max(np.abs(np.interp(grid, sim['t'], sim[v]) - ref[v])
                                            / (np.ptp(ref[v]) or 1.0))) for v in CHECK_VARS)
                rows.append(dict(profile=name, repeat=r, wall_s=wall, cpu_integration_s=cpu,
                                 max_rel_diff_vs_stored=diff))
                print(f'{name} r{r}: {wall:.3f} s wall, {cpu} s integration', flush=True)

        if exe.stat().st_mtime_ns != exe_mtime:
            sys.exit('dymosim.exe was rebuilt during timing: compile time leaked into the measurement')
    finally:
        dymola.close()

    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    walls = [r['wall_s'] for r in rows]
    cpus = [r['cpu_integration_s'] for r in rows if r['cpu_integration_s'] is not None]
    print(f'\nDymola, {len(names)} profiles x {args.repeats} repeats, {SETTINGS["method"]} tol {SETTINGS["tolerance"]}')
    print(f'median wall {statistics.median(walls):.3f} s  (IQR {np.percentile(walls, 25):.3f}-{np.percentile(walls, 75):.3f})')
    if cpus:
        print(f'median integration CPU {statistics.median(cpus):.3f} s')
    print(f'max relative difference vs stored data: {max(r["max_rel_diff_vs_stored"] for r in rows if r["max_rel_diff_vs_stored"] is not None):.2e}')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
