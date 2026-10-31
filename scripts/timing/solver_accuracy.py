"""How much do the simulations move if Dymola runs at tolerance 1e-6 instead of 1e-4?

Needs Dymola and its Python interface.
    python scripts/timing/solver_accuracy.py

Reruns 5 of the 20 timing trajectories (every 4th) at Dassl 1e-6, compares all 15
outputs with the archived 1e-4 simulations on the 0.4 s grid, in output-scaled units
(divided by the training-scaler span), and puts the ensemble-mean forecast
error on the same trajectories next to it.
Writes: outputs/timing/solver_accuracy.csv.
"""
from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent)]
from time_dymola import PROBLEM, PROFILE_FILE, control_mat, test_profiles  # noqa: E402

from mace_uq import paths  # noqa: E402

TARGETS = ['TN2', 'Tm', 'Thp', 'Tf', 'Tsg', 'c[1]', 'c[2]', 'c[3]', 'c[4]', 'c[5]', 'c[6]',
           'n', 'rho_dollars', 'T_steam_out', 'x_steam_out']
GRID = np.round(np.arange(501) * 0.4, 6)
TOLERANCE = 1e-6


def stored(name):
    with open(paths.simulation_dir(name)/f'{name}.csv', newline='') as fh:
        rows = list(csv.DictReader(fh))
    return np.array([[float(r[v]) for v in TARGETS] for r in rows])


def main():
    import h5py
    from dymola.dymola_interface import DymolaInterface
    from mace_uq.io import read_scaler

    native, meta = read_scaler()
    assert list(meta['target_names']) == TARGETS
    span = np.asarray(native['y']['span'], dtype=float)
    names = test_profiles(20)[::4]
    work = paths.output_dir('timing', 'solver_accuracy_work').resolve()

    dymola = DymolaInterface()
    diffs = []
    try:
        dymola.openModel(paths.MODELICA_PACKAGE.as_posix())
        dymola.cd(work.as_posix())
        shutil.copy2(control_mat(names[0]), work/PROFILE_FILE)
        if not dymola.translateModel(PROBLEM):
            sys.exit(dymola.getLastErrorLog())
        for name in names:
            shutil.copy2(control_mat(name), work/PROFILE_FILE)
            if not dymola.simulateModel(PROBLEM, startTime=0.0, stopTime=200.0, outputInterval=0.4,
                                        method='Dassl', tolerance=TOLERANCE, resultFile='tol1e-6'):
                sys.exit(dymola.getLastErrorLog())
            result = dymola.getLastResultFileName()
            size = dymola.readTrajectorySize(result)
            cols = [np.asarray(c, float) for c in dymola.readTrajectory(result, ['Time']+TARGETS, size)]
            t = cols[0]
            keep = np.r_[t[:-1] != t[1:], True]                     # keep last of duplicate event times
            fine = np.column_stack([np.interp(GRID, t[keep], c[keep]) for c in cols[1:]])
            diffs.append(np.abs(fine - stored(name)) / span)         # (501, 15), output-scaled
            print(f'{name}: max scaled diff {diffs[-1].max():.2e}', flush=True)
    finally:
        dymola.close()
    d = np.stack(diffs)                                              # (5, 501, 15)

    with h5py.File(paths.data(paths.STOCHASTIC_TEST), 'r') as f:
        err = np.stack([np.abs(f[n]['ensemble_mean_scaled'][()] - f[n]['y_true_scaled'][()]) for n in names])

    out = paths.output_dir('timing')/'solver_accuracy.csv'
    with open(out, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['output', 'max_abs_diff_scaled', 'mean_abs_diff_scaled', 'surrogate_mae_scaled', 'surrogate_max_abs_err_scaled'])
        for j, name in enumerate(TARGETS):
            w.writerow([name, d[..., j].max(), d[..., j].mean(), err[..., j].mean(), err[..., j].max()])
    print(f'\nprofiles: {names}')
    print(f'{"output":12s} {"max |1e-6 - 1e-4|":>18s} {"mean":>10s} {"surrogate MAE":>14s} {"surrogate max":>14s}')
    for j, name in enumerate(TARGETS):
        print(f'{name:12s} {d[..., j].max():18.2e} {d[..., j].mean():10.2e} {err[..., j].mean():14.2e} {err[..., j].max():14.2e}')
    print(f'{"all":12s} {d.max():18.2e} {d.mean():10.2e} {err.mean():14.2e} {err.max():14.2e}')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
