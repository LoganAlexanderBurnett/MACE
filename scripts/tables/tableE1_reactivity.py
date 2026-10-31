"""Table E.1: reactivity diagnostic, original forecasts against in-loop reactivity forecasts.

Reads the forecasts written by scripts/analysis/reactivity_rollout.py (outputs/reactivity/).
Each variant is calibrated on its own forecasts: stochastic quantiles from its stochastic
calibration forecasts, operation-informed quantiles from its operation-informed calibration
forecasts. Coverage is whole-trajectory, width is the mean scaled width. Also the number of
stochastic test trajectories whose ensemble-mean T_f error exceeds 10 K, and the pooled scaled
MAE and RMSE of the ensemble mean on the stochastic test set.
Writes: outputs/tables/tableE1_reactivity.{tex,json}.
Run: python scripts/tables/tableE1_reactivity.py
"""
from __future__ import annotations

import numpy as np

from mace_uq import paths
from mace_uq.conformal import EPS, abs_covered, abs_quantiles, covered, quantiles
from mace_uq.io import read_scaler
from mace_uq.tables import write

SETS = ("stochastic_cal", "stochastic_test", "operational_cal", "operational_test")
SHOW = ("rho_dollars", "Tf", "Tm")


def load(key, variant):
    z = np.load(paths.output_dir("reactivity") / f"{key}_{variant}.npz")
    return {k: z[k] for k in z.files}


def trajectory(d, q, absolute=False):
    """Whole-trajectory coverage per output (J,) and mean scaled width per output (J,)."""
    if absolute:
        cov, width = abs_covered(d, q), np.broadcast_to(2 * np.float32(q), d["truth"].shape)
    else:
        cov, width = covered(d, q), 2 * np.float32(q) * (d["spread"] + EPS)
    return cov.all(axis=1).mean(axis=0), width.astype(np.float64).mean(axis=(0, 1))


def summarize(variant, span_tf):
    d = {k: load(k, variant) for k in SETS}
    T = list(d["stochastic_test"]["targets"])
    qs, qo = quantiles(d["stochastic_cal"])["trajectory"], quantiles(d["operational_cal"])["trajectory"]
    aqo = abs_quantiles(d["operational_cal"])["trajectory"]
    st, op = d["stochastic_test"], d["operational_test"]
    transferred, _ = trajectory(op, qs)
    recal, recal_w = trajectory(op, qo)
    abs_recal, abs_recal_w = trajectory(op, aqo, absolute=True)
    stoch, stoch_w = trajectory(st, qs)
    e = np.abs(st["truth"] - st["mean"])
    tf_max = e[..., T.index("Tf")].max(axis=1) * span_tf
    return dict(transferred=float(transferred.mean()),
                transferred_by_output={n: float(transferred[T.index(n)]) for n in SHOW},
                recalibrated=[float(recal.mean()), float(recal_w.mean())],
                abs_recalibrated=[float(abs_recal.mean()), float(abs_recal_w.mean())],
                stochastic_test=[float(stoch.mean()), float(stoch_w.mean())],
                rho_quantile=[float(qs[T.index("rho_dollars")]), float(qo[T.index("rho_dollars")])],
                recal_width_ratio_mace_over_abs=float(recal_w.mean() / abs_recal_w.mean()),
                tf_error_over_10K=int((tf_max > 10).sum()), tf_error_max_K=float(tf_max.max()),
                mae=float(e.mean()), rmse=float(np.sqrt((e.astype(np.float64) ** 2).mean())))


def main():
    stats, meta = read_scaler()
    span_tf = float(stats["y"]["span"][meta["target_names"].index("Tf")])
    r = {v: summarize(v, span_tf) for v in ("original", "inloop")}
    o, i = r["original"], r["inloop"]
    pair = lambda a, b: f"{a[0]:.3f} / {a[1]:.4f} & {b[0]:.3f} / {b[1]:.4f}"
    by = lambda x: " / ".join(f"{x['transferred_by_output'][n]:.3f}" for n in SHOW)
    rows = [("MACE-Trajectory, transferred coverage", f"{o['transferred']:.3f} & {i['transferred']:.3f}"),
            (r"\quad $\rho_\$$ / $T_f$ / $T_m$", f"{by(o)} & {by(i)}"),
            ("MACE-Trajectory, recalibrated coverage / width", pair(o["recalibrated"], i["recalibrated"])),
            ("Abs-Trajectory, recalibrated coverage / width", pair(o["abs_recalibrated"], i["abs_recalibrated"])),
            ("MACE-Trajectory, stochastic test coverage / width", pair(o["stochastic_test"], i["stochastic_test"])),
            (r"$\rho_\$$ MACE-Trajectory quantile, stochastic / operation-informed",
             f"{o['rho_quantile'][0]:.2f} / {o['rho_quantile'][1]:.2f} & {i['rho_quantile'][0]:.2f} / {i['rho_quantile'][1]:.2f}"),
            (r"Stochastic test trajectories with $T_f$ error above 10~K (worst)",
             f"{o['tf_error_over_10K']} ({o['tf_error_max_K']:.1f}~K) & {i['tf_error_over_10K']} ({i['tf_error_max_K']:.0f}~K)"),
            (r"Stochastic test MAE / RMSE in scaled space ($\times10^{-3}$)",
             f"{1e3*o['mae']:.2f} / {1e3*o['rmse']:.2f} & {1e3*i['mae']:.2f} / {1e3*i['rmse']:.1f}")]
    tex = "\n".join([r"\begin{tabular}{@{}lll@{}}", r"\toprule", r" & Original & In-loop \\", r"\midrule",
                     *[f"{a} & {b} \\\\" for a, b in rows], r"\bottomrule", r"\end{tabular}"]) + "\n"
    write("tableE1_reactivity", tex, data=r)


if __name__ == "__main__":
    main()
