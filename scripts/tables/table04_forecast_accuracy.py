"""Table 4: forecast accuracy of each output on the stochastic and operation-informed test sets.

The error of the ensemble mean is taken in physical units against the simulator response stored
with the forecasts, and divided by the training range of each output for the scaled columns.
Physical errors are in the output's units, with reactor power P = 6n MW. Pooled MAE is the mean
of the 15 scaled MAEs, and pooled RMSE the square root of the mean of the 15 scaled MSEs.
Writes: outputs/tables/table04_forecast_accuracy.{tex,csv,json}.
Run: python scripts/tables/table04_forecast_accuracy.py
"""
from __future__ import annotations

import re

import h5py
import numpy as np

from mace_uq import paths
from mace_uq.io import decode_names, read_scaler
from mace_uq.plotting import POWER_MW_PER_N
from mace_uq.tables import COLUMNS, HEADER, write

UNITS = {"TN2": "K", "Tm": "K", "Thp": "K", "Tf": "K", "Tsg": "K", "n": "MW", "rho_dollars": r"\$",
         "T_steam_out": "K", "x_steam_out": "[-]", **{f"c[{i}]": "[-]" for i in range(1, 7)}}


def errors(kind, span, lo):
    """Sums of |e| and e^2 per output of the scaled error, and the number of points."""
    rel = paths.STOCHASTIC_TEST if kind == "stochastic" else paths.OPERATIONAL_TEST
    sa, ss, count = np.zeros(15), np.zeros(15), 0
    with h5py.File(paths.data(rel), "r") as f:
        targets = decode_names(f.attrs["target_names"])
        for name in f.keys():
            g = f[name]
            if kind == "stochastic":
                pred, truth = g["ensemble_mean_physical"][()].astype(np.float64), g["y_true_physical"][()].astype(np.float64)
            else:
                pred, truth = g["mean"][()].astype(np.float64) * span + lo, g["truth_physical"][()].astype(np.float64)
            e = (pred - truth) / span
            sa += np.abs(e).sum(axis=0)
            ss += np.square(e).sum(axis=0)
            count += len(e)
    return targets, sa / count, ss / count


def g3(v):
    """Three significant figures; values below 1e-3 in scientific notation."""
    s = f"{v:.2e}" if abs(v) < 1e-3 else f"{v:#.3g}"
    m = re.fullmatch(r"(-?[\d.]+)e([+-]\d+)", s)
    return rf"${m.group(1)}\times 10^{{{int(m.group(2))}}}$" if m else s


def main():
    stats, meta = read_scaler()
    span, lo = stats["y"]["span"].astype(np.float64), stats["y"]["min"].astype(np.float64)
    res, rows = {}, []
    for kind in ("stochastic", "operational"):
        targets, mae, mse = errors(kind, span, lo)
        if targets != meta["target_names"]:
            raise ValueError("Output order differs between forecasts and scaler")
        phys = span * np.where(np.array(targets) == "n", POWER_MW_PER_N, 1.0)
        res[kind] = dict(mae=mae, rmse=np.sqrt(mse), mae_physical=mae * phys, rmse_physical=np.sqrt(mse) * phys,
                         pooled_mae=float(mae.mean()), pooled_rmse=float(np.sqrt(mse.mean())))
    lines = []
    for c, h in zip(COLUMNS, HEADER):
        j = targets.index(c)
        cells = []
        for kind in ("stochastic", "operational"):
            r = res[kind]
            cells += [g3(1e3 * r["mae"][j]), g3(r["mae_physical"][j]), g3(1e3 * r["rmse"][j]), g3(r["rmse_physical"][j])]
            for metric in ("mae", "rmse"):
                rows.append(dict(set=kind, output=c, metric=metric, scaled=float(r[metric][j]),
                                 physical=float(r[metric + "_physical"][j]), unit=UNITS[c].replace("\\", "")))
        lead = r"\rule{0pt}{1.45em}" if c in ("c[1]", "n") else ""
        lines.append(f"{lead}{h} & {UNITS[c]} & " + " & ".join(cells) + r" \\")
    pooled = [g3(1e3 * res[k][m]) for k in ("stochastic", "operational") for m in ("pooled_mae", "pooled_rmse")]
    lines += [r"\hline", rf"\textbf{{Pooled}} & -- & {pooled[0]} & -- & {pooled[1]} & -- & {pooled[2]} & -- & {pooled[3]} & -- \\"]
    tex = "\n".join([r"\begin{tabular}{@{}lc|rr|rr|rr|rr@{}}", r"\hline",
                     r" & & \multicolumn{4}{|c|}{Stochastic trajectories} & \multicolumn{4}{c}{Operation-informed trajectories} \\",
                     r"\cline{3-6}\cline{7-10}",
                     r" & & \multicolumn{2}{|c|}{MAE} & \multicolumn{2}{c|}{RMSE} & \multicolumn{2}{c|}{MAE} & \multicolumn{2}{c}{RMSE} \\",
                     r"Output & Unit & \shortstack{Scaled\\($\times10^{-3}$)} & Physical & \shortstack{Scaled\\($\times10^{-3}$)} & Physical & \shortstack{Scaled\\($\times10^{-3}$)} & Physical & \shortstack{Scaled\\($\times10^{-3}$)} & Physical \\",
                     r"\hline", *lines, r"\hline", r"\end{tabular}"]) + "\n"
    write("table04_forecast_accuracy", tex, rows,
          {k: dict(pooled_mae=v["pooled_mae"], pooled_rmse=v["pooled_rmse"]) for k, v in res.items()})


if __name__ == "__main__":
    main()
