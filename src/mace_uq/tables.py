"""Results tables: per-output metrics of the six bands and LaTeX rows in the paper's layout."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from mace_uq import conformal, paths
from mace_uq.io import write_json

COLUMNS = ("TN2", "Tm", "Thp", "Tf", "Tsg", "c[1]", "c[2]", "c[3]", "c[4]", "c[5]", "c[6]",
           "n", "rho_dollars", "T_steam_out", "x_steam_out")
HEADER = (r"$T_{N_2}$", r"$T_m$", r"$T_{hp}$", r"$T_f$", r"$T_{sg}$", *[rf"$c_{i}$" for i in range(1, 7)],
          r"$P$", r"$\rho_{\$}$", r"$T_{\mathrm{steam,out}}$", r"$x_{\mathrm{steam,out}}$")
SHORT = {"MACE-Horizon": "MACE-H", "Abs-Horizon": "Abs-H", "MACE-Trajectory": "MACE-T",
         "Abs-Trajectory": "Abs-T", "MACE-Joint": "MACE-J", "Abs-Joint": "Abs-J"}
EVENT = {m: m.split("-")[1].lower() for m in SHORT}


def band_summary(cal, test, targets, methods=conformal.METHODS):
    """Coverage of the targeted event, mean scaled width and mean interval score, per output and pooled.

    Pooled values average over the 15 outputs (for Horizon coverage, over all points; for Joint
    coverage, the joint coverage itself). Per-output Joint coverage is not defined.
    """
    order = [targets.index(c) for c in COLUMNS]
    halves = conformal.half_widths(cal, test)
    out = {}
    for m in methods:
        ev = conformal.evaluate(test, halves[m])
        cov = conformal.event_coverage(ev["mask"], EVENT[m])
        width, score = ev["width"].mean(axis=(0, 1)), ev["score"].mean(axis=(0, 1))
        out[m] = dict(
            coverage=None if np.isscalar(cov) else cov[order],
            width=width[order], score=score[order],
            pooled=dict(coverage=float(ev["mask"].mean()) if EVENT[m] == "horizon"
                        else float(np.mean(cov)) if EVENT[m] == "trajectory" else cov,
                        width=float(ev["width"].mean()), score=float(ev["score"].mean())))
        del ev
    return out


def f4(v, bold=False):
    s = f"{v:.4f}"
    return rf"\textbf{{{s}}}" if bold else s


def uq_rows(summary, methods, *, bold_below=None):
    """Tabular body rows: Coverage, Width and Interval score of each method, outputs then Pooled."""
    lines = []
    for m in methods:
        s = summary[m]
        lines.append(r"\midrule")
        for k, (label, key) in enumerate((("Coverage", "coverage"), ("Width", "width"), ("Interval score", "score"))):
            if s[key] is None:
                cells = ["--"] * len(COLUMNS)
            else:
                cells = [f4(v, bold_below is not None and key == "coverage" and v < bold_below) for v in s[key]]
            cells.append(f4(s["pooled"][key], bold=True))
            head = rf"\multirow{{3}}{{*}}{{{SHORT[m]}}}" if k == 0 else ""
            lines.append(f"{head}\n& {label}\n& " + " & ".join(cells[:5]) + "\n& " + " & ".join(cells[5:11])
                         + "\n& " + " & ".join(cells[11:]) + r" \\")
    return lines


def uq_tabular(summary, methods, *, bold_below=None):
    head = [r"\begin{tabular}{@{}ll*{16}{r}@{}}", r"\toprule",
            "Method & Metric\n" + "\n".join(f"& {h}" for h in HEADER) + "\n" + r"& \textbf{Pooled} \\"]
    body = uq_rows(summary, methods, bold_below=bold_below)
    return "\n".join(head + body + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def summary_rows(summary, methods):
    """Long-format rows (method, output, metric, value) for CSV output."""
    rows = []
    for m in methods:
        s = summary[m]
        for key in ("coverage", "width", "score"):
            values = [] if s[key] is None else list(zip(COLUMNS, s[key]))
            for name, v in values + [("pooled", s["pooled"][key])]:
                rows.append(dict(method=m, output=name, metric=key, value=float(v)))
    return rows


def write(name, tex, rows=None, data=None):
    """Write outputs/tables/<name>.tex, and .csv / .json if given."""
    out = paths.output_dir("tables")
    (out / f"{name}.tex").write_text(tex, encoding="utf-8")
    if rows:
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if data is not None:
        write_json(out / f"{name}.json", data)
    print("wrote", Path(out / f"{name}.tex").name)
