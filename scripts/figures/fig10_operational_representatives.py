"""Fig. 10: one operation-informed test trajectory per maneuver family.

Selection (no forecast, error or coverage is used): for family B, C, D and F in turn (index i),
the candidates are the family's test trajectories, restricted for B, C and D to those whose
simulated x_steam,out falls below 1 at some step (no F trajectory does). 25 candidates are drawn
without replacement with seed 20261016 + i from the name-sorted list, and kept in sorted order;
the figure shows the third of the 25.
Columns are the families and rows are the drum angle, P, rho$, T_f and x_steam,out, each row with
one vertical scale. Each panel shows the simulator, the ensemble mean and the MACE-Trajectory band
calibrated on the operation-informed calibration set, in physical units. Misses are counted in
scaled space with inclusive bounds, as in the tables.
Writes: outputs/figures/fig10_operational_representatives.{pdf,png}, outputs/numbers/fig10.json.
Run: python scripts/figures/fig10_operational_representatives.py
"""
from __future__ import annotations

import h5py
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from mace_uq import paths
from mace_uq.conformal import EPS, quantiles
from mace_uq.controls.operational import FAMILIES
from mace_uq.io import load_forecasts, operational_manifest, read_scaler, write_json
from mace_uq.plotting import LABEL, MEAN, REPRESENTATIVE_RC, SIM, TEXT_WIDTH_IN, TIME, physical, save, style_axis, tint

METHOD = "MACE-Trajectory"
SEED, COUNT, SHOWN = 20261016, 25, 3
TITLES = {"B": "Single maneuver\nand hold", "C": "Successive maneuvers\nand holds",
          "D": "Maneuver\nand return", "F": "Bidirectional\nmaneuvers"}
ROWS = ("n", "rho_dollars", "Tf", "x_steam_out")
HEIGHT_IN = 5.8


def below_one(split, quality):
    """Per trajectory of the split, whether the simulated x_steam,out falls below 1, in manifest order."""
    rel = paths.OPERATIONAL_TEST if split == "test" else paths.OPERATIONAL_CAL
    out = {}
    with h5py.File(paths.data(rel), "r") as f:
        for p in operational_manifest()["profiles"]:
            if p["split"] == split:
                out[p["id"]] = (p["family"], bool(np.any(f[p["id"]]["truth_physical"][:, quality] < 1.0)))
    return out


def choose(test):
    chosen = {}
    for i, family in enumerate(FAMILIES):
        eligible = sorted(pid for pid, (fam, dips) in test.items() if fam == family and (dips or family == "F"))
        picks = np.sort(np.random.default_rng(SEED + i).choice(len(eligible), size=COUNT, replace=False))
        chosen[family] = eligible[int(picks[SHOWN - 1])]
    return chosen


def row_limits(vals):
    lo, hi = min(v.min() for v in vals), max(v.max() for v in vals)
    pad = 0.04 * (hi - lo)
    return lo - pad, hi + pad


def main():
    sets, T = load_forecasts()
    stats, _ = read_scaler()
    jq = T.index("x_steam_out")
    test, cal = below_one("test", jq), below_one("cal", jq)
    chosen = choose(test)
    to_phys, scale = physical(stats, T)
    q = np.float32(quantiles(sets["op_cal"])["trajectory"])
    te = sets["op_test"]
    names = list(te["names"])
    cols = []
    for family in FAMILIES:
        pid = chosen[family]
        i = names.index(pid)
        y, mu, sd = te["truth"][i], te["mean"][i], te["spread"][i]
        h = q * (sd + np.float32(EPS))
        cols.append(dict(family=family, pid=pid, y=to_phys(y), mu=to_phys(mu), half=h.astype(np.float64) * scale,
                         miss=~((y >= mu - h) & (y <= mu + h)), theta=te["control"][i]))

    with plt.rc_context(REPRESENTATIVE_RC):
        fig, axes = plt.subplots(len(ROWS) + 1, 4, figsize=(TEXT_WIDTH_IN, HEIGHT_IN), sharex=True,
                                 sharey="row", layout="constrained",
                                 gridspec_kw=dict(height_ratios=[0.5] + [1] * len(ROWS)))
        fig.get_layout_engine().set(h_pad=0.02, w_pad=0.02, hspace=0.01, wspace=0.01)
        for c, d in enumerate(cols):
            axes[0, c].plot(TIME, d["theta"], color="k", lw=0.8)
            axes[0, c].set_title(TITLES[d["family"]])
            for r, name in enumerate(ROWS, start=1):
                j = T.index(name)
                mu, h = d["mu"][:, j], d["half"][:, j]
                axes[r, c].fill_between(TIME, mu - h, mu + h, color=tint(METHOD), lw=0)
                axes[r, c].plot(TIME, d["y"][:, j], **SIM)
                axes[r, c].plot(TIME, mu, **MEAN)
        axes[0, 0].set_ylabel(r"$\theta$ (°)")
        axes[0, 0].set_ylim(*row_limits([d["theta"] for d in cols]))
        for r, name in enumerate(ROWS, start=1):
            j = T.index(name)
            vals = [v for d in cols for v in (d["y"][:, j], d["mu"][:, j] - d["half"][:, j], d["mu"][:, j] + d["half"][:, j])]
            axes[r, 0].set_ylim(*row_limits(vals))
            axes[r, 0].set_ylabel(LABEL[name])
        for ax in axes.flat:
            style_axis(ax)
            ax.set_xticks([0, 100, 200])
        for ax in axes[-1]:
            ax.set_xlabel("Time (s)")
            labels = ax.get_xticklabels()                      # keep 200 and the next 0 apart
            labels[0].set_horizontalalignment("left")
            labels[-1].set_horizontalalignment("right")
        handles = [plt.Line2D([], [], label="Simulator", **SIM),
                   plt.Line2D([], [], label="Ensemble mean", **MEAN),
                   matplotlib.patches.Patch(facecolor=tint(METHOD), lw=0, label="MACE-Trajectory band")]
        fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
        save(fig, paths.output_dir("figures"), "fig10_operational_representatives")

    misses = {}
    for d in cols:
        misses[d["pid"]] = {}
        for name in T:
            k = np.where(d["miss"][:, T.index(name)])[0]
            if len(k):
                runs = np.split(k, np.where(np.diff(k) > 1)[0] + 1)
                misses[d["pid"]][name] = dict(steps=int(len(k)),
                                              spans_s=[[float(TIME[r[0]]), float(TIME[r[-1]])] for r in runs])
    count = lambda split, family: (sum(dips for fam, dips in split.values() if fam == family),
                                   sum(fam == family for fam, _ in split.values()))
    write_json(paths.output_dir("numbers") / "fig10.json", dict(
        chosen=chosen, misses=misses,
        quality_below_one_count={s: {f: dict(zip(("below_one", "total"), count(split, f))) for f in FAMILIES}
                                 for s, split in (("test", test), ("cal", cal))}))
    print("chosen", chosen)
    print("misses", misses)


if __name__ == "__main__":
    main()
