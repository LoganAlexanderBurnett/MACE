"""Fig. 7 and Fig. D.1: one stochastic test trajectory with the prediction bands.

Selection rule (fixed before the trajectory was plotted; coverage, misses and errors are not used):
  1. Eligible trajectories: stochastic test trajectories whose simulated x_steam,out is below 1
     for at least 10 s (25 of the 501 steps).
  2. For every test trajectory, the time-averaged ratio of MACE-Trajectory width to
     Abs-Trajectory width for P, rho$, T_f, T_steam,out and x_steam,out.
  3. The chosen trajectory is the eligible one whose five log ratios are closest to the medians
     over all test trajectories (smallest summed absolute difference; ties broken by name).
Fig. 7 shows the drum angle, then P, rho$, T_f, T_steam,out and x_steam,out (rows) with the band of
each of the four methods (columns). Fig. D.1 shows all 15 outputs with the two Trajectory bands.
Bands use the stochastic calibration and are plotted in physical units (P = 6n MW). Misses are
counted in scaled space with inclusive bounds, as in the tables.
Writes: outputs/figures/fig07_stochastic_representative.{pdf,png},
        outputs/figures/figD1_stochastic_representative_all15.{pdf,png},
        outputs/numbers/fig07.json (selection and the values quoted in the text).
Run: python scripts/figures/fig07_stochastic_representative.py
"""
from __future__ import annotations

import h5py
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from mace_uq import paths
from mace_uq.conformal import EPS, abs_quantiles, quantiles
from mace_uq.io import load_forecasts, read_scaler, write_json
from mace_uq.plotting import (COLORS, KEY, LABEL, MEAN, ORDER, REPRESENTATIVE_RC, SIM, TEXT_WIDTH_IN, TIME,
                              physical, save, style_axis, tint)

MIN_STEPS = 25
METHODS = ("MACE-Horizon", "Abs-Horizon", "MACE-Trajectory", "Abs-Trajectory")
TEMPERATURES = ("TN2", "Tm", "Thp", "Tf", "Tsg", "T_steam_out")


def physical_truth(names, column):
    """Simulated outputs in physical units as stored with the forecasts, shape (N, 501)."""
    with h5py.File(paths.data(paths.STOCHASTIC_TEST), "r") as f:
        return np.stack([f[n]["y_true_physical"][()][:, column] for n in names])


def select(sets, T):
    cal, te = sets["stoch_cal"], sets["stoch_test"]
    names = te["names"]
    cols = [T.index(k) for k in KEY]
    qm, qa = quantiles(cal)["trajectory"], abs_quantiles(cal)["trajectory"]
    mace_w = (qm[cols] * (te["spread"][..., cols] + EPS)).astype(np.float64).mean(axis=1)   # (N, 5)
    log_r = np.log(mace_w / qa[cols].astype(np.float64))
    med = np.median(log_r, axis=0)
    quality = physical_truth(names, T.index("x_steam_out"))
    below = (quality < 1.0).sum(axis=1)
    ok = below >= MIN_STEPS
    order = np.argsort(names)
    dist = np.abs(log_r - med).sum(axis=1)
    ranked = [i for i in order[np.argsort(dist[order], kind="stable")] if ok[i]]
    return dict(best=ranked[0], runner=ranked[1], ok=ok, below=below, quality=quality,
                log_r=log_r, med=med, dist=dist)


def trajectory(sets, T, i, stats):
    cal, te = sets["stoch_cal"], sets["stoch_test"]
    to_phys, scale = physical(stats, T)
    q, qa = quantiles(cal), abs_quantiles(cal)
    mu, sd, y = te["mean"][i], te["spread"][i], te["truth"][i]
    s_eps = sd + EPS
    half_scaled = {"MACE-Horizon": np.float32(q["horizon"]) * s_eps,
                   "MACE-Trajectory": np.float32(q["trajectory"])[None] * s_eps,
                   "Abs-Horizon": np.broadcast_to(np.float32(qa["horizon"]), y.shape),
                   "Abs-Trajectory": np.broadcast_to(np.float32(qa["trajectory"])[None], y.shape)}
    miss = {m: ~((y >= mu - h) & (y <= mu + h)) for m, h in half_scaled.items()}
    half = {m: h.astype(np.float64) * scale for m, h in half_scaled.items()}
    theta = te["control"][i]
    return dict(T=T, name=str(te["names"][i]), y=to_phys(y), mu=to_phys(mu), half=half, miss=miss,
                theta=theta if theta.ndim == 1 else theta[:, -1])


def band(ax, d, j, m):
    mu, h = d["mu"][:, j], d["half"][m][:, j]
    ax.fill_between(TIME, mu - h, mu + h, color=tint(m), lw=0)


def limits(d, j, methods):
    lo = min([d["y"][:, j].min()] + [(d["mu"][:, j] - d["half"][m][:, j]).min() for m in methods])
    hi = max([d["y"][:, j].max()] + [(d["mu"][:, j] + d["half"][m][:, j]).max() for m in methods])
    pad = 0.04 * (hi - lo)
    return lo - pad, hi + pad


def theta_panel(ax, theta):
    ax.plot(TIME[:len(theta)], theta, color="k", lw=0.8)
    ax.set_ylabel(r"$\theta$ (°)")
    style_axis(ax)


def main_figure(d, out):
    T = d["T"]
    with plt.rc_context(REPRESENTATIVE_RC):
        fig = plt.figure(figsize=(TEXT_WIDTH_IN, 6.4), layout="constrained")
        gs = fig.add_gridspec(len(KEY) + 1, 4, height_ratios=[0.6] + [1] * len(KEY))
        ax0 = fig.add_subplot(gs[0, :])
        theta_panel(ax0, d["theta"])
        ax0.set_xticks([0, 50, 100, 150, 200])
        for r, name in enumerate(KEY, start=1):
            j = T.index(name)
            ylim = limits(d, j, METHODS)
            for c, m in enumerate(METHODS):
                ax = fig.add_subplot(gs[r, c])
                band(ax, d, j, m)
                ax.plot(TIME, d["y"][:, j], **SIM)
                ax.plot(TIME, d["mu"][:, j], **MEAN)
                ax.set_ylim(*ylim)
                style_axis(ax)
                ax.set_xticks([0, 100, 200])
                if r == 1:
                    ax.set_title(m, color=COLORS[m], fontweight="bold")
                if c == 0:
                    ax.set_ylabel(LABEL[name])
                else:
                    ax.tick_params(labelleft=False)
                if r < len(KEY):
                    ax.tick_params(labelbottom=False)
                else:
                    ax.set_xlabel("Time (s)")
        handles = [plt.Line2D([], [], label="Simulator", **SIM), plt.Line2D([], [], label="Ensemble mean", **MEAN)]
        fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
        fig.canvas.draw()  # an extra draw before saving; the published PDF was written after one
        save(fig, out, "fig07_stochastic_representative")


def appendix_figure(d, out):
    T, methods = d["T"], ("Abs-Trajectory", "MACE-Trajectory")   # wider band underneath
    with plt.rc_context(REPRESENTATIVE_RC):
        fig, axes = plt.subplots(4, 4, figsize=(TEXT_WIDTH_IN, 6.6), sharex=True, layout="constrained")
        theta_panel(axes.flat[0], d["theta"])
        axes.flat[0].set_ylabel("")
        axes.flat[0].set_title(r"$\theta$ (°)")
        for ax, name in zip(axes.flat[1:], ORDER):
            j = T.index(name)
            for m in methods:
                band(ax, d, j, m)
            ax.plot(TIME, d["y"][:, j], **SIM)
            ax.plot(TIME, d["mu"][:, j], **MEAN)
            ax.set_ylim(*limits(d, j, methods))
            ax.set_title(LABEL[name])
            style_axis(ax)
        for ax in axes.flat:
            ax.set_xticks([0, 100, 200])
        for ax in axes[-1]:
            ax.set_xlabel("Time (s)")
        handles = [plt.Line2D([], [], label="Simulator", **SIM), plt.Line2D([], [], label="Ensemble mean", **MEAN)]
        handles += [matplotlib.patches.Patch(facecolor=tint(m), lw=0, label=m) for m in reversed(methods)]
        fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
        save(fig, out, "figD1_stochastic_representative_all15")


def spans(mask):
    k = np.where(mask)[0]
    runs = np.split(k, np.where(np.diff(k) > 1)[0] + 1) if len(k) else []
    return [[float(TIME[r[0]]), float(TIME[r[-1]])] for r in runs]


def main():
    sets, T = load_forecasts()
    stats, _ = read_scaler()
    s = select(sets, T)
    d = trajectory(sets, T, s["best"], stats)
    out = paths.output_dir("figures")
    main_figure(d, out)
    appendix_figure(d, out)

    # Values quoted with the figure.
    i, jx = s["best"], T.index("x_steam_out")
    dip = s["quality"][i] < 1.0
    first = np.argmax(dip)
    temps = [T.index(n) for n in TEMPERATURES]
    w = 2 * d["half"]["MACE-Trajectory"][:, jx].astype(np.float64)
    numbers = dict(
        rule=dict(min_steps_below_one=MIN_STEPS, outputs=list(KEY)),
        n_test=int(len(s["ok"])), n_eligible=int(s["ok"].sum()),
        chosen=d["name"], chosen_distance=float(s["dist"][i]),
        runner_up=str(sets["stoch_test"]["names"][s["runner"]]), runner_up_distance=float(s["dist"][s["runner"]]),
        chosen_width_ratio=dict(zip(KEY, np.exp(s["log_r"][i]).round(4).tolist())),
        median_width_ratio_all_test=dict(zip(KEY, np.exp(s["med"]).round(4).tolist())),
        drum_angle_max_deg=float(d["theta"].max()),
        quality_below_one_s=spans(dip), quality_steps_below_one=int(dip.sum()),
        steam_outlet_temperature_during_dip_K=[float(d["y"][dip, T.index("T_steam_out")].min()),
                                               float(d["y"][dip, T.index("T_steam_out")].max())],
        temperature_max_abs_error_K={T[j]: float(np.abs(d["y"][:, j] - d["mu"][:, j]).max()) for j in temps},
        quality_minimum=dict(ensemble_mean=float(d["mu"][:, jx].min()), simulator=float(d["y"][:, jx].min())),
        quality_mace_trajectory_width=dict(mean_before_dip=float(w[:first].mean()), mean_during_dip=float(w[dip].mean()),
                                           max_during_dip=float(w[dip].max()),
                                           ratio_mean_during_to_mean_before=float(w[dip].mean() / w[:first].mean())),
        misses={m: {n: int(d["miss"][m][:, T.index(n)].sum()) for n in ORDER if d["miss"][m][:, T.index(n)].any()}
                for m in METHODS})
    write_json(paths.output_dir("numbers") / "fig07.json", numbers)
    print("trajectory", d["name"], "of", numbers["n_eligible"], "eligible")


if __name__ == "__main__":
    main()
