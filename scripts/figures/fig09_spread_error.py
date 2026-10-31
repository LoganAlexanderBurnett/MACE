"""Fig. 9: spread, error, band width and coverage in ten spread groups (stochastic test set).

All forecast points (outputs, steps including step 0, and the 2,000 test trajectories, in scaled
space) are ranked by ensemble spread (stable sort) and split into ten groups of exactly equal count.
(a) mean absolute error against mean spread, with a dotted line of slope 1 through the median of
    the ten error-to-spread ratios;
(b) mean scaled width of MACE-Horizon and Abs-Horizon;
(c) pointwise coverage of the two Horizon bands within each group, with error bars of two sampling
    standard deviations.
The sampling spread of a group's coverage has two independent parts:
  test  trajectories are independent while points within a trajectory are not, so the standard
        error treats each trajectory as one cluster,
        SE^2 = K/(K-1) * sum_i (c_i - p n_i)^2 / N^2, with c_i and n_i the covered and total points
        of trajectory i in the group (a bootstrap over test trajectories is printed as a check);
  cal   the 1,000 calibration trajectories are resampled with replacement (200 draws), the
        Horizon quantiles recomputed, and the group coverage re-evaluated on the fixed test set.
The total is the root sum of squares. The group results are cached in outputs/cache/fig09_groups.json
(delete it to recompute; the calibration bootstrap takes about 1.5 min).
Writes: outputs/figures/fig09_spread_error_relationship.{pdf,png}, outputs/numbers/fig09.json.
Run: python scripts/figures/fig09_spread_error.py
"""
from __future__ import annotations

import json
import math

import matplotlib.pyplot as plt
import numpy as np

from mace_uq import paths
from mace_uq.conformal import ALPHA, EPS, abs_quantiles, quantiles
from mace_uq.io import load_forecasts, write_json
from mace_uq.metrics import spread_groups
from mace_uq.plotting import COLORS, MM, STYLE, TARGET, TEXT_WIDTH_MM, save

N_GROUPS = 10
LINES = {"MACE-Horizon": dict(marker="s", ls="-", lw=1.2), "Abs-Horizon": dict(marker="o", ls="--", lw=1.1)}


def by_group(g, w):
    return np.bincount(g.ravel(), weights=w.ravel(), minlength=N_GROUPS)


def cluster_counts(g, mask):
    """Per trajectory and group, (covered, total) counts, shape (K, G)."""
    K = g.shape[0]
    idx = (np.arange(K)[:, None, None] * N_GROUPS + g).ravel()
    n = np.bincount(idx, minlength=K * N_GROUPS).reshape(K, N_GROUPS)
    c = np.bincount(idx, weights=mask.ravel(), minlength=K * N_GROUPS).reshape(K, N_GROUPS)
    return c, n


def cluster_se(c, n):
    K = c.shape[0]
    p = c.sum(0) / n.sum(0)
    return np.sqrt(K / (K - 1) * ((c - p * n) ** 2).sum(0)) / n.sum(0)


def group_metrics(n_boot=200, seed=0):
    sets, _ = load_forecasts()
    cal, te = sets["stoch_cal"], sets["stoch_test"]
    y, mu, sd = te["truth"], te["mean"], te["spread"]
    g = spread_groups(sd, N_GROUPS)
    count = np.bincount(g.ravel(), minlength=N_GROUPS)
    err = np.abs(y - mu)
    s = sd + np.float32(EPS)
    out = dict(count=count.tolist(),
               spread=(by_group(g, sd.astype(np.float64)) / count).tolist(),
               error=(by_group(g, err.astype(np.float64)) / count).tolist())
    halves = {"MACE-Horizon": np.float32(quantiles(cal)["horizon"]) * s,
              "Abs-Horizon": np.broadcast_to(np.float32(abs_quantiles(cal)["horizon"]), y.shape)}
    for m, h in halves.items():
        mask = (y >= mu - h) & (y <= mu + h)
        c, n = cluster_counts(g, mask)
        rng = np.random.default_rng(seed)
        boot = []
        for _ in range(1000):
            k = rng.integers(0, c.shape[0], c.shape[0])
            boot.append(c[k].sum(0) / n[k].sum(0))
        out[m] = dict(width=(by_group(g, (2 * h).astype(np.float64)) / count).tolist(),
                      coverage=(c.sum(0) / n.sum(0)).tolist(),
                      se_test=cluster_se(c, n).tolist(),
                      se_test_boot=np.std(boot, axis=0, ddof=1).tolist())
    # Calibration resampling. The score comparison s_test <= q equals the bound comparison except
    # for float rounding at the band edge, which is negligible for a spread estimate.
    k = math.ceil((cal["truth"].shape[0] + 1) * (1 - ALPHA))
    cal_mace = (np.abs(cal["truth"] - cal["mean"]) / (cal["spread"] + np.float32(EPS))).reshape(len(cal["truth"]), -1)
    cal_abs = np.abs(cal["truth"] - cal["mean"]).reshape(len(cal["truth"]), -1)
    te_mace = (err / s).reshape(len(y), -1)
    te_abs = err.reshape(len(y), -1)
    gf = g.reshape(len(y), -1)
    rng = np.random.default_rng(seed + 1)
    draws = {"MACE-Horizon": [], "Abs-Horizon": []}
    for b in range(n_boot):
        idx = rng.integers(0, len(cal_mace), len(cal_mace))
        for m, cs, ts in (("MACE-Horizon", cal_mace, te_mace), ("Abs-Horizon", cal_abs, te_abs)):
            q = np.partition(cs[idx], k - 1, axis=0)[k - 1]
            draws[m].append(by_group(gf, (ts <= q)) / count)
        if (b + 1) % 50 == 0:
            print(f"calibration bootstrap {b + 1}/{n_boot}", flush=True)
    for m in draws:
        d = np.array(draws[m])
        out[m]["se_cal"] = d.std(axis=0, ddof=1).tolist()
        out[m]["cal_boot_mean"] = d.mean(axis=0).tolist()
        out[m]["se_total"] = np.hypot(out[m]["se_test"], out[m]["se_cal"]).tolist()
    return out


def cached():
    cache = paths.output_dir("cache") / "fig09_groups.json"
    if cache.exists():
        return json.loads(cache.read_text())
    r = group_metrics()
    cache.write_text(json.dumps(r, indent=1))
    return r


def methods(ax, x, r, key, err=None):
    for m in ("MACE-Horizon", "Abs-Horizon"):
        ax.plot(x, r[m][key], color=COLORS[m], ms=3.5, label=m, **LINES[m])
        if err:
            ax.errorbar(x, r[m][key], yerr=2 * np.array(r[m][err]), fmt="none", ecolor=COLORS[m],
                        elinewidth=.8, capsize=1.6, capthick=.8, zorder=1)


def main():
    r = cached()
    x, err = np.array(r["spread"]), np.array(r["error"])
    ratio = np.median(err / x)
    with plt.rc_context({**STYLE, "font.size": 8, "legend.fontsize": 7, "axes.titlesize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7}):
        fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_MM * MM, 60 * MM), layout="constrained")
        ax = axes[0]
        line = np.array([x.min() / 1.5, x.max() * 1.5])
        ax.plot(line, ratio * line, **TARGET)
        ax.plot(x, err, "o-", color="#424242", lw=1.2, ms=3.5)
        ax.set(xscale="log", yscale="log", ylabel="Mean absolute error (scaled)")
        ax.set_title("(a) Forecast error versus spread", loc="left")
        ax = axes[1]
        methods(ax, x, r, "width")
        ax.set(xscale="log", ylabel="Mean scaled width", ylim=(0, None))
        ax.set_title("(b) Allocated band width", loc="left")
        ax.legend(frameon=False, loc="upper left")
        ax = axes[2]
        methods(ax, x, r, "coverage", err="se_total")
        ax.axhline(.95, **TARGET)
        ax.set(xscale="log", ylabel="Pointwise coverage")
        ax.set_title("(c) Pointwise coverage", loc="left")
        for ax in axes:
            ax.grid(alpha=.14, which="major")
            ax.tick_params(length=2, pad=1.5)
            ax.tick_params(which="minor", length=1.2)
        fig.supxlabel("Mean ensemble spread (scaled)", fontsize=8)
        save(fig, paths.output_dir("figures"), "fig09_spread_error_relationship")
    M, A = r["MACE-Horizon"], r["Abs-Horizon"]
    write_json(paths.output_dir("numbers") / "fig09.json", dict(
        groups=r, error_to_spread_ratio_range=[float((err / x).min()), float((err / x).max())],
        reference_line_ratio=float(ratio),
        coverage_range={"MACE-Horizon": [min(M["coverage"]), max(M["coverage"])],
                        "Abs-Horizon": [min(A["coverage"]), max(A["coverage"])]},
        max_total_sd={"MACE-Horizon": max(M["se_total"]), "Abs-Horizon": max(A["se_total"])}))
    print("group  count     spread    MAE       W_MACE    W_Abs     cov_MACE  sd_tot  cov_Abs  sd_tot")
    for i in range(N_GROUPS):
        print(f"{i + 1:>5d} {r['count'][i]:>9d} {r['spread'][i]:9.2e} {r['error'][i]:9.2e} "
              f"{M['width'][i]:9.2e} {A['width'][i]:9.2e} {M['coverage'][i]:9.4f} {M['se_total'][i]:7.4f} "
              f"{A['coverage'][i]:8.4f} {A['se_total'][i]:7.4f}")
    print("test-trajectory bootstrap sd, MACE:", np.round(M["se_test_boot"], 4))
    print("test-trajectory bootstrap sd, Abs: ", np.round(A["se_test_boot"], 4))


if __name__ == "__main__":
    main()
