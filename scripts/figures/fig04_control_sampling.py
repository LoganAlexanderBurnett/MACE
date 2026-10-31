"""Fig. 4: construction of the stochastic control trajectories.

(a) Matérn-5/2 velocity correlation for three length scales, (b) the interval velocities and
(c) the integrated drum angles of the first eight stored controls of batch 3. The velocity
covariance and its scaling to the 2.5 degree terminal standard deviation come from the same
generator that produced the controls (configs/sampling.json).
Reads: variography_profiles/batch_0003/drum_profile_*.csv (first 8).
Writes: outputs/figures/fig04_control_trajectory_sampling.{pdf,png}, outputs/numbers/fig04.json.
Run: python scripts/figures/fig04_control_sampling.py
"""
from __future__ import annotations

import csv
import json

import matplotlib.pyplot as plt
import numpy as np

from mace_uq import paths
from mace_uq.controls.stochastic import DrumProfileGenerator
from mace_uq.io import write_json
from mace_uq.plotting import MM, STYLE, panel, save


def read_columns(path, names):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [s.strip() for s in (reader.fieldnames or [])]
        rows = [[float(row[n]) if row[n].strip() else np.nan for n in names] for row in reader]
    return np.asarray(rows, dtype=np.float64)


def covariance(s):
    """Velocity covariance on the control grid and the terminal angle SD with and without conditioning."""
    time = np.linspace(0, s["duration_seconds"], s["intervals"] + 1)
    gen = DrumProfileGenerator(kernel=s["kernel"], ell=s["ell_seconds"], nugget_v_deg2_s2=s["nugget_velocity"],
                               jitter_frac=s["jitter_fraction"], cond_jitter=s["conditioning_jitter"])
    gen.solve_params_for_sigma_theta(time, s["design_terminal_sd_degrees"], ell=s["ell_seconds"],
                                     nugget=s["nugget_velocity"], update_instance=True)
    cov = gen.build_velocity_cov(time[:-1])
    dt = time[1] - time[0]
    unconditioned = np.r_[0., np.cumsum(np.cumsum(cov, axis=0), axis=1).diagonal()] * dt**2
    # The generator removes the first velocity by conditioning, v - a v[0], then sets v[0] = 0.
    tail = cov[1:, 1:]
    sums = np.cumsum(np.cumsum(tail, axis=0), axis=1).diagonal()
    cross = np.cumsum(cov[1:, 0])
    a = cross / (cov[0, 0] + gen.cond_jitter)
    conditioned = np.r_[0., 0., sums - 2*a*cross + a*a*cov[0, 0]] * dt**2
    return time, np.sqrt(unconditioned), np.sqrt(np.maximum(conditioned, 0))


def main():
    s = json.loads((paths.CONFIGS / "sampling.json").read_text(encoding="utf-8"))
    time, uncond, cond = covariance(s)
    files = sorted(paths.data(s["profiles_dir"]).glob("drum_profile_*.csv"))[:s["count"]]
    if len(files) < s["count"]:
        raise FileNotFoundError(f"Fewer than {s['count']} control files in {s['profiles_dir']}")
    samples = []
    for file in files:
        a = read_columns(file, ("Time(s)", "Drum_Angle(deg)", "Drum_Velocity(deg/s)"))
        if not np.array_equal(a[:, 0], time) or a[0, 2] != 0 or a[0, 1] != s["baseline_degrees"]:
            raise ValueError(f"{file.name}: unexpected time grid or initial state")
        samples.append((file.stem, a[:, 0], a[:, 1], a[:-1, 2]))
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(178*MM, 125*MM), layout="constrained")
        grid = fig.add_gridspec(2, 2)
        ax_corr = fig.add_subplot(grid[0, 0])
        ax_velocity = fig.add_subplot(grid[0, 1])
        ax_angle = fig.add_subplot(grid[1, :])
        lag = np.linspace(0, 60, 601)
        for ell, color, style in [(5, ".55", "--"), (10, "black", "-"), (20, ".35", ":")]:
            r = np.sqrt(5)*lag/ell
            ax_corr.plot(lag, (1+r+r*r/3)*np.exp(-r), color=color, ls=style, label=rf"$\ell={ell}$ s")
        ax_corr.set(xlim=(0, 60), ylim=(0, 1.03), xlabel="Lag (s)", ylabel="Velocity correlation")
        ax_corr.legend(frameon=False)
        colors = plt.get_cmap("tab10").colors
        for i, (name, t, angle, velocity) in enumerate(samples):
            ax_velocity.plot(t[:-1], velocity, lw=.65, color=colors[i % 10])
            ax_angle.plot(t, angle, lw=.65, color=colors[i % 10])
        vmax = max(float(np.max(np.abs(v))) for _, _, _, v in samples)
        ax_velocity.set(xlim=(0, 200), ylim=(-max(vmax*1.1, .001), max(vmax*1.1, .001)),
                        xlabel="Time (s)", ylabel="Velocity (degree/s)")
        ax_velocity.axhline(0, color=".6", lw=.5)
        ax_angle.set(xlim=(0, 200), xlabel="Time (s)", ylabel="Control angle (degree)")
        ax_angle.axhline(s["baseline_degrees"], color=".6", ls="--", lw=.6)
        titles = ("Velocity correlation", "Sampled velocity trajectories", "Integrated Control Trajectories")
        for ax, letter, title in zip((ax_corr, ax_velocity, ax_angle), "abc", titles):
            panel(ax, letter, title)
        save(fig, paths.output_dir("figures"), "fig04_control_trajectory_sampling")
    write_json(paths.output_dir("numbers") / "fig04.json",
               dict(controls=[x[0] for x in samples], settings=s,
                    terminal_angle_sd_conditioned_deg=float(cond[-1]),
                    terminal_angle_sd_unconditioned_deg=float(uncond[-1])))


if __name__ == "__main__":
    main()
