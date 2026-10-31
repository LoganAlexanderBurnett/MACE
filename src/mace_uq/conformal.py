"""Split conformal prediction bands for recursive ensemble forecasts.

All arithmetic is in scaled space and float32, as in the paper: the score of MACE is
|y - mu| / (sigma + eps) with a common floor eps = 1e-3, the score of the absolute-error
baseline (Abs) is |y - mu|, and the quantile is the k-th smallest calibration score with
k = ceil((N + 1)(1 - alpha)), without interpolation. Coverage uses inclusive bounds.

Three coverage events, each with its own quantile:
  Horizon     one quantile per step and output (pointwise coverage),
  Trajectory  one quantile per output over the maximum score in time (whole-trajectory coverage),
  Joint       one quantile over the maximum score in time and over outputs (joint coverage).
Arrays have shape (N trajectories, H steps, J outputs).
"""
from __future__ import annotations

import math

import numpy as np

EPS = np.float32(1e-3)
ALPHA = 0.05
METHODS = ("Abs-Horizon", "MACE-Horizon", "Abs-Trajectory", "MACE-Trajectory", "Abs-Joint", "MACE-Joint")


def rank(n, alpha=ALPHA):
    """Order statistic k = ceil((n + 1)(1 - alpha)) of n calibration scores."""
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        raise ValueError("Calibration set too small for a finite conformal quantile")
    return k


def order_stat(values, alpha=ALPHA):
    """k-th smallest along axis 0."""
    return np.sort(values, axis=0)[rank(values.shape[0], alpha) - 1]


def scores(d, eps=EPS):
    """Pointwise MACE scores |y - mu| / (sigma + eps)."""
    return np.abs(d["truth"] - d["mean"]) / (d["spread"] + np.float32(eps))


def quantiles(d, eps=EPS, alpha=ALPHA):
    """MACE quantiles: Horizon (H, J), Trajectory (J,), Joint (scalar)."""
    s = scores(d, eps)
    return dict(horizon=order_stat(s, alpha), trajectory=order_stat(s.max(axis=1), alpha),
                joint=order_stat(s.max(axis=(1, 2)), alpha))


def abs_quantiles(d, alpha=ALPHA):
    """Absolute-error quantiles: Horizon (H, J), Trajectory (J,), Joint (scalar)."""
    s = np.abs(d["truth"] - d["mean"])
    return dict(horizon=order_stat(s, alpha), trajectory=order_stat(s.max(axis=1), alpha),
                joint=order_stat(s.max(axis=(1, 2)), alpha))


def covered(d, q, eps=EPS):
    """Coverage mask (N, H, J) of the MACE band with quantile q (broadcastable to (H, J))."""
    half = np.float32(q) * (d["spread"] + np.float32(eps))
    return (d["truth"] >= d["mean"] - half) & (d["truth"] <= d["mean"] + half)


def abs_covered(d, q):
    q = np.float32(q)
    return (d["truth"] >= d["mean"] - q) & (d["truth"] <= d["mean"] + q)


def half_widths(cal, test, eps=EPS, alpha=ALPHA):
    """Half-widths (N, H, J) on the test set of all six methods, calibrated on `cal`."""
    q, qa = quantiles(cal, eps, alpha), abs_quantiles(cal, alpha)
    s = test["spread"] + np.float32(eps)
    shape = test["truth"].shape
    out = {}
    for event in ("horizon", "trajectory", "joint"):
        name = event.capitalize()
        out[f"Abs-{name}"] = np.broadcast_to(np.float32(qa[event]), shape)
        out[f"MACE-{name}"] = np.float32(q[event]) * s
    return out


def evaluate(test, half, alpha=ALPHA):
    """Coverage mask, full width and pointwise interval score of a band mean +/- half.

    Bounds and coverage are float32; width and interval score are computed in float64
    from the float32 bounds: W + (2/alpha)(L - y)+ + (2/alpha)(y - U)+.
    """
    lower, upper = test["mean"] - half, test["mean"] + half
    truth = test["truth"]
    mask = (lower <= truth) & (truth <= upper)
    lo, hi, y = lower.astype(np.float64), upper.astype(np.float64), truth.astype(np.float64)
    width = hi - lo
    score = width + (2 / alpha) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    return dict(mask=mask, width=width, score=score)


def event_coverage(mask, event):
    """Per-output coverage for the event a band targets (Joint: one value)."""
    if event == "horizon":
        return mask.mean(axis=(0, 1))
    if event == "trajectory":
        return mask.all(axis=1).mean(axis=0)
    return float(mask.all(axis=(1, 2)).mean())
