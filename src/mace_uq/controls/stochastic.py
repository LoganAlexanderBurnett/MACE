"""Stochastic control-drum trajectories from a Matérn-5/2 Gaussian process on drum velocity.

The drum velocity v(t) is a zero-mean Gaussian process. The angle is its integral,
theta = theta0 + B v, so the angle is Gaussian as well. The velocity sill is solved
so that the angle standard deviation at the final time equals a target value.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass

import numpy as np
from scipy.io import savemat


def matern52_corr(h, ell):
    """Matérn ν=5/2 correlation ρ(h); ρ(0)=1."""
    h = np.asarray(h, dtype=float)
    r = np.sqrt(5.0) * np.abs(h) / ell
    return (1.0 + r + (r**2) / 3.0) * np.exp(-r)


def _corr(kernel: str):
    if kernel != "matern52":
        raise ValueError("kernel must be 'matern52'")
    return matern52_corr


def _A_of_ell(kernel: str, delta_t: float, N: int, ell: float) -> float:
    """A(ell) of the final-node angle variance on a uniform grid of N nodes (M = N - 1 velocities)."""
    if N < 2:
        raise ValueError("N must be >= 2")
    if delta_t <= 0:
        raise ValueError("delta_t must be > 0")
    if ell <= 0:
        raise ValueError("ell must be > 0")

    corr = _corr(kernel)
    M = N - 1
    k = np.arange(1, M, dtype=float)
    rho = corr(k * delta_t, ell)

    A = M * 1.0 + 2.0 * np.sum((M - k) * rho)
    return float(A)


def sill_for_sigma_theta_target(
    kernel: str,
    delta_t: float,
    N: int,
    ell: float,
    sigma_theta_target: float,
    nugget: float = 0.0,
) -> float:
    """Velocity sill that gives the target angle standard deviation at the final node."""
    if N < 2:
        raise ValueError("N must be >= 2")
    if delta_t <= 0:
        raise ValueError("delta_t must be > 0")
    if ell <= 0:
        raise ValueError("ell must be > 0")
    if sigma_theta_target <= 0:
        raise ValueError("sigma_theta_target must be > 0")
    if nugget < 0:
        raise ValueError("nugget must be >= 0")

    M = N - 1
    A = _A_of_ell(kernel, delta_t, N, ell)
    var = sigma_theta_target**2
    sill = ((var / (delta_t**2)) - nugget * M) / A
    if sill < 0:
        raise ValueError("Computed sill must be >= 0 for the target sigma.")
    return sill


@dataclass
class DrumProfile:
    t: np.ndarray
    theta_deg: np.ndarray
    v_deg_s: np.ndarray
    a_deg_s2: np.ndarray

    @staticmethod
    def _as_1d(arr: np.ndarray, name: str) -> np.ndarray:
        a = np.asarray(arr).squeeze()
        if a.ndim != 1:
            raise ValueError(f"{name} must be 1D after squeeze; got shape {a.shape}")
        return a.astype(float, copy=False)

    @classmethod
    def _require_len(cls, arr: np.ndarray, n: int, name: str) -> np.ndarray:
        a = cls._as_1d(arr, name)
        if a.size != n:
            raise ValueError(f"{name} must have length {n}, got {a.size}")
        return a

    @classmethod
    def _pad_short(cls, arr: np.ndarray, n: int, name: str, fill: float = np.nan) -> np.ndarray:
        a = cls._as_1d(arr, name)
        if a.size > n:
            raise ValueError(f"{name} length {a.size} exceeds t length {n}")
        if a.size == n:
            return a
        out = np.full(n, fill, dtype=float)
        out[: a.size] = a
        return out

    def _columns(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t = self._require_len(self.t, len(self.t), "t")
        N = t.size
        theta = self._require_len(self.theta_deg, N, "theta_deg")
        v = self._pad_short(self.v_deg_s, N, "v_deg_s", fill=np.nan)
        a = self._pad_short(self.a_deg_s2, N, "a_deg_s2", fill=np.nan)
        return t, theta, v, a

    def save_csv(self, path, missing: str = "nan") -> None:
        """N-row CSV (N = len(t)); v and a are padded with NaN if shorter.

        With missing="blank", NaN values are written as empty cells.
        """
        if missing not in {"nan", "blank"}:
            raise ValueError("missing must be 'nan' or 'blank'")
        t, theta, v, a = self._columns()
        header = ["Time(s)", "Drum_Angle(deg)", "Drum_Velocity(deg/s)", "Drum_Acceleration(deg/s^2)"]

        def cell(x: float):
            if missing == "blank" and (x is None or math.isnan(float(x))):
                return ""
            return float(x)

        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            for i in range(t.size):
                w.writerow([cell(t[i]), cell(theta[i]), cell(v[i]), cell(a[i])])

    def save_mat(self, path) -> None:
        """MAT file (v4) with the N×4 table [t, theta, v, a] in 'profile', read by the Modelica model."""
        table = np.column_stack(self._columns())
        savemat(path, {"profile": table}, format="4")


class DrumProfileGenerator:
    """Zero-mean Matérn GP on interval velocity, integrated to the drum angle.

    The N-1 interval velocities live on [t[i], t[i+1]). The first is conditioned
    to zero, so every trajectory starts at rest. The angle is theta0 + B v. For
    output, v and a are padded to length N with a trailing NaN.
    """

    def __init__(
        self,
        kernel: str = "matern52",
        ell: float = 5.0,
        sill_v_deg2_s2: float = 0.1,
        nugget_v_deg2_s2: float = 0.0,
        jitter_frac: float = 1e-10,
        cond_jitter: float = 1e-10,
    ):
        self.kernel = kernel
        self.ell = float(ell)
        self.sill_v = float(sill_v_deg2_s2)
        self.nugget_v = float(nugget_v_deg2_s2)
        self.jitter_frac = float(jitter_frac)
        self.cond_jitter = float(cond_jitter)

        self._cache_key = None
        self._cache = None

    @staticmethod
    def _theta_within_bounds(theta: np.ndarray, min_deg: float = 0.0, max_deg: float = 180.0) -> bool:
        theta = np.asarray(theta, float)
        return bool(np.all((theta >= min_deg) & (theta <= max_deg)))

    def _rho(self, dt):
        return _corr(self.kernel)(dt, self.ell)

    def build_velocity_cov(self, t: np.ndarray) -> np.ndarray:
        """K_v(i,j) = sill_v ρ(|t_i - t_j|) + nugget_v δ_ij + jitter, in (deg/s)^2."""
        t = np.asarray(t, dtype=float)
        dt = np.abs(t[:, None] - t[None, :])
        rho = self._rho(dt)

        Kv = self.sill_v * rho + self.nugget_v * np.eye(len(t))
        Kv += (self.sill_v + self.nugget_v) * self.jitter_frac * np.eye(len(t))
        return Kv

    @staticmethod
    def build_integration_matrix(t: np.ndarray) -> np.ndarray:
        """B of shape (N, N-1) with theta[i] = theta0 + sum_{j<i} v[j] dt[j] (left-endpoint Euler)."""
        t = np.asarray(t, float)
        N = len(t)
        dt = np.diff(t)
        M = N - 1

        B = np.zeros((N, M), dtype=float)
        for i in range(1, N):
            B[i, :i] = dt[:i]
        return B

    def _get_theta_gaussian_mats(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(Kv, B, Sigma_theta) for the grid t, cached."""
        t = np.asarray(t, float)
        key = (len(t), float(t[0]), float(t[-1]), float(np.mean(np.diff(t))))
        if self._cache_key == key and self._cache is not None:
            return self._cache

        Kv = self.build_velocity_cov(t[:-1])
        B = self.build_integration_matrix(t)
        Sigma_theta = B @ Kv @ B.T

        diag_scale = np.mean(np.diag(Sigma_theta)) if Sigma_theta.size else 1.0
        Sigma_theta += max(diag_scale, 1.0) * self.jitter_frac * np.eye(len(t))
        Sigma_theta = 0.5 * (Sigma_theta + Sigma_theta.T)

        self._cache_key = key
        self._cache = (Kv, B, Sigma_theta)
        return Kv, B, Sigma_theta

    @staticmethod
    def accel_intervals_from_v(t: np.ndarray, v_intervals: np.ndarray) -> np.ndarray:
        """Interval accelerations from interval velocities.

        Forward differences, with a backward difference at the last interval.
        """
        t = np.asarray(t, float)
        v = np.asarray(v_intervals, float)
        if t.ndim != 1 or v.ndim != 1:
            raise ValueError("t and v_intervals must be 1D")
        if t.size < 2:
            raise ValueError("t must have at least 2 points")

        dt = np.diff(t)
        M = t.size - 1
        if v.size != M:
            raise ValueError(f"v_intervals must have length N-1={M}; got {v.size}")
        if np.any(dt <= 0):
            raise ValueError("t must be strictly increasing")

        a = np.empty_like(v)
        if M == 1:
            a[0] = 0.0
            return a

        a[:-1] = np.diff(v) / dt[:-1]
        a[-1] = (v[-1] - v[-2]) / dt[-2]
        return a

    def sample_v_conditioned_v0(self, Kv: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Sample v ~ N(0, Kv) conditioned on v[0] = 0, via v - (K[:,0] / K[0,0]) v[0]."""
        Kv = np.asarray(Kv, float)
        if Kv.ndim != 2 or Kv.shape[0] != Kv.shape[1]:
            raise ValueError(f"Kv must be square; got shape {Kv.shape}")
        N = Kv.shape[0]
        v = rng.multivariate_normal(mean=np.zeros(N), cov=Kv)
        denom = float(Kv[0, 0]) + float(self.cond_jitter)
        if denom == 0.0:
            raise ValueError("Kv[0,0] + cond_jitter is zero; cannot condition on v[0]=0")
        v_cond = v - (Kv[:, 0] / denom) * v[0]
        v_cond[0] = 0.0
        return v_cond

    def sample_velocity_and_theta_conditioned_v0(
        self, t: np.ndarray, theta0: float, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample (v_intervals, theta) with v_intervals[0] == 0."""
        Kv, B, _ = self._get_theta_gaussian_mats(t)
        v_int = self.sample_v_conditioned_v0(Kv, rng)
        if v_int.size != t.size - 1:
            raise RuntimeError(f"Expected interval velocity length N-1={t.size-1}, got {v_int.size}")
        if v_int.size > 0 and v_int[0] != 0.0:
            raise RuntimeError(f"Conditioning failed: v_int[0]={v_int[0]}")
        theta = theta0 + B @ v_int
        return v_int, theta

    def generate(
        self,
        t_grid: np.ndarray,
        n_realizations: int,
        baseline_angle_deg: float = 45.0,
        seed: int | None = None,
    ) -> list[DrumProfile]:
        """Draw n_realizations trajectories; draws with an angle outside [0, 180] deg are rejected."""
        t = np.asarray(t_grid, float)
        rng = np.random.default_rng(seed)

        profiles: list[DrumProfile] = []
        attempts = 0
        max_attempts = max(100, 100 * n_realizations)
        while len(profiles) < n_realizations:
            v_int, theta = self.sample_velocity_and_theta_conditioned_v0(t, baseline_angle_deg, rng)
            attempts += 1
            if not self._theta_within_bounds(theta):
                if attempts >= max_attempts:
                    raise RuntimeError("Failed to generate a bounded profile within the attempt limit.")
                continue

            a_int = self.accel_intervals_from_v(t, v_int)
            v_nodes = np.concatenate([v_int, [np.nan]])
            a_nodes = np.concatenate([a_int, [np.nan]])

            profiles.append(DrumProfile(t=t, theta_deg=theta, v_deg_s=v_nodes, a_deg_s2=a_nodes))
            print(f"Profiles generated: [{len(profiles)}/{n_realizations}]")
        return profiles

    def solve_params_for_sigma_theta(
        self,
        t_grid: np.ndarray,
        sigma_theta_target: float,
        ell: float,
        nugget: float = 0.0,
        *,
        update_instance: bool = False,
    ) -> tuple[float, float, float]:
        """(ell, sill, nugget) that match sigma_theta_target at the final node; optionally set them."""
        t_grid = np.asarray(t_grid, float)
        if t_grid.size < 2:
            raise ValueError("t_grid must have at least 2 points")

        delta_t = float(np.mean(np.diff(t_grid)))
        N = t_grid.size
        sill = sill_for_sigma_theta_target(
            kernel=self.kernel,
            delta_t=delta_t,
            N=N,
            ell=ell,
            sigma_theta_target=sigma_theta_target,
            nugget=nugget,
        )
        if update_instance:
            self.ell = float(ell)
            self.sill_v = float(sill)
            self.nugget_v = float(nugget)
        return ell, sill, nugget
