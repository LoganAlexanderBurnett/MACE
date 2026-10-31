"""Prespecified, independently sampled B/C/D/F finite-speed drum maneuvers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

FAMILIES = ("B", "C", "D", "F")
PHASES = ("all", "motion", "early_settling", "late_hold", "initial_hold")
TIME = np.round(np.linspace(0., 200., 501), 8)
RECIPE = "BCDF-independent-parameter-draws-v1"


def grid(value):
    return round(round(float(value)/.4)*.4, 8)


def draw_commands(family, rng):
    """Study choices around the previously proposed cases; no outcome selection."""
    u = rng.uniform
    if family == "B":
        requested = [(u(24, 56), 45+u(1, 3), u(.05, .15))]
    elif family == "C":
        levels = 45+np.cumsum(u(.5, 1.25, 3))
        requested = list(zip([u(24, 36), u(74, 86), u(130, 142)], levels, u(.08, .16, 3)))
    elif family == "D":
        level = 45+u(2, 3)
        requested = [(u(20, 32), level, (level-45)/u(40, 60)),
                     (u(116, 124), 45., (level-45)/u(40, 60))]
    elif family == "F":
        requested = list(zip([u(32, 48), u(84, 100), u(140, 152)],
                             [45+u(.25, .75), 45-u(.25, .75), 45.], u(.04, .12, 3)))
    else:
        raise ValueError(f"Unknown family: {family}")
    moves, previous, last_end = [], 45., 0.
    for start, target, rate in requested:
        start, target = grid(start), round(float(target), 6)
        duration = max(.4, grid(abs(target-previous)/rate))
        end = grid(start+duration)
        speed = (target-previous)/(end-start)
        if start < last_end or end > 200 or not .02 <= abs(speed) <= .3:
            raise ValueError("Recipe produced an overlapping or out-of-bounds maneuver")
        moves.append(dict(start_s=start, end_s=end, from_deg=previous,
                          to_deg=target, speed_deg_s=speed))
        previous, last_end = target, end
    return moves


def control(moves, time=TIME):
    t = np.asarray(time, dtype=np.float64)
    angle, velocity = np.full(t.shape, 45.), np.zeros(t.shape)
    for m in moves:
        active = t >= m["start_s"]
        angle[active] = m["from_deg"]+m["speed_deg_s"]*np.clip(
            t[active]-m["start_s"], 0, m["end_s"]-m["start_s"])
        angle[t >= m["end_s"]] = m["to_deg"]
        velocity[(t >= m["start_s"]) & (t < m["end_s"])] = m["speed_deg_s"]
    return angle, velocity


def phase_masks(moves, *, settling_seconds=20., time=TIME):
    """Left-closed/right-open motion/settling; new motion overrides settling."""
    t = np.asarray(time)
    motion, settling = np.zeros(t.shape, bool), np.zeros(t.shape, bool)
    for m in moves:
        motion |= (t >= m["start_s"]) & (t < m["end_s"])
        settling |= (t >= m["end_s"]) & (t < m["end_s"]+settling_seconds)
    settling &= ~motion
    initial = t < moves[0]["start_s"]
    late = ~(motion | settling | initial)
    return dict(all=np.ones(t.shape, bool), motion=motion, early_settling=settling,
                late_hold=late, initial_hold=initial)


def steps_since_change(theta, dt=.4, threshold=1e-3):
    """Steps since the last change in drum velocity at each grid point, -1 before the first change.

    A change is a jump of more than `threshold` deg/s between consecutive interval velocities,
    which marks the corners of the piecewise-linear maneuvers. theta has shape (N, steps).
    """
    v = np.diff(theta, axis=1) / dt
    change = np.zeros_like(theta, bool)
    change[:, 1:-1] = np.abs(np.diff(v, axis=1)) > threshold
    since = np.full(theta.shape, -1)
    for i in range(theta.shape[0]):
        last = -1
        for t in range(theta.shape[1]):
            if change[i, t]:
                last = t
            since[i, t] = t - last if last >= 0 else -1
    return since


def mat_table(moves):
    """Exact piecewise-linear position; repeated knots encode velocity jumps.

    Acceleration is zero on open segments; corner impulses are not modeled.
    The plant model reads the angle column, not the acceleration column.
    """
    rows = [[0., 45., 0., 0.]]
    for m in moves:
        rows.extend([[m["start_s"], m["from_deg"], 0., 0.],
                     [m["start_s"], m["from_deg"], m["speed_deg_s"], 0.],
                     [m["end_s"], m["to_deg"], m["speed_deg_s"], 0.],
                     [m["end_s"], m["to_deg"], 0., 0.]])
    rows.append([200., moves[-1]["to_deg"], 0., 0.])
    return np.asarray(rows, dtype=np.float64)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_identity(profiles):
    return hashlib.sha256(json.dumps(profiles, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def generate(out: Path, *, calibration_count, test_count, seed, settling_seconds):
    """Draw the calibration and test maneuvers and write one MAT control table per trajectory.

    MAT paths in the manifest are relative to `out`.
    """
    from scipy.io import savemat
    out = Path(out)
    if (out/"operational_manifest.json").exists():
        raise FileExistsError(f"Choose a new output folder: {out}")
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 1
           for n in (calibration_count, test_count)):
        raise ValueError("Operational counts must be positive integers")
    start_index = 10001
    if calibration_count+test_count > 100000-start_index:
        raise ValueError("Operational profile IDs must stay within five digits")
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    profiles, seen, index = [], set(), start_index
    for split, count, rng in zip(("cal", "test"), (calibration_count, test_count), rngs):
        folder = out/"profiles"/split
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            family = str(rng.choice(FAMILIES))
            moves = draw_commands(family, rng)
            key = json.dumps(moves, sort_keys=True)
            if key in seen:
                raise ValueError("Duplicate operational profile; change the prespecified seed")
            seen.add(key)
            stem = f"drum_profile_{index:05d}"
            index += 1
            path = folder/(stem+".mat")
            savemat(path, {"profile": mat_table(moves)}, format="4")
            profiles.append(dict(id="results_"+stem, split=split, family=family, moves=moves,
                                 mat_path=path.relative_to(out).as_posix(), mat_sha256=sha256(path)))
    manifest = dict(recipe=RECIPE, seed=seed, time_domain_seconds=[0, 200],
                    baseline_angle_degrees=45, settling_seconds=settling_seconds,
                    family_sampling="Independent uniform draws from B/C/D/F in both splits; no fixed quotas or outcome selection",
                    profile_count=dict(cal=calibration_count, test=test_count), profiles=profiles,
                    identity=manifest_identity(profiles),
                    phase_definition="Motion [start,end); settling [end,end+window) excluding motion; initial hold before first move; late hold is the remaining post-move time.",
                    actuation="Piecewise constant velocity; ideal instantaneous velocity changes, no finite acceleration limit. MAT acceleration column is zero between corners; corner impulses are not represented.")
    (out/"operational_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_manifest(out: Path, *, check_files=True):
    """Read a generated manifest and check its identity and, optionally, its MAT files."""
    out = Path(out)
    m = json.loads((out/"operational_manifest.json").read_text(encoding="utf-8"))
    if m["recipe"] != RECIPE or m["identity"] != manifest_identity(m["profiles"]):
        raise ValueError("Operational manifest identity/recipe mismatch")
    if check_files:
        for p in m["profiles"]:
            if sha256(out/p["mat_path"]) != p["mat_sha256"]:
                raise ValueError(f"Operational MAT changed: {p['id']}")
    return m
