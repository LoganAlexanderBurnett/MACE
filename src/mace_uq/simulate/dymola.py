"""Run the Modelica plant model in Dymola on a folder of control-trajectory MAT files.

Each drum_profile_NNNNN.mat is simulated from 0 s to its last time with Dassl at
tolerance 1e-4, and the outputs are written to results_drum_profile_NNNNN.csv/.mat
on a uniform grid (0.4 s). The Dymola Python interface is imported only when a
session is started, so this module imports without Dymola.
"""
from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass
from pathlib import Path
from time import sleep, time

import numpy as np
from scipy.io import loadmat, savemat

from mace_uq import paths


@dataclass(frozen=True)
class BatchConfig:
    profiles_dir: str
    out_dir: str
    package_mo: str = str(paths.MODELICA_PACKAGE)
    model_name: str = "MicroreactorPK.Experiments.RunOneProfile"
    summary_csv: str = "batch_summary.csv"

    table_name: str = "profile"
    angle_col: int = 2
    vel_col: int = 3
    acc_col: int = 4

    output_interval: float = 0.4
    method: str = "Dassl"
    tolerance: float = 1e-4
    skip_existing: bool = True
    keep_last_duplicate_time: bool = True
    logs_dir: str = "logs"

    # Must match the outputs of RunOneProfile.
    vars_to_pull: tuple[str, ...] = (
        "t", "drumAngleDeg", "drumVelDeg_s", "drumAccDeg_s2",
        "TN2", "dTN2", "Tm", "dTm", "Thp", "dThp", "Tf", "dTf",
        "c[1]", "c[2]", "c[3]", "c[4]", "c[5]", "c[6]",
        "P_MW", "n", "dn", "rho_dollars",
        "rho_drums_dollars", "rho_fuel_dollars", "rho_moderator_dollars",
        "Tsg", "T_steam_out", "x_steam_out",
    )


SUMMARY_COLUMNS = ("profile_mat", "result_csv_out", "result_mat_out", "status", "stop_time_s", "matread_s",
                   "simulate_s", "extract_s", "write_s", "total_run_s", "result_base")


def to_dymola_path(p: Path | str) -> str:
    return Path(p).as_posix()


class DymolaBatchRunner:
    def __init__(self, config: BatchConfig):
        self.cfg = config
        self.package_abs = Path(self.cfg.package_mo).resolve()
        self.profiles_dir_abs = Path(self.cfg.profiles_dir).resolve()
        self.out_dir_abs = Path(self.cfg.out_dir).resolve()
        self.logs_abs = self.out_dir_abs / self.cfg.logs_dir
        self.summary_csv = self.out_dir_abs / self.cfg.summary_csv

        self.dymola = None
        self._vars_verified = False

        self._t_startup = None
        self._t_openmodel = None
        self._t_total_wall = None
        self._sim_times = []
        self._extract_times = []
        self._write_times = []
        self._matread_times = []

    @staticmethod
    def _profile_index_from_name(profile_path: Path) -> int | None:
        m = re.search(r"drum_profile_(\d{5})", profile_path.stem)
        return int(m.group(1)) if m else None

    @staticmethod
    def results_csv_name(profile_path: Path) -> str:
        return f"results_{profile_path.stem}.csv"

    def _cleanup_out_dir(self) -> None:
        """Remove Dymola's working files (dymosim, dsin, dslog, ...) and keep .csv, .mat and .log."""
        allowed = {".csv", ".mat", ".log"}
        for entry in self.out_dir_abs.iterdir():
            if entry.is_dir():
                continue
            if entry.suffix.lower() not in allowed:
                entry.unlink()

    def infer_stop_time(self, profile_mat_path: Path) -> tuple[float, float]:
        t0 = time()
        m = loadmat(str(profile_mat_path))
        tbl = np.asarray(m[self.cfg.table_name], dtype=float)
        stop_time = float(tbl[-1, 0])
        return stop_time, (time() - t0)

    @staticmethod
    def _dedupe_time_keep_last(cols: list[np.ndarray]) -> list[np.ndarray]:
        t = cols[0]
        mask = np.ones_like(t, dtype=bool)
        mask[:-1] = (t[:-1] != t[1:])
        return [col[mask] for col in cols]

    @staticmethod
    def _resample_to_uniform_grid(cols: list[np.ndarray], output_interval: float, stop_time: float) -> list[np.ndarray]:
        t_raw = np.asarray(cols[0], dtype=float)
        if t_raw.size < 2:
            return cols

        start_time = float(t_raw[0])
        stop_time = float(stop_time)
        dt = float(output_interval)

        t_uniform = np.arange(start_time, stop_time + 0.5 * dt, dt, dtype=float)
        if t_uniform.size == 0:
            t_uniform = np.array([start_time], dtype=float)
        if t_uniform[-1] < stop_time:
            t_uniform = np.append(t_uniform, stop_time)

        out = [t_uniform]
        for series in cols[1:]:
            y = np.asarray(series, dtype=float)
            out.append(np.interp(t_uniform, t_raw, y))
        return out

    def start(self):
        from dymola.dymola_interface import DymolaInterface

        self.out_dir_abs.mkdir(parents=True, exist_ok=True)
        self.logs_abs.mkdir(parents=True, exist_ok=True)

        print("Starting Dymola instance...")
        t0 = time()
        self.dymola = DymolaInterface()
        self._t_startup = time() - t0

        t1 = time()
        self.dymola.openModel(to_dymola_path(self.package_abs))
        self._t_openmodel = time() - t1

        self.dymola.cd(to_dymola_path(self.out_dir_abs))
        self._vars_verified = False

        if not self.dymola.checkModel(self.cfg.model_name):
            raise RuntimeError(f"checkModel failed for {self.cfg.model_name}\n{self.dymola.getLastErrorLog()}")
        if not self.dymola.translateModel(self.cfg.model_name):
            raise RuntimeError(f"translateModel failed for {self.cfg.model_name}\n{self.dymola.getLastErrorLog()}")

        if not self.summary_csv.exists():
            with open(self.summary_csv, "w", newline="") as fp:
                csv.writer(fp).writerow(SUMMARY_COLUMNS)

    def close(self):
        if self.dymola is None:
            return
        try:
            self.dymola.close()
        finally:
            self.dymola = None

    def _append_summary(self, **row):
        def number(key):
            value = row.get(key)
            return "" if value is None else f"{float(value):.6f}"

        timed = ("matread_s", "simulate_s", "extract_s", "write_s", "total_run_s")
        values = {key: row.get(key, "") for key in SUMMARY_COLUMNS}
        values["stop_time_s"] = number("stop_time_s")
        values.update({key: f"{float(row.get(key, 0.0)):.6f}" for key in timed})
        with open(self.summary_csv, "a", newline="") as fp:
            csv.writer(fp).writerow([values[key] for key in SUMMARY_COLUMNS])

    def _simulate_model_call(self, *, profile_mat_path: Path, start_time: float, stop_time: float,
                             result_base: str) -> tuple[bool, float, str]:
        profile_rel = Path(os.path.relpath(profile_mat_path, self.out_dir_abs)).as_posix()
        model_call = (
            f'{self.cfg.model_name}(profileFile="{profile_rel}", '
            f'tableName="{self.cfg.table_name}", '
            f'angleColumn={self.cfg.angle_col}, velColumn={self.cfg.vel_col}, accColumn={self.cfg.acc_col})'
        )
        t0 = time()
        ok = self.dymola.simulateModel(
            model_call,
            startTime=float(start_time),
            stopTime=float(stop_time),
            outputInterval=self.cfg.output_interval,
            method=self.cfg.method,
            tolerance=self.cfg.tolerance,
            resultFile=result_base,
        )
        t_sim = time() - t0
        result_file = str(self.dymola.getLastResultFileName()) if ok else ""
        return bool(ok), t_sim, result_file

    def _read_result_columns(self, result_file: str, stop_time: float) -> tuple[list[np.ndarray], float]:
        t0 = time()
        rows = self.dymola.readTrajectorySize(result_file)
        if not self._vars_verified:
            available = set(self.dymola.readTrajectoryNames(result_file))
            missing = [v for v in self.cfg.vars_to_pull if v not in available]
            if missing:
                raise RuntimeError(f"FAIL_MISSING_VARS: {missing}")
            self._vars_verified = True

        data = self.dymola.readTrajectory(result_file, list(self.cfg.vars_to_pull), rows)
        cols = [np.asarray(col, dtype=float) for col in data]
        if self.cfg.keep_last_duplicate_time:
            cols = self._dedupe_time_keep_last(cols)
        cols = self._resample_to_uniform_grid(cols, self.cfg.output_interval, stop_time)
        return cols, (time() - t0)

    def simulate_one(self, profile_path: Path) -> tuple[bool, str]:
        assert self.dymola is not None, "Call start() first."
        run_t0 = time()
        try:
            csv_out = self.out_dir_abs / self.results_csv_name(profile_path)
            if self.cfg.skip_existing and csv_out.exists():
                self._append_summary(profile_mat=profile_path.name, result_csv_out=csv_out.name, status="SKIP",
                                     total_run_s=time() - run_t0)
                return True, f"SKIP (exists): {csv_out.name}"

            idx = self._profile_index_from_name(profile_path) or 0
            result_base = f"run_{idx:05d}" if idx > 0 else f"run_{profile_path.stem}"

            stop_time, t_matread = self.infer_stop_time(profile_path)
            self._matread_times.append(t_matread)

            ok, t_sim, result_file = self._simulate_model_call(
                profile_mat_path=profile_path,
                start_time=0.0,
                stop_time=stop_time,
                result_base=result_base,
            )
            self._sim_times.append(t_sim)
            if not ok:
                (self.logs_abs / f"{result_base}_dymola_error.log").write_text(
                    str(self.dymola.getLastErrorLog()), encoding="utf-8")
                self._append_summary(profile_mat=profile_path.name, result_csv_out=csv_out.name, status="FAIL",
                                     stop_time_s=stop_time, matread_s=t_matread, simulate_s=t_sim,
                                     total_run_s=time() - run_t0, result_base=result_base)
                return False, "FAILED"

            cols, t_extract = self._read_result_columns(result_file, stop_time)
            self._extract_times.append(t_extract)

            t_w0 = time()
            with open(csv_out, "w", newline="") as fp:
                w = csv.writer(fp)
                w.writerow(self.cfg.vars_to_pull)
                w.writerows(zip(*cols))
            savemat(str(csv_out.with_suffix(".mat")),
                    {"table": np.column_stack(cols), "columns": np.array(self.cfg.vars_to_pull, dtype=object)})
            t_write = time() - t_w0
            self._write_times.append(t_write)

            self._append_summary(profile_mat=profile_path.name, result_csv_out=csv_out.name,
                                 result_mat_out=csv_out.with_suffix(".mat").name, status="OK",
                                 stop_time_s=stop_time, matread_s=t_matread, simulate_s=t_sim,
                                 extract_s=t_extract, write_s=t_write, total_run_s=time() - run_t0,
                                 result_base=result_base)
            return True, str(csv_out)
        finally:
            for attempt in range(3):
                try:
                    self._cleanup_out_dir()
                    break
                except PermissionError:
                    if attempt == 2:
                        break
                    sleep(2)

    def run_all(self):
        assert self.dymola is not None, "Call start() first."
        profiles = sorted(self.profiles_dir_abs.glob("drum_profile_*.mat"))
        if not profiles:
            raise RuntimeError(f"No drum_profile_*.mat found in: {self.profiles_dir_abs}")

        batch_t0 = time()
        ran = skipped = failed = 0
        for p in profiles:
            ok, msg = self.simulate_one(p)
            if ok and msg.startswith("SKIP"):
                skipped += 1
            elif ok:
                ran += 1
            else:
                failed += 1
        self._t_total_wall = time() - batch_t0
        self._print_timing_summary(ran)
        print(f"Ran={ran}, Skipped={skipped}, Failed={failed}")

    def _print_timing_summary(self, ran_count: int):
        def stats(x):
            return (float(np.mean(x)), float(np.min(x)), float(np.max(x))) if x else (0.0, 0.0, 0.0)

        sim_avg, sim_min, sim_max = stats(self._sim_times)
        ext_avg, ext_min, ext_max = stats(self._extract_times)
        wr_avg, wr_min, wr_max = stats(self._write_times)
        print("--- Timing summary ---")
        print(f"startup={self._t_startup:.2f}s openModel={self._t_openmodel:.2f}s wall={self._t_total_wall:.2f}s")
        if ran_count > 0 and self._t_total_wall > 0:
            print(f"throughput={60.0 * ran_count / self._t_total_wall:.2f} runs/min")
        print(f"simulate avg/min/max: {sim_avg:.4f}/{sim_min:.4f}/{sim_max:.4f}")
        print(f"extract  avg/min/max: {ext_avg:.4f}/{ext_min:.4f}/{ext_max:.4f}")
        print(f"write    avg/min/max: {wr_avg:.4f}/{wr_min:.4f}/{wr_max:.4f}")
