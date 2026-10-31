"""Profile bagging and training of the LSTM ensemble members.

Each member is trained on its own bag of training trajectories (sampled without
replacement) with its own seed. Training reads the scaled, split HDF5 data set;
the bags are written to a copy of it (train/bag_i groups) before training starts.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, IterableDataset
from tqdm import tqdm

from mace_uq.model import (
    build_model,
    describe_model,
    load_bagged_lstm_ensemble_checkpoints,
    set_global_determinism,
)

DEFAULT_EPOCHS = 100


def _iter_with_optional_tqdm(iterable: Iterable[Any], *, use_tqdm: bool, **kwargs: Any) -> Iterable[Any]:
    if use_tqdm:
        return tqdm(iterable, **kwargs)
    return iterable


def choose_device_prefer_gpu() -> torch.device:
    """Prefer GPU if CUDA is available, otherwise use CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        print(f"Using GPU: {torch.cuda.get_device_name(device)}\n")
        return device
    print("No GPU detected by PyTorch. Using CPU.")
    return torch.device("cpu")


# --------------------------------------------------------------------------------------
# HDF5 helpers and datasets
# --------------------------------------------------------------------------------------

def _get_profile_names(h5_path: Path, split: str) -> list[str]:
    with h5py.File(h5_path, "r") as h5f:
        return sorted(h5f[split]["files"].keys())


def _get_profile_shapes(h5_path: Path, split: str, profile_name: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    with h5py.File(h5_path, "r") as h5f:
        group = h5f[split]["files"][profile_name]
        return tuple(group["X"].shape), tuple(group["Y"].shape)


def _count_samples_in_split(h5_path: Path, split: str, profile_names: list[str]) -> int:
    """Number of (X, Y) samples in a split, without loading the samples."""
    if not profile_names:
        return 0
    total = 0
    with h5py.File(h5_path, "r") as h5f:
        files_group = h5f[split]["files"]
        for name in profile_names:
            total += int(files_group[name]["X"].shape[0])
    return total


def _infer_scaling_type(scaling_group: h5py.Group) -> str:
    keys = set(scaling_group.keys())
    if {"x_mean", "x_std", "y_mean", "y_std"}.issubset(keys):
        return "standard"
    if {"x_min", "x_max", "x_span", "y_min", "y_max", "y_span"}.issubset(keys):
        return "minmax"
    raise ValueError(f"Unable to infer scaling type from scaling group keys: {sorted(keys)}")


def _load_scaling_stats(h5_path: Path) -> dict[str, Any]:
    with h5py.File(h5_path, "r") as h5f:
        if "scaling" not in h5f:
            raise KeyError("HDF5 file missing required 'scaling' group.")
        scaling_group = h5f["scaling"]
        scaling_type = _infer_scaling_type(scaling_group)
        if scaling_type == "standard":
            return {
                "type": scaling_type,
                "x": {
                    "mean": scaling_group["x_mean"][...].astype(np.float32),
                    "std": scaling_group["x_std"][...].astype(np.float32),
                },
                "y": {
                    "mean": scaling_group["y_mean"][...].astype(np.float32),
                    "std": scaling_group["y_std"][...].astype(np.float32),
                },
            }
        return {
            "type": scaling_type,
            "x": {
                "min": scaling_group["x_min"][...].astype(np.float32),
                "span": scaling_group["x_span"][...].astype(np.float32),
            },
            "y": {
                "min": scaling_group["y_min"][...].astype(np.float32),
                "span": scaling_group["y_span"][...].astype(np.float32),
            },
        }


def _train_sample_generator(
    h5_path: Path, profile_names: list[str], split: str, seed: int
) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    """Samples profile by profile, shuffled within each profile."""
    rng = np.random.default_rng(seed)
    with h5py.File(h5_path, "r") as h5f:
        files_group = h5f[split]["files"]
        for profile_name in profile_names:
            group = files_group[profile_name]
            x_data = group["X"][...].astype(np.float32)
            y_data = group["Y"][...].astype(np.float32)
            indices = np.arange(x_data.shape[0])
            rng.shuffle(indices)
            for idx in indices:
                yield x_data[idx], y_data[idx]


def _sample_generator(h5_path: Path, profile_names: list[str], split: str) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    with h5py.File(h5_path, "r") as h5f:
        files_group = h5f[split]["files"]
        for profile_name in profile_names:
            group = files_group[profile_name]
            x_data = group["X"][...].astype(np.float32)
            y_data = group["Y"][...].astype(np.float32)
            for idx in range(x_data.shape[0]):
                yield x_data[idx], y_data[idx]


def _profile_generator(h5_path: Path, profile_names: list[str], split: str) -> Iterable[tuple[str, np.ndarray, np.ndarray]]:
    with h5py.File(h5_path, "r") as h5f:
        files_group = h5f[split]["files"]
        for profile_name in profile_names:
            group = files_group[profile_name]
            x_data = group["X"][...].astype(np.float32)
            y_data = group["Y"][...].astype(np.float32)
            yield profile_name, x_data, y_data


class SampleDataset(IterableDataset):
    def __init__(self, h5_path: Path, profile_names: list[str], split: str, seed: int | None = None):
        self.h5_path = Path(h5_path)
        self.profile_names = list(profile_names)
        self.split = split
        self.seed = seed

    def __iter__(self) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
        if self.seed is None:
            generator = _sample_generator(self.h5_path, self.profile_names, self.split)
        else:
            generator = _train_sample_generator(self.h5_path, self.profile_names, self.split, self.seed)
        for x_data, y_data in generator:
            yield torch.from_numpy(x_data), torch.from_numpy(y_data)


class ProfileDataset(IterableDataset):
    def __init__(self, h5_path: Path, profile_names: list[str], split: str):
        self.h5_path = Path(h5_path)
        self.profile_names = list(profile_names)
        self.split = split

    def __len__(self) -> int:
        return len(self.profile_names)

    def __iter__(self) -> Iterable[tuple[str, torch.Tensor, torch.Tensor]]:
        for profile_name, x_data, y_data in _profile_generator(self.h5_path, self.profile_names, self.split):
            yield profile_name, torch.from_numpy(x_data), torch.from_numpy(y_data)


def build_datasets_for_train_split(
    h5_path: Path,
    *,
    train_split: str,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    train_profiles = _get_profile_names(h5_path, train_split)
    val_profiles = _get_profile_names(h5_path, "val")
    test_profiles = _get_profile_names(h5_path, "test")

    if not train_profiles:
        raise ValueError(f"No training profiles found in HDF5 split '{train_split}'.")

    x_shape, y_shape = _get_profile_shapes(h5_path, train_split, train_profiles[0])
    train_num_samples = _count_samples_in_split(h5_path, train_split, train_profiles)
    val_num_samples = _count_samples_in_split(h5_path, "val", val_profiles)
    test_num_samples = _count_samples_in_split(h5_path, "test", test_profiles)

    train_steps = max(1, ceil(train_num_samples / batch_size))
    val_steps = max(1, ceil(val_num_samples / batch_size))

    train_ds = SampleDataset(h5_path, train_profiles, train_split, seed=seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, pin_memory=True)

    val_sample_ds = SampleDataset(h5_path, val_profiles, "val")
    val_sample_loader = DataLoader(val_sample_ds, batch_size=batch_size, pin_memory=True)

    val_profile_ds = ProfileDataset(h5_path, val_profiles, "val")
    test_profile_ds = ProfileDataset(h5_path, test_profiles, "test")

    return {
        "train": train_loader,
        "val_samples": val_sample_loader,
        "val_profile_ds": val_profile_ds,
        "test_profile_ds": test_profile_ds,
        "train_profile_names": train_profiles,
        "val_profile_names": val_profiles,
        "test_profile_names": test_profiles,
        "sample_shape": x_shape,
        "target_shape": y_shape,
        "batch_size": batch_size,
        "seed": seed,
        "train_num_samples": train_num_samples,
        "val_num_samples": val_num_samples,
        "test_num_samples": test_num_samples,
        "train_steps_per_epoch": train_steps,
        "val_steps": val_steps,
        "h5_path": Path(h5_path),
    }


# --------------------------------------------------------------------------------------
# Training loop
# --------------------------------------------------------------------------------------

def _train_one_epoch(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    *,
    epoch: int,
    total_epochs: int,
    data_already_on_device: bool = False,
    use_tqdm: bool = True,
) -> tuple[float, float, float, float, int]:
    model.train()
    total_loss = 0.0
    num_batches = 0
    data_wait_time_s = 0.0
    h2d_time_s = 0.0
    compute_time_s = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        total_batches = len(loader)
    except TypeError:
        total_batches = None
    progress = _iter_with_optional_tqdm(
        loader, use_tqdm=use_tqdm, total=total_batches, desc=f"Train {epoch}/{total_epochs}", unit="batch"
    )
    fetch_start = perf_counter()
    for x_batch, y_batch in progress:
        data_wait_time_s += perf_counter() - fetch_start

        transfer_start = perf_counter()
        if not data_already_on_device:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        h2d_time_s += perf_counter() - transfer_start

        compute_start = perf_counter()
        optimizer.zero_grad()
        preds = model(x_batch)
        loss = loss_fn(preds, y_batch)
        loss.backward()
        optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        total_loss += float(loss.item())
        compute_time_s += perf_counter() - compute_start
        num_batches += 1
        if use_tqdm and hasattr(progress, "set_postfix"):
            progress.set_postfix(loss=f"{loss.item():.5e}")
        fetch_start = perf_counter()
    if use_tqdm and hasattr(progress, "close"):
        progress.close()
    max_mem = 0
    if device.type == "cuda":
        max_mem = int(torch.cuda.max_memory_allocated(device))
    return total_loss / max(1, num_batches), data_wait_time_s, h2d_time_s, compute_time_s, max_mem


def _preload_train_batches_to_device(
    loader: DataLoader,
    device: torch.device,
    *,
    use_tqdm: bool = True,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], float]:
    """Move all batches of `loader` to `device` once. Returns (batches, seconds)."""
    preloaded_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    preload_start = perf_counter()
    for x_batch, y_batch in _iter_with_optional_tqdm(loader, use_tqdm=use_tqdm, desc="Preloading batches", unit="batch"):
        preloaded_batches.append((x_batch.to(device, non_blocking=True), y_batch.to(device, non_blocking=True)))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return preloaded_batches, perf_counter() - preload_start


def _evaluate(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    loss_fn: nn.Module,
    device: torch.device,
    *,
    epoch: int,
    total_epochs: int,
    data_already_on_device: bool = False,
    use_tqdm: bool = True,
) -> float:
    model.eval()
    total_loss = 0.0
    num_batches = 0
    with torch.no_grad():
        try:
            total_batches = len(loader)
        except TypeError:
            total_batches = None
        val_iter = _iter_with_optional_tqdm(
            loader, use_tqdm=use_tqdm, total=total_batches, desc=f"Val {epoch}/{total_epochs}", unit="batch"
        )
        for x_batch, y_batch in val_iter:
            if not data_already_on_device:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
            preds = model(x_batch)
            loss = loss_fn(preds, y_batch)
            total_loss += float(loss.item())
            num_batches += 1
    return total_loss / max(1, num_batches)


def train_model(
    datasets: dict[str, Any],
    *,
    epochs: int = DEFAULT_EPOCHS,
    training_device: torch.device | None = None,
    n_lstm: int = 1,
    lstm_hidden: int = 64,
    lstm_dropout: float = 0.0,
    n_fc: int = 1,
    fc_hidden: tuple[int, ...] = (64,),
    learning_rate: float = 1e-3,
    step_lr_step_size: int = 30,
    step_lr_gamma: float = 0.5,
    verbose: int = 1,
    preload_train_to_device: bool = False,
    preload_val_to_device: bool = False,
    deterministic_seed: int | None = None,
    early_stopping_patience: int | None = None,
    early_stopping_min_delta: float = 0.0,
    restore_best_weights: bool = True,
    use_tqdm: bool = True,
) -> tuple[nn.Module, dict[str, list[float]]]:
    """
    Train one LSTM with Adam, MSE loss and a StepLR schedule.

    Args:
        early_stopping_patience: If set to a positive integer, stop training when
            validation loss does not improve by more than `early_stopping_min_delta`
            for this many consecutive epochs.
        early_stopping_min_delta: Minimum decrease in validation loss required to
            count as an improvement.
        restore_best_weights: When early stopping is enabled, restore model weights
            from the best validation-loss epoch before returning.
    """
    timesteps = int(datasets["sample_shape"][1])
    num_features = int(datasets["sample_shape"][2])
    num_targets = int(datasets["target_shape"][1])

    if training_device is None:
        training_device = choose_device_prefer_gpu()

    resolved_seed = int(datasets.get("seed", 0)) if deterministic_seed is None else int(deterministic_seed)
    set_global_determinism(resolved_seed)
    if verbose:
        print(f"Deterministic seed set to: {resolved_seed}")
        print(
            "Dataset summary: "
            f"train_samples={int(datasets.get('train_num_samples', 0)):,}, "
            f"val_samples={int(datasets.get('val_num_samples', 0)):,}, "
            f"test_profiles={len(datasets.get('test_profile_names', [])):,}"
        )

    arch = dict(n_lstm=n_lstm, lstm_hidden=lstm_hidden, lstm_dropout=lstm_dropout, n_fc=n_fc, fc_hidden=fc_hidden)
    model = build_model(timesteps, num_features, num_targets, **arch).to(training_device)
    print(describe_model(num_features, num_targets, **arch))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_lr_step_size, gamma=step_lr_gamma)
    loss_fn = nn.MSELoss()

    history: dict[str, list[float]] = {
        "loss": [], "val_loss": [], "lr": [], "data_wait_time": [], "h2d_time": [], "compute_time": [], "val_time": [],
    }

    if early_stopping_patience is not None and early_stopping_patience <= 0:
        raise ValueError("early_stopping_patience must be > 0 when provided.")
    if early_stopping_min_delta < 0:
        raise ValueError("early_stopping_min_delta must be >= 0.")

    best_val_loss = float("inf")
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    best_epoch = 0

    train_source: Iterable[tuple[torch.Tensor, torch.Tensor]] = datasets["train"]
    val_source: Iterable[tuple[torch.Tensor, torch.Tensor]] = datasets["val_samples"]
    preloaded_in_gpu = False
    val_preloaded_in_gpu = False
    preload_time_s = 0.0
    val_preload_time_s = 0.0
    if preload_train_to_device:
        if training_device.type != "cuda":
            print("preload_train_to_device=True requested, but training device is CPU. Skipping preload.")
        else:
            train_source, preload_time_s = _preload_train_batches_to_device(
                datasets["train"], training_device, use_tqdm=use_tqdm
            )
            preloaded_in_gpu = True
            print(f"Preloaded {len(train_source)} training batches to {training_device} in {preload_time_s:.2f}s.")
    if preload_val_to_device:
        if training_device.type != "cuda":
            print("preload_val_to_device=True requested, but training device is CPU. Skipping preload.")
        else:
            val_source, val_preload_time_s = _preload_train_batches_to_device(
                datasets["val_samples"], training_device, use_tqdm=use_tqdm
            )
            val_preloaded_in_gpu = True
            print(f"Preloaded {len(val_source)} validation batches to {training_device} in {val_preload_time_s:.2f}s.")

    for epoch in range(1, epochs + 1):
        train_loss, data_wait_time_s, h2d_time_s, compute_time_s, max_mem = _train_one_epoch(
            model,
            train_source,
            optimizer,
            loss_fn,
            training_device,
            epoch=epoch,
            total_epochs=epochs,
            data_already_on_device=preloaded_in_gpu,
            use_tqdm=use_tqdm,
        )

        if training_device.type == "cuda":
            torch.cuda.synchronize(training_device)

        val_start = perf_counter()
        val_loss = _evaluate(
            model,
            val_source,
            loss_fn,
            training_device,
            epoch=epoch,
            total_epochs=epochs,
            data_already_on_device=val_preloaded_in_gpu,
            use_tqdm=use_tqdm,
        )

        if training_device.type == "cuda":
            torch.cuda.synchronize(training_device)
        val_time_s = perf_counter() - val_start
        epoch_total_time_s = data_wait_time_s + h2d_time_s + compute_time_s + val_time_s

        scheduler.step()
        current_lr = float(optimizer.param_groups[0]["lr"])

        history["loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(current_lr)
        history["data_wait_time"].append(data_wait_time_s)
        history["h2d_time"].append(h2d_time_s)
        history["compute_time"].append(compute_time_s)
        history["val_time"].append(val_time_s)

        print(
            f"Epoch {epoch}/{epochs} - loss: {train_loss:.5e} - val_loss: {val_loss:.5e} "
            f"- lr: {current_lr:.3e} - data_wait: {data_wait_time_s:.2f}s "
            f"- h2d: {h2d_time_s:.2f}s - compute: {compute_time_s:.2f}s "
            f"- val_time: {val_time_s:.2f}s - epoch_total: {epoch_total_time_s:.2f}s "
            f"- max_cuda_mem: {max_mem / (1024**2):.2f} MB"
        )

        if early_stopping_patience is not None:
            if val_loss < (best_val_loss - early_stopping_min_delta):
                best_val_loss = val_loss
                best_epoch = epoch
                epochs_without_improvement = 0
                if restore_best_weights:
                    best_state_dict = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            else:
                epochs_without_improvement += 1
                if verbose:
                    print(
                        "Early stopping check: "
                        f"{epochs_without_improvement}/{early_stopping_patience} "
                        "epochs without validation improvement."
                    )
                if epochs_without_improvement >= early_stopping_patience:
                    if verbose:
                        print(
                            f"Early stopping triggered at epoch {epoch}; best validation loss was "
                            f"{best_val_loss:.5e} at epoch {best_epoch}."
                        )
                    break

    if early_stopping_patience is not None and restore_best_weights and best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        if verbose:
            print(f"Restored best model weights from epoch {best_epoch}.")

    if verbose:
        total_train_s = float(sum(history["data_wait_time"]) + sum(history["h2d_time"]) + sum(history["compute_time"]))
        total_val_s = float(sum(history["val_time"]))
        print(
            f"Timing: preload {preload_time_s + val_preload_time_s:.2f}s, train {total_train_s:.2f}s, "
            f"validation {total_val_s:.2f}s"
        )

    return model, history


def train_with_fallback(
    datasets: dict[str, Any],
    *,
    epochs: int,
    out_dir: Path,
    n_lstm: int = 1,
    lstm_hidden: int = 64,
    lstm_dropout: float = 0.0,
    n_fc: int = 1,
    fc_hidden: tuple[int, ...] = (64,),
    learning_rate: float = 1e-3,
    step_lr_step_size: int = 30,
    step_lr_gamma: float = 0.5,
    verbose: int = 1,
    prefer_gpu: bool = True,
    preload_train_to_device: bool = False,
    preload_val_to_device: bool = False,
    deterministic_seed: int | None = None,
    early_stopping_patience: int | None = None,
    early_stopping_min_delta: float = 0.0,
    restore_best_weights: bool = True,
    use_tqdm: bool = True,
) -> tuple[nn.Module, dict[str, list[float]], torch.device]:
    """
    Try GPU first (if prefer_gpu). If anything fails, retry on CPU.
    Returns (model, history, used_device).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kwargs = dict(
        epochs=epochs,
        n_lstm=n_lstm,
        lstm_hidden=lstm_hidden,
        lstm_dropout=lstm_dropout,
        n_fc=n_fc,
        fc_hidden=fc_hidden,
        learning_rate=learning_rate,
        step_lr_step_size=step_lr_step_size,
        step_lr_gamma=step_lr_gamma,
        verbose=verbose,
        deterministic_seed=deterministic_seed,
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
        restore_best_weights=restore_best_weights,
        use_tqdm=use_tqdm,
    )

    preferred = choose_device_prefer_gpu() if prefer_gpu else torch.device("cpu")
    try:
        model, history = train_model(
            datasets,
            training_device=preferred,
            preload_train_to_device=preload_train_to_device,
            preload_val_to_device=preload_val_to_device,
            **kwargs,
        )
        return model, history, preferred
    except Exception as e:
        print("\nTraining failed on preferred device:", preferred)
        print("Reason:", repr(e))
        print("Retrying on CPU...\n")

    model, history = train_model(
        datasets,
        training_device=torch.device("cpu"),
        preload_train_to_device=False,
        preload_val_to_device=False,
        **kwargs,
    )
    return model, history, torch.device("cpu")


# --------------------------------------------------------------------------------------
# Bagging
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class BaggingEnsembleConfig:
    n_models: int
    bag_fraction: float = 0.70
    bag_split_mode: str = "profile"
    seed: int = 123
    batch_size: int = 64
    epochs: int = 100
    early_stopping_patience: int | None = 10
    early_stopping_min_delta: float = 0.0
    learning_rate: float = 1e-3
    step_lr_step_size: int = 30
    step_lr_gamma: float = 0.5
    n_lstm: int = 1
    lstm_hidden: int = 64
    lstm_dropout: float = 0.0
    n_fc: int = 1
    fc_hidden: tuple[int, ...] = (64,)
    prefer_gpu: bool = True
    use_tqdm: bool = True
    verbose: int = 1

    def validate(self) -> None:
        if self.n_models < 1:
            raise ValueError("n_models must be >= 1.")
        if not (0.0 < self.bag_fraction <= 1.0):
            raise ValueError("bag_fraction must be in (0.0, 1.0].")
        if self.bag_split_mode not in {"profile", "sample"}:
            raise ValueError("bag_split_mode must be 'profile' or 'sample'.")


def _copy_group_shallow(src: h5py.Group, dst_parent: h5py.Group, name: str) -> h5py.Group:
    dst = dst_parent.create_group(name)
    for attr_key, attr_value in src.attrs.items():
        dst.attrs[attr_key] = attr_value
    return dst


def _copy_profile_group(
    src_profile_group: h5py.Group,
    dst_profile_group: h5py.Group,
    sample_indices: np.ndarray | list[int] | None = None,
) -> None:
    for attr_key, attr_value in src_profile_group.attrs.items():
        dst_profile_group.attrs[attr_key] = attr_value

    x_data = src_profile_group["X"]
    y_data = src_profile_group["Y"]
    if sample_indices is None:
        src_profile_group.copy("X", dst_profile_group, name="X")
        src_profile_group.copy("Y", dst_profile_group, name="Y")
        return

    indices = np.asarray(sample_indices, dtype=np.int64)
    if indices.ndim != 1 or indices.size < 1:
        raise ValueError("sample_indices must be a non-empty 1D sequence when provided.")
    if np.any(indices < 0) or np.any(indices >= x_data.shape[0]):
        raise ValueError("sample_indices contain out-of-range values for profile.")
    indices = np.unique(indices)

    x_ds = dst_profile_group.create_dataset("X", data=x_data[indices], compression=x_data.compression)
    y_ds = dst_profile_group.create_dataset("Y", data=y_data[indices], compression=y_data.compression)
    for attr_key, attr_value in x_data.attrs.items():
        x_ds.attrs[attr_key] = attr_value
    for attr_key, attr_value in y_data.attrs.items():
        y_ds.attrs[attr_key] = attr_value
    dst_profile_group.attrs["num_samples"] = int(indices.size)
    dst_profile_group.attrs["selected_sample_count"] = int(indices.size)
    dst_profile_group.create_dataset("selected_sample_indices", data=indices, compression="gzip")


def create_bagged_training_hdf5(
    input_h5_path: Path,
    output_h5_path: Path,
    *,
    n_models: int,
    bag_fraction: float = 0.70,
    bag_split_mode: str = "profile",
    seed: int = 123,
    verbose: int = 1,
) -> Path:
    """
    Create an HDF5 with train/bag_i subsets and copied val/cal/test/scaling groups.

    - Non-train groups are copied byte-for-byte via h5py copy.
    - For ``bag_split_mode='profile'``, each bag samples train profiles without replacement.
    - For ``bag_split_mode='sample'``, each bag samples individual train samples without replacement.
    - `bag_fraction` controls profiles or samples per bag depending on ``bag_split_mode``.
    """
    if n_models < 1:
        raise ValueError("n_models must be >= 1.")
    if not (0.0 < bag_fraction <= 1.0):
        raise ValueError("bag_fraction must be in (0.0, 1.0].")
    if bag_split_mode not in {"profile", "sample"}:
        raise ValueError("bag_split_mode must be 'profile' or 'sample'.")

    input_h5_path = Path(input_h5_path)
    output_h5_path = Path(output_h5_path)
    output_h5_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    with h5py.File(input_h5_path, "r") as src, h5py.File(output_h5_path, "w") as dst:
        for attr_key, attr_value in src.attrs.items():
            dst.attrs[attr_key] = attr_value
        dst.attrs["bagging_n_models"] = n_models
        dst.attrs["bagging_bag_fraction"] = bag_fraction
        dst.attrs["bagging_split_mode"] = bag_split_mode
        dst.attrs["bagging_seed"] = seed

        for group_name in ("val", "cal", "test", "scaling"):
            if group_name in src:
                src.copy(group_name, dst)

        train_src = src["train"]
        train_files_src = train_src["files"]
        train_profile_names = sorted(train_files_src.keys())
        if not train_profile_names:
            raise ValueError("No profiles found under train/files in source HDF5.")
        # Calibration profiles are kept for conformal calibration only and are never bagged.
        if "cal" in src and "files" in src["cal"]:
            cal_names = set(src["cal"]["files"].keys())
            overlap = cal_names.intersection(train_profile_names)
            if overlap:
                raise ValueError(f"train/cal profile overlap is invalid for bagging: {sorted(overlap)}")

        profile_sample_counts = {name: int(train_files_src[name]["X"].shape[0]) for name in train_profile_names}
        total_train_samples = int(sum(profile_sample_counts.values()))

        num_train_profiles = len(train_profile_names)
        bag_profile_count = max(1, int(round(num_train_profiles * bag_fraction)))
        bag_sample_count = max(1, int(round(total_train_samples * bag_fraction)))

        train_dst = _copy_group_shallow(train_src, dst, "train")
        train_dst.attrs["bagging_sampling"] = (
            "profile_no_replacement_subsample_bagging"
            if bag_split_mode == "profile"
            else "sample_no_replacement_subsample_bagging"
        )
        train_dst.attrs["bagging_total_train_samples"] = total_train_samples
        train_dst.attrs["bagging_total_train_profiles"] = num_train_profiles
        train_dst.attrs["bagging_profiles_per_bag"] = bag_profile_count if bag_split_mode == "profile" else 0
        train_dst.attrs["bagging_samples_per_bag"] = bag_sample_count if bag_split_mode == "sample" else 0

        if verbose >= 1:
            print(
                "[bagging] configured "
                f"n_models={n_models}, bag_fraction={bag_fraction:.3f}, bag_split_mode={bag_split_mode}, "
                f"total_train_profiles={num_train_profiles}, total_train_samples={total_train_samples}, "
                f"profiles_per_bag={bag_profile_count if bag_split_mode == 'profile' else 'n/a'}, "
                f"samples_per_bag={bag_sample_count if bag_split_mode == 'sample' else 'n/a'}"
            )

        profile_offsets = np.cumsum([0] + [profile_sample_counts[name] for name in train_profile_names])

        bag_sample_indices_by_profile: list[dict[str, np.ndarray]] = []
        if bag_split_mode == "profile":
            bag_profile_lists = [
                rng.choice(train_profile_names, size=bag_profile_count, replace=False).tolist()
                for _ in range(n_models)
            ]
            for selected_profiles in bag_profile_lists:
                bag_sample_indices_by_profile.append(
                    {
                        profile_name: np.arange(profile_sample_counts[profile_name], dtype=np.int64)
                        for profile_name in selected_profiles
                    }
                )
        else:
            bag_profile_lists = []
            for _ in range(n_models):
                selected_global_indices = np.sort(
                    rng.choice(total_train_samples, size=bag_sample_count, replace=False).astype(np.int64)
                )
                profile_indices = np.searchsorted(profile_offsets[1:], selected_global_indices, side="right")
                selected_by_profile: dict[str, list[int]] = {}
                for global_idx, profile_idx in zip(selected_global_indices, profile_indices, strict=False):
                    profile_name = train_profile_names[int(profile_idx)]
                    local_idx = int(global_idx - profile_offsets[int(profile_idx)])
                    selected_by_profile.setdefault(profile_name, []).append(local_idx)
                bag_profile_lists.append(sorted(selected_by_profile))
                bag_sample_indices_by_profile.append(
                    {
                        profile_name: np.asarray(indices, dtype=np.int64)
                        for profile_name, indices in selected_by_profile.items()
                    }
                )

        bag_profile_sets = [set(selected_profiles) for selected_profiles in bag_profile_lists]
        shared_profiles_all_bags = set.intersection(*bag_profile_sets) if bag_profile_sets else set()
        profile_frequency: dict[str, int] = {}
        for bag_set in bag_profile_sets:
            for profile_name in bag_set:
                profile_frequency[profile_name] = profile_frequency.get(profile_name, 0) + 1

        for bag_idx, selected_profiles in enumerate(bag_profile_lists):
            bag_group = train_dst.create_group(f"bag_{bag_idx}")
            bag_group.attrs["bag_index"] = bag_idx
            bag_group.attrs["bag_split_mode"] = bag_split_mode
            files_group = bag_group.create_group("files")

            used_names: set[str] = set()
            samples_written = 0
            selected_indices_by_profile = bag_sample_indices_by_profile[bag_idx]
            for profile_name in selected_profiles:
                if profile_name in used_names:
                    raise RuntimeError(f"Duplicate profile '{profile_name}' encountered within bag {bag_idx}.")
                used_names.add(profile_name)

                src_profile = train_files_src[profile_name]
                dst_profile = files_group.create_group(profile_name)
                indices = selected_indices_by_profile[profile_name]
                if bag_split_mode == "profile":
                    _copy_profile_group(src_profile, dst_profile)
                else:
                    _copy_profile_group(src_profile, dst_profile, sample_indices=indices)

                samples_written += int(indices.size)

            bag_group.attrs["num_profile_draws"] = len(selected_profiles)
            bag_group.attrs["num_unique_source_profiles"] = len(used_names)
            bag_group.attrs["num_sample_draws"] = samples_written
            bag_group.attrs["num_samples"] = samples_written

            if verbose >= 1:
                shared_profiles_in_bag = len(used_names.intersection(shared_profiles_all_bags))
                bag_only_profiles = sum(1 for profile_name in used_names if profile_frequency[profile_name] == 1)
                print(
                    f"[bagging] bag_{bag_idx}: profiles={len(selected_profiles)} "
                    f"unique_profiles={len(used_names)} samples={samples_written} "
                    f"shared_across_all_bags={shared_profiles_in_bag} "
                    f"bag_only_profiles={bag_only_profiles}"
                )

    return output_h5_path


def bag_profile_names_from_hdf5(bagged_h5_path: Path, n_models: int | None = None) -> list[list[str]]:
    """Profile membership of each train/bag_i group."""
    bagged_h5_path = Path(bagged_h5_path)
    with h5py.File(bagged_h5_path, "r") as h5f:
        if "train" not in h5f:
            raise ValueError(f"Bagged HDF5 is missing train group: {bagged_h5_path}")
        if n_models is None:
            indices = sorted(
                int(name.removeprefix("bag_")) for name in h5f["train"].keys() if str(name).startswith("bag_")
            )
        else:
            indices = list(range(int(n_models)))
        memberships: list[list[str]] = []
        for idx in indices:
            files_path = f"train/bag_{idx}/files"
            if files_path not in h5f:
                raise ValueError(f"Bagged HDF5 is missing required membership group: {files_path}")
            names = sorted(str(name) for name in h5f[files_path].keys())
            if not names:
                raise ValueError(f"Bag {idx} contains no profiles.")
            memberships.append(names)
    return memberships


def save_bag_overlap_diagnostics(bagged_h5_path: Path, output_dir: Path, *, n_models: int | None = None) -> dict[str, Any]:
    """Save pairwise profile-overlap matrices and inclusion frequencies of the bags."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    memberships = bag_profile_names_from_hdf5(bagged_h5_path, n_models=n_models)
    bag_sets = [set(names) for names in memberships]
    n_bags = len(bag_sets)
    counts = np.zeros((n_bags, n_bags), dtype=np.int64)
    fractions = np.zeros((n_bags, n_bags), dtype=np.float64)
    jaccard = np.zeros((n_bags, n_bags), dtype=np.float64)
    for i, left in enumerate(bag_sets):
        for j, right in enumerate(bag_sets):
            inter = len(left.intersection(right))
            union = len(left.union(right))
            counts[i, j] = inter
            fractions[i, j] = inter / max(1, len(left))
            jaccard[i, j] = inter / union if union else 0.0

    all_profiles = sorted(set().union(*bag_sets) if bag_sets else set())
    inclusion_frequency = {name: int(sum(name in bag for bag in bag_sets)) for name in all_profiles}
    payload = {
        "pairwise_profile_overlap_counts": counts.tolist(),
        "pairwise_profile_overlap_fractions": fractions.tolist(),
        "jaccard_similarity_matrix": jaccard.tolist(),
        "profile_inclusion_frequency": inclusion_frequency,
        "n_bags": n_bags,
    }
    (output_dir / "bag_overlap_diagnostics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _member_metadata_payload(
    *,
    model_idx: int,
    seed: int,
    history: dict[str, list[float]],
    datasets: dict[str, Any],
    used_device: str,
    config: BaggingEnsembleConfig,
) -> dict[str, Any]:
    val_losses = [float(v) for v in history.get("val_loss", [])]
    best_epoch = int(np.argmin(val_losses) + 1) if val_losses else None
    best_val = float(np.min(val_losses)) if val_losses else None
    final_val = float(val_losses[-1]) if val_losses else None
    return {
        "member_index": int(model_idx),
        "seed": int(seed),
        "architecture": {
            "n_lstm": config.n_lstm,
            "lstm_hidden": config.lstm_hidden,
            "lstm_dropout": config.lstm_dropout,
            "n_fc": config.n_fc,
            "fc_hidden": list(config.fc_hidden),
        },
        "best_epoch": best_epoch,
        "best_validation_loss": best_val,
        "final_validation_loss": final_val,
        "train_profile_count": len(datasets.get("train_profile_names", [])),
        "train_sample_count": int(datasets.get("train_num_samples", 0)),
        "val_profile_count": len(datasets.get("val_profile_names", [])),
        "val_sample_count": int(datasets.get("val_num_samples", 0)),
        "device": used_device,
    }


def run_bagging_ensemble(
    scaled_h5_path: Path,
    *,
    out_dir: Path,
    n_models: int,
    bag_fraction: float = 0.70,
    bag_split_mode: str = "profile",
    seed: int = 123,
    batch_size: int = 64,
    epochs: int = 100,
    early_stopping_patience: int | None = 10,
    early_stopping_min_delta: float = 0.0,
    learning_rate: float = 1e-3,
    step_lr_step_size: int = 30,
    step_lr_gamma: float = 0.5,
    n_lstm: int = 1,
    lstm_hidden: int = 64,
    lstm_dropout: float = 0.0,
    n_fc: int = 1,
    fc_hidden: tuple[int, ...] = (64,),
    prefer_gpu: bool = True,
    preload_train_to_device: bool = True,
    preload_val_to_device: bool = True,
    restore_best_weights: bool = True,
    member_seeds: list[int] | tuple[int, ...] | None = None,
    resume: bool = False,
    use_tqdm: bool = True,
    verbose: int = 1,
) -> dict[str, Any]:
    """Write the bags to out_dir/bagged_dataset.h5, then train one member per bag.

    Member i is saved to out_dir/model_i (model.pt, member_metadata.json,
    training_history.json). With resume=True, members whose checkpoint and seed
    already match are loaded instead of retrained.
    """
    config = BaggingEnsembleConfig(
        n_models=n_models,
        bag_fraction=bag_fraction,
        bag_split_mode=bag_split_mode,
        seed=seed,
        batch_size=batch_size,
        epochs=epochs,
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
        learning_rate=learning_rate,
        step_lr_step_size=step_lr_step_size,
        step_lr_gamma=step_lr_gamma,
        n_lstm=n_lstm,
        lstm_hidden=lstm_hidden,
        lstm_dropout=lstm_dropout,
        n_fc=n_fc,
        fc_hidden=fc_hidden,
        prefer_gpu=prefer_gpu,
        use_tqdm=use_tqdm,
        verbose=verbose,
    )
    config.validate()
    if member_seeds is None:
        resolved_member_seeds = [int(config.seed) + idx for idx in range(config.n_models)]
    else:
        resolved_member_seeds = [int(seed) for seed in member_seeds]
    if len(resolved_member_seeds) != config.n_models:
        raise ValueError("member_seeds must contain exactly n_models values when provided.")
    if len(set(resolved_member_seeds)) != len(resolved_member_seeds):
        raise ValueError("member_seeds must be distinct for ensemble training.")

    scaled_h5_path = Path(scaled_h5_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bagged_h5_path = out_dir / "bagged_dataset.h5"
    create_bagged_training_hdf5(
        scaled_h5_path,
        bagged_h5_path,
        n_models=config.n_models,
        bag_fraction=config.bag_fraction,
        bag_split_mode=config.bag_split_mode,
        seed=config.seed,
        verbose=config.verbose,
    )
    bag_overlap_diagnostics = save_bag_overlap_diagnostics(
        bagged_h5_path, out_dir / "bag_diagnostics", n_models=config.n_models
    )

    models: list[torch.nn.Module] = []
    histories: list[dict[str, list[float]]] = []
    used_devices: list[str] = []

    for model_idx in range(config.n_models):
        model_dir = out_dir / f"model_{model_idx}"
        model_dir.mkdir(parents=True, exist_ok=True)

        member_seed = resolved_member_seeds[model_idx]
        datasets = build_datasets_for_train_split(
            bagged_h5_path,
            train_split=f"train/bag_{model_idx}",
            batch_size=config.batch_size,
            seed=member_seed,
        )
        model_path = model_dir / "model.pt"
        metadata_path = model_dir / "member_metadata.json"
        history_path = model_dir / "training_history.json"
        if resume and model_path.exists() and metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if int(metadata.get("seed", -1)) == member_seed:
                x_shape = datasets["sample_shape"]
                y_shape = datasets["target_shape"]
                model = load_bagged_lstm_ensemble_checkpoints(
                    [model_path, model_path],
                    timesteps=int(x_shape[1]),
                    num_features=int(x_shape[2]),
                    num_targets=int(y_shape[1]),
                    n_lstm=config.n_lstm,
                    lstm_hidden=config.lstm_hidden,
                    lstm_dropout=config.lstm_dropout,
                    n_fc=config.n_fc,
                    fc_hidden=config.fc_hidden,
                    device="cuda" if config.prefer_gpu and torch.cuda.is_available() else "cpu",
                )[0]
                history = (
                    json.loads(history_path.read_text(encoding="utf-8"))
                    if history_path.exists()
                    else {"loss": [], "val_loss": []}
                )
                used_device = torch.device(next(model.parameters()).device)
                if config.verbose >= 1:
                    print(f"[bagging] resumed member {model_idx} from validated checkpoint: {model_path}")
                models.append(model)
                histories.append(history)
                used_devices.append(str(used_device))
                continue

        model, history, used_device = train_with_fallback(
            datasets,
            epochs=config.epochs,
            out_dir=model_dir,
            n_lstm=config.n_lstm,
            lstm_hidden=config.lstm_hidden,
            lstm_dropout=config.lstm_dropout,
            n_fc=config.n_fc,
            fc_hidden=config.fc_hidden,
            learning_rate=config.learning_rate,
            step_lr_step_size=config.step_lr_step_size,
            step_lr_gamma=config.step_lr_gamma,
            verbose=config.verbose,
            prefer_gpu=config.prefer_gpu,
            preload_train_to_device=preload_train_to_device,
            preload_val_to_device=preload_val_to_device,
            deterministic_seed=member_seed,
            early_stopping_patience=config.early_stopping_patience,
            early_stopping_min_delta=config.early_stopping_min_delta,
            restore_best_weights=restore_best_weights,
            use_tqdm=config.use_tqdm,
        )

        torch.save(model.state_dict(), model_path)
        metadata = _member_metadata_payload(
            model_idx=model_idx,
            seed=member_seed,
            history=history,
            datasets=datasets,
            used_device=str(used_device),
            config=config,
        )
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        models.append(model)
        histories.append(history)
        used_devices.append(str(used_device))

    return {
        "bagged_h5_path": bagged_h5_path,
        "model_dirs": [out_dir / f"model_{idx}" for idx in range(config.n_models)],
        "model_paths": [out_dir / f"model_{idx}" / "model.pt" for idx in range(config.n_models)],
        "models": models,
        "bag_profile_names": [_get_profile_names(bagged_h5_path, f"train/bag_{idx}") for idx in range(config.n_models)],
        "used_devices": used_devices,
        "histories": histories,
        "bag_overlap_diagnostics": bag_overlap_diagnostics,
        "member_seeds": resolved_member_seeds,
    }
