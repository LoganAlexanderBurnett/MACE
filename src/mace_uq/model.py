"""LSTM surrogate network, seeding, and checkpoint loading for the bagged ensemble."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mace_uq import paths

STATE_DIM = 15
LOOKBACK = 12
N_MEMBERS = 10

# The 15 outputs, in the column order of the data set (y has shape (num_steps, 15)).
TARGET_NAMES: list[str] = [
    "TN2",
    "Tm",
    "Thp",
    "Tf",
    "Tsg",
    "c[1]",
    "c[2]",
    "c[3]",
    "c[4]",
    "c[5]",
    "c[6]",
    "n",
    "rho_dollars",
    "T_steam_out",
    "x_steam_out",
]


def set_global_determinism(seed: int) -> None:
    """
    Configure Python/NumPy/PyTorch RNG state for reproducible runs.
    Uses deterministic CUDA/cuDNN behavior when available.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


class LSTMRegressor(nn.Module):
    def __init__(
        self,
        timesteps: int,
        num_features: int,
        num_targets: int,
        *,
        n_lstm: int = 1,
        lstm_hidden: int = 64,
        lstm_dropout: float = 0.0,
        n_fc: int = 1,
        fc_hidden: tuple[int, ...] = (64,),
    ):
        super().__init__()
        if n_lstm < 1:
            raise ValueError(f"n_lstm must be >= 1 (got {n_lstm}).")
        if n_fc < 1:
            raise ValueError(f"n_fc must be >= 1 (got {n_fc}).")
        if len(fc_hidden) != n_fc:
            raise ValueError("fc_hidden must be a tuple of length n_fc.")

        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=lstm_hidden,
            num_layers=n_lstm,
            dropout=lstm_dropout,
            batch_first=True,
        )

        self.fc_layers = nn.ModuleList()
        fc_input = lstm_hidden
        for hidden_size in fc_hidden:
            self.fc_layers.append(nn.Linear(fc_input, hidden_size))
            fc_input = hidden_size

        self.relu = nn.ReLU()
        self.output_layer = nn.Linear(fc_hidden[-1], num_targets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        last_step = lstm_out[:, -1, :]
        fc_out = last_step
        for fc_layer in self.fc_layers:
            fc_out = self.relu(fc_layer(fc_out))
        return self.output_layer(fc_out)


def build_model(
    timesteps: int,
    num_features: int,
    num_targets: int,
    *,
    n_lstm: int = 1,
    lstm_hidden: int = 64,
    lstm_dropout: float = 0.0,
    n_fc: int = 1,
    fc_hidden: tuple[int, ...] = (64,),
) -> LSTMRegressor:
    return LSTMRegressor(
        timesteps,
        num_features,
        num_targets,
        n_lstm=n_lstm,
        lstm_hidden=lstm_hidden,
        lstm_dropout=lstm_dropout,
        n_fc=n_fc,
        fc_hidden=fc_hidden,
    )


def describe_model(num_features: int, num_targets: int, *, n_lstm: int, lstm_hidden: int,
                   lstm_dropout: float, n_fc: int, fc_hidden: tuple[int, ...]) -> str:
    fc_desc = ", ".join(str(size) for size in fc_hidden)
    return (
        "LSTMRegressor architecture:\n"
        f"  Input features: {num_features}\n"
        f"  LSTM layers ({n_lstm}): hidden_size={lstm_hidden}, dropout={lstm_dropout}\n"
        f"  FC layers ({n_fc}): [{fc_desc}]\n"
        f"  Output targets: {num_targets}\n"
    )


def load_bagged_lstm_ensemble_checkpoints(
    model_paths: list[Path],
    *,
    timesteps: int,
    num_features: int,
    num_targets: int,
    n_lstm: int = 1,
    lstm_hidden: int = 64,
    lstm_dropout: float = 0.0,
    n_fc: int = 1,
    fc_hidden: tuple[int, ...] = (64,),
    device: str | torch.device = "cpu",
) -> list[torch.nn.Module]:
    """Load LSTM ensemble checkpoints with strict architecture validation."""
    if len(model_paths) < 2:
        raise ValueError("joint ensemble checkpoint mode requires at least two model checkpoints.")
    missing_paths = [Path(path) for path in model_paths if not Path(path).exists()]
    if missing_paths:
        raise FileNotFoundError(f"Model checkpoint path(s) not found: {missing_paths}")

    resolved_device = torch.device(device)
    models: list[torch.nn.Module] = []
    for model_path in model_paths:
        model = build_model(
            timesteps=timesteps,
            num_features=num_features,
            num_targets=num_targets,
            n_lstm=n_lstm,
            lstm_hidden=lstm_hidden,
            lstm_dropout=lstm_dropout,
            n_fc=n_fc,
            fc_hidden=fc_hidden,
        )
        state_dict = torch.load(Path(model_path), map_location=resolved_device)
        try:
            model.load_state_dict(state_dict, strict=True)
        except RuntimeError as exc:
            raise ValueError(f"Checkpoint architecture is incompatible with configured model: {model_path}") from exc
        model.to(resolved_device)
        model.eval()
        models.append(model)
    return models


def load_ensemble(device: str | torch.device = "cpu", checkpoint_dir: Path | None = None) -> list[torch.nn.Module]:
    """The ten trained members (checkpoints/model_0 ... model_9) in eval mode.

    Inputs are windows of LOOKBACK + 1 rows with 16 features (the 15 scaled outputs
    and the scaled drum angle); each member predicts the 15 scaled outputs one step ahead.
    """
    root = Path(checkpoint_dir) if checkpoint_dir is not None else paths.CHECKPOINTS
    member_dirs = [root / f"model_{idx}" for idx in range(N_MEMBERS)]
    archs = [json.loads((d / "member_metadata.json").read_text(encoding="utf-8"))["architecture"]
             for d in member_dirs]
    if any(arch != archs[0] for arch in archs):
        raise ValueError(f"Ensemble members in {root} do not share one architecture.")
    arch = archs[0]
    return load_bagged_lstm_ensemble_checkpoints(
        [d / "model.pt" for d in member_dirs],
        timesteps=LOOKBACK + 1,
        num_features=STATE_DIM + 1,
        num_targets=STATE_DIM,
        n_lstm=int(arch["n_lstm"]),
        lstm_hidden=int(arch["lstm_hidden"]),
        lstm_dropout=float(arch["lstm_dropout"]),
        n_fc=int(arch["n_fc"]),
        fc_hidden=tuple(int(v) for v in arch["fc_hidden"]),
        device=device,
    )
