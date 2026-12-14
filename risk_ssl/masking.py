"""Structured missing-lookback views with matched single-view marginals."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .provenance import canonical_hash

MASK_CONDITIONS = ("shared_mask", "independent_mask")
SCALE_CONDITIONS = ("reference", "common_scale")


def mask_windows(config: dict) -> tuple[int, ...]:
    windows = tuple(config.get("augmentation", {}).get("mask_windows", ()))
    if windows and windows != (5, 60):
        raise ValueError("The structured experiment masks either the 5- or 60-day feature group.")
    return windows


def model_input_dim(feature_columns: list[str], config: dict) -> int:
    return len(feature_columns) + len(mask_windows(config))


def standardize_tensor(raw: Tensor, feature_columns: list[str], scaler: dict) -> Tensor:
    if scaler["features"] != feature_columns or raw.shape[-1] != len(feature_columns):
        raise ValueError("Feature order differs from the training standardizer.")
    mean = raw.new_tensor([scaler["mean"][name] for name in feature_columns])
    scale = raw.new_tensor([scaler["scale"][name] for name in feature_columns])
    if not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid standardizer.")
    return (raw - mean) / scale


def mask_indices(feature_columns: list[str], windows: tuple[int, ...]) -> list[list[int]]:
    return [[feature_columns.index(f"{kind}_{window}")
             for kind in ("mean_return", "vol", "mean_abs_return")] for window in windows]


def masked_input(standardized: Tensor, group_ids: Tensor, feature_columns: list[str],
                 windows: tuple[int, ...]) -> Tensor:
    """ID 0 means clean; 1/2 hide 5/60 days. Zero imputation + explicit group flags."""
    if standardized.ndim != 2 or standardized.shape[1] != len(feature_columns):
        raise ValueError("Unexpected standardized feature dimensions.")
    if group_ids.shape != (len(standardized),) or not windows:
        raise ValueError("One mask ID per row and a nonempty mask configuration are required.")
    group_ids = group_ids.to(standardized.device)
    if group_ids.dtype != torch.long or ((group_ids < 0) | (group_ids > len(windows))).any():
        raise ValueError("Mask IDs are integers 0 (clean) through number of groups.")
    out = standardized.clone()
    flags = []
    for group, indices in enumerate(mask_indices(feature_columns, windows), 1):
        hidden = group_ids == group
        for column in indices:
            out[:, column] = torch.where(hidden, 0.0, out[:, column])
        flags.append(hidden.to(standardized.dtype))
    return torch.cat([out, torch.stack(flags, dim=1)], dim=1)


def clean_input(standardized: Tensor, windows: tuple[int, ...]) -> Tensor:
    if not windows:
        return standardized
    return torch.cat([standardized, standardized.new_zeros((len(standardized), len(windows)))], dim=1)


def mask_schedule(seed: int, epoch: int, rows: int, clean_probability: float) -> tuple[Tensor, Tensor]:
    """Independent draws per original row; regenerate exactly on mid-epoch resume."""
    if not math.isfinite(clean_probability) or not 0 <= clean_probability < 1 or rows < 1:
        raise ValueError("Mask clean probability must be in [0,1); rows must be positive.")
    stream = int(canonical_hash({"seed": seed, "epoch": epoch, "stream": "lookback_mask"})[:15], 16)
    generator = torch.Generator().manual_seed(stream)
    def draw():
        u = torch.rand(rows, generator=generator)
        return torch.where(u < clean_probability, 0, torch.where(u < (1 + clean_probability) / 2, 1, 2))
    return draw(), draw()


def paired_masks(standardized: Tensor, first: Tensor, second: Tensor,
                 feature_columns: list[str], windows: tuple[int, ...], condition: str) -> tuple[Tensor, Tensor]:
    if condition not in MASK_CONDITIONS:
        raise ValueError("Invalid masking condition.")
    return (masked_input(standardized, first, feature_columns, windows),
            masked_input(standardized, first if condition == "shared_mask" else second,
                         feature_columns, windows))
