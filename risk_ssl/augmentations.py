"""Coherent common-amplitude transformations, applied before standardization.

The reference and common_scale conditions have identical single-view marginals.
Only the positive-pair scale coupling differs: shared versus independently drawn.
Reference views are deliberately identical, not a claim of useful general-purpose SSL.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def apply_common_scale(raw: Tensor, log_scale: Tensor, feature_columns: list[str],
                       scaling_rules: dict) -> Tensor:
    """Transform one financial row per observation using its known scaling rules."""
    if raw.ndim != 2 or raw.shape[1] != len(feature_columns):
        raise ValueError("Feature matrix and column names disagree.")
    if log_scale.shape != (len(raw),):
        raise ValueError("One log scale per observation is required.")
    if not torch.isfinite(raw).all() or not torch.isfinite(log_scale).all():
        raise ValueError("Transformation inputs must be finite.")
    out = raw.clone()
    amplitude = log_scale.exp()
    for column, name in enumerate(feature_columns):
        rule = scaling_rules[name]["under_common_positive_return_scaling"]
        if rule == "multiply_by_a":
            out[:, column] = raw[:, column] * amplitude
        elif rule == "add_log_a":
            out[:, column] = raw[:, column] + log_scale
        elif rule != "unchanged":
            raise ValueError(f"Unknown common-amplitude scaling rule for {name}: {rule}")
    return out


def paired_views(raw: Tensor, date_ids: Tensor, feature_columns: list[str],
                 scaling_rules: dict, standardizer_state: dict, augmentation: str,
                 log_scale_bound: float = math.log(2), generator=None,
                 log_scale_pair: tuple[Tensor, Tensor] | None = None
                 ) -> tuple[Tensor, Tensor, dict]:
    """Keep each date's common perturbation identical across its industry rows.

    Scale draws use the CPU generator on every device. Both conditions consume two
    sets of random draws so matched seeds keep first-view scales and batch orders
    comparable. This is not a statement about the unobserved future target.
    """
    if augmentation not in {"reference", "common_scale"}:
        raise ValueError("augmentation must be reference or common_scale.")
    if not math.isfinite(log_scale_bound) or log_scale_bound <= 0:
        raise ValueError("log_scale_bound must be finite and positive.")
    if date_ids.shape != (len(raw),):
        raise ValueError("One date identifier per observation is required.")
    if standardizer_state["features"] != feature_columns:
        raise ValueError("Standardizer feature order mismatch.")
    if log_scale_pair is None:
        _, inverse = torch.unique(date_ids.detach().cpu(), sorted=True, return_inverse=True)
        n_dates = int(inverse.max()) + 1
        first = (2 * torch.rand(n_dates, generator=generator) - 1) * log_scale_bound
        independent = (2 * torch.rand(n_dates, generator=generator) - 1) * log_scale_bound
        row_first, row_independent = first[inverse], independent[inverse]
    else:
        # Training supplies an epoch-wide date schedule so a date split over
        # several minibatches still receives one coherent amplitude per view.
        row_first, row_independent = log_scale_pair
        if row_first.shape != (len(raw),) or row_independent.shape != (len(raw),):
            raise ValueError("Scheduled scales must have one entry per observation.")
    row_second = row_first if augmentation == "reference" else row_independent
    s1 = row_first.to(device=raw.device, dtype=raw.dtype)
    s2 = row_second.to(device=raw.device, dtype=raw.dtype)
    x1 = apply_common_scale(raw, s1, feature_columns, scaling_rules)
    x2 = apply_common_scale(raw, s2, feature_columns, scaling_rules)
    mean = raw.new_tensor([standardizer_state["mean"][name] for name in feature_columns])
    scale = raw.new_tensor([standardizer_state["scale"][name] for name in feature_columns])
    if not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid standardizer.")
    return (x1 - mean) / scale, (x2 - mean) / scale, {
        "mean_absolute_log_scale_difference": float((s2 - s1).abs().mean()),
        "log_scale_1": s1,
        "log_scale_2": s2,
    }
