"""Raw and directional diagnostics; normalization can hide scale stored in norms."""

import math

import torch
from torch import Tensor
import torch.nn.functional as F

from .configuration import DEFAULT_SEED, validate_seed


def _spectrum(x: Tensor) -> dict:
    centered = x - x.mean(dim=0)
    eigenvalues = torch.linalg.svdvals(centered).square() / (len(x) - 1)
    # Include zero directions when there are more coordinates than observations.
    eigenvalues = F.pad(eigenvalues, (0, x.shape[1] - len(eigenvalues)))
    total = eigenvalues.sum()
    zero = bool(total <= 1e-24)
    p = eigenvalues / total if not zero else torch.zeros_like(eigenvalues)
    positive = p[p > 0]
    return {
        "covariance_eigenvalues": eigenvalues.tolist(),
        "covariance_trace": float(total),
        "effective_rank_cov": float(torch.exp(-(positive * positive.log()).sum())) if not zero else 0.0,
        "participation_ratio": float(1 / p.square().sum()) if not zero else 0.0,
        "stable_rank": float(1 / p.max()) if not zero else 0.0,
        "top_eigenvalue_fraction": float(p.max()),
        "top_five_eigenvalue_fraction": float(p[:5].sum()),
        "zero_variance": zero,
    }


@torch.no_grad()
def describe_features(features: Tensor, seed: int = DEFAULT_SEED) -> dict:
    validate_seed(seed)
    if features.ndim != 2 or len(features) < 2 or features.shape[1] < 1:
        raise ValueError("Expected a (batch>=2, features>=1) tensor.")
    if not torch.isfinite(features).all():
        raise ValueError("Nonfinite features.")
    # Statistics are small; CPU float64 also works when embeddings came from MPS.
    x = features.detach().cpu().double()
    spectrum = _spectrum(x)
    normalized = F.normalize(x, dim=1)
    norms = x.norm(dim=1)
    coordinate_std = x.std(dim=0, unbiased=False)
    variable = coordinate_std > 1e-12
    if int(variable.sum()) >= 2:
        correlation = torch.corrcoef(x[:, variable].T).clamp(-1, 1)
        off = ~torch.eye(len(correlation), dtype=torch.bool)
        mean_correlation = float(correlation[off].abs().mean())
    else:
        mean_correlation = None
    valid = normalized[norms > 1e-12]
    pairwise_cosine = None
    uniformity = None
    if len(valid) >= 2:
        n = len(valid)
        pairwise_cosine = float((valid.sum(dim=0).square().sum() - n) / (n * (n - 1)))
        generator = torch.Generator().manual_seed(seed)
        first = torch.randint(n, (4096,), generator=generator)
        second = torch.randint(n - 1, (4096,), generator=generator)
        second += second >= first  # Distinct observations; pairs sampled with replacement.
        squared_distance = (valid[first] - valid[second]).square().sum(dim=1)
        uniformity = float(torch.logsumexp(-2 * squared_distance, dim=0) - math.log(4096))
    return {
        "raw_covariance_trace": spectrum["covariance_trace"],
        "raw_std_mean": float(coordinate_std.mean()),
        "normalized_std_mean": float(normalized.std(dim=0, unbiased=False).mean()),
        "norm_mean": float(norms.mean()),
        "norm_std": float(norms.std(unbiased=False)),
        "norm_min": float(norms.min()), "norm_max": float(norms.max()),
        "effective_rank_cov": spectrum["effective_rank_cov"],
        "zero_raw_variance": spectrum["zero_variance"],
        "raw_spectrum": spectrum,
        "normalized_spectrum": _spectrum(normalized),
        "coordinate_std": coordinate_std.tolist(),
        "near_constant_coordinate_fraction": float((coordinate_std <= 1e-6).double().mean()),
        "near_constant_coordinate_std_threshold": 1e-6,
        "mean_absolute_coordinate_correlation": mean_correlation,
        "mean_pairwise_cosine": pairwise_cosine,
        "uniformity_log_mean_exp_neg_two_squared_distance": uniformity,
        "uniformity_pairs": 4096 if uniformity is not None else 0,
        "uniformity_seed": seed,
        "effective_rank_convention": "entropy of normalized squared centered singular values",
        "interpretation": "Geometry diagnostics; low rank can reflect useful structure, and high rank can reflect noise.",
    }
