"""Course objectives; view construction is deliberately separate."""

import torch
from torch import Tensor
import torch.nn.functional as F


def _validate(z1: Tensor, z2: Tensor) -> None:
    if z1.ndim != 2 or z1.shape != z2.shape or z1.shape[0] < 2 or z1.shape[1] < 1:
        raise ValueError("Expected matching (batch>=2, features>=1) tensors.")
    if not torch.isfinite(z1).all() or not torch.isfinite(z2).all():
        raise ValueError("Embeddings must be finite.")


def info_nce(z1: Tensor, z2: Tensor, temperature: float = 0.2) -> Tensor:
    """Symmetric SimCLR NT-Xent; normalization happens here, not in the encoder."""
    _validate(z1, z2)
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    n = len(z1)
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    logits = z @ z.T / temperature
    logits = logits.masked_fill(torch.eye(2 * n, device=z.device, dtype=torch.bool),
                                float("-inf"))
    positives = (torch.arange(2 * n, device=z.device) + n) % (2 * n)
    return F.cross_entropy(logits, positives)


def vicreg(z1: Tensor, z2: Tensor, invariance_weight=25.0, variance_weight=25.0,
           covariance_weight=1.0, variance_floor=1.0, epsilon=1e-4
           ) -> tuple[Tensor, dict[str, Tensor]]:
    """VICReg on raw z: MSE + per-coordinate variance floor + off-diagonal covariance."""
    _validate(z1, z2)
    if min(invariance_weight, variance_weight, covariance_weight) < 0:
        raise ValueError("Loss weights must be nonnegative.")
    if variance_floor <= 0 or epsilon <= 0:
        raise ValueError("variance_floor and epsilon must be positive.")
    invariance = F.mse_loss(z1, z2)
    std1 = torch.sqrt(z1.var(dim=0, unbiased=True) + epsilon)
    std2 = torch.sqrt(z2.var(dim=0, unbiased=True) + epsilon)
    variance = (F.relu(variance_floor - std1).mean() +
                F.relu(variance_floor - std2).mean()) / 2

    def off_diagonal_penalty(z):
        centered = z - z.mean(dim=0)
        cov = centered.T @ centered / (len(z) - 1)
        off = cov - torch.diag_embed(cov.diagonal())
        return off.square().sum() / z.shape[1]

    covariance = off_diagonal_penalty(z1) + off_diagonal_penalty(z2)
    loss = (invariance_weight * invariance + variance_weight * variance +
            covariance_weight * covariance)
    return loss, {"invariance": invariance, "variance": variance,
                  "covariance": covariance}
