"""One tabular encoder/projector architecture shared by both SSL objectives."""

from __future__ import annotations

from torch import Tensor, nn


class TabularSSLModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dims=(128, 128), embedding_dim=64,
                 projector_hidden_dim=128, projection_dim=32):
        super().__init__()
        if any(dim <= 0 for dim in [input_dim, *hidden_dims, embedding_dim,
                                   projector_hidden_dim, projection_dim]):
            raise ValueError("All model dimensions must be positive.")
        widths = [input_dim, *hidden_dims, embedding_dim]
        layers = []
        for index, (left, right) in enumerate(zip(widths, widths[1:])):
            layers.append(nn.Linear(left, right))
            if index < len(widths) - 2:
                layers.append(nn.ReLU())
        self.encoder = nn.Sequential(*layers)
        self.projector = nn.Sequential(
            nn.Linear(embedding_dim, projector_hidden_dim),
            nn.ReLU(),
            nn.Linear(projector_hidden_dim, projection_dim),
        )

    def encode(self, x: Tensor) -> Tensor:
        """Frozen downstream probes use h, before the projector."""
        return self.encoder(x)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        h = self.encode(x)
        return {"h": h, "z": self.projector(h)}
