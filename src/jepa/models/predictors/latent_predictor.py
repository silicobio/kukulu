"""JEPA latent predictor."""

from __future__ import annotations

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None
    nn = None


if nn is not None:

    class ResidualMLPBlock(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Linear(dim, dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.net(x)


    class LatentPredictor(nn.Module):
        def __init__(self, dim: int = 128, depth: int = 3) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([ResidualMLPBlock(dim) for _ in range(depth)])
            self.norm = nn.LayerNorm(dim)

        def forward(self, latent: torch.Tensor, node_level: bool = False) -> torch.Tensor:
            out = latent
            for block in self.blocks:
                out = block(out)
            out = self.norm(out)
            if not node_level and out.dim() > 2:
                return out.mean(dim=1)
            return out

else:

    class LatentPredictor:
        def __init__(self, dim: int = 128, depth: int = 3) -> None:
            self.dim = dim
            self.depth = depth

        def forward(self, latent, node_level: bool = False):
            return latent
