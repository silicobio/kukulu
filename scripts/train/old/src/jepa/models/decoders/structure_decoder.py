"""Equivariant-style structure decoder with iterative refinement hooks."""

from __future__ import annotations
from typing import Dict

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None
    nn = None


if nn is not None:

    class StructureDecoder(nn.Module):
        def __init__(self, latent_dim: int = 128, refinement_steps: int = 3) -> None:
            super().__init__()
            self.refinement_steps = refinement_steps
            self.backbone = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, latent_dim), nn.GELU())
            self.torsion_head = nn.Linear(latent_dim, 7)
            self.coord_head = nn.Linear(latent_dim, 3)

        def forward(self, latent: torch.Tensor, init_coords: torch.Tensor) -> Dict[str, torch.Tensor]:
            hidden = self.backbone(latent)
            torsions = self.torsion_head(hidden)
            coords = init_coords
            for _ in range(self.refinement_steps):
                coords = coords + self.coord_head(hidden)
            return {"torsions": torsions, "coordinates": coords}

else:

    class StructureDecoder:
        def __init__(self, latent_dim: int = 128, refinement_steps: int = 3) -> None:
            self.refinement_steps = refinement_steps

        def forward(self, latent, init_coords):
            return {"torsions": latent, "coordinates": init_coords}
