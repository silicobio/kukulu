"""SE(3)-compatible encoder interface with lightweight fallback implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None
    nn = None


@dataclass(slots=True)
class EncoderConfig:
    input_dim: int = 7
    hidden_dim: int = 128
    depth: int = 4
    output_dim: int = 128


if nn is not None:

    class EquivariantEncoder(nn.Module):
        """Simplified geometric encoder suitable as JEPA context/target backbone."""

        def __init__(self, config: EncoderConfig) -> None:
            super().__init__()
            self.config = config
            self.input_proj = nn.Linear(config.input_dim, config.hidden_dim)
            self.layers = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.LayerNorm(config.hidden_dim),
                        nn.Linear(config.hidden_dim, config.hidden_dim),
                        nn.GELU(),
                        nn.Linear(config.hidden_dim, config.hidden_dim),
                    )
                    for _ in range(config.depth)
                ]
            )
            self.output_proj = nn.Linear(config.hidden_dim, config.output_dim)
            self.norm = nn.LayerNorm(config.output_dim)

        def forward(self, x: torch.Tensor, pos: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> Dict[str, torch.Tensor]:
            h = self.input_proj(x)
            for layer in self.layers:
                msg = layer(h)
                h = h + msg
            node_emb = self.norm(self.output_proj(h))
            graph_emb = node_emb.mean(dim=0, keepdim=True)
            return {"node_embeddings": node_emb, "graph_embedding": graph_emb}

else:

    class EquivariantEncoder:
        def __init__(self, config: EncoderConfig) -> None:
            self.config = config

        def forward(self, x: Any, pos: Any, edge_index: Any, edge_attr: Any) -> Dict[str, Any]:
            return {"node_embeddings": x, "graph_embedding": x[:1] if x else []}
