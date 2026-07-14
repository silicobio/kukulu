"""Binding affinity head with regression/ranking/contrastive objectives."""

from __future__ import annotations

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None
    nn = None


if nn is not None:

    class AffinityHead(nn.Module):
        def __init__(self, input_dim: int = 128) -> None:
            super().__init__()
            self.mlp = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, input_dim), nn.GELU(), nn.Linear(input_dim, 1))

        def forward(self, latent: torch.Tensor) -> torch.Tensor:
            return self.mlp(latent).squeeze(-1)

        def regression_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            return ((pred - target) ** 2).mean()

        def ranking_loss(self, pos_pred: torch.Tensor, neg_pred: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
            return torch.relu(margin - (pos_pred - neg_pred)).mean()

        def contrastive_loss(self, embeddings: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
            sims = torch.matmul(embeddings, embeddings.transpose(-1, -2)) / temperature
            mask = labels.unsqueeze(0) == labels.unsqueeze(1)
            logits = sims - sims.max(dim=-1, keepdim=True).values
            exp = torch.exp(logits)
            num = (exp * mask).sum(dim=-1)
            den = exp.sum(dim=-1)
            return -(torch.log((num + 1e-8) / (den + 1e-8))).mean()

else:

    class AffinityHead:
        def __init__(self, input_dim: int = 128) -> None:
            self.input_dim = input_dim

        def forward(self, latent):
            return 0.0
