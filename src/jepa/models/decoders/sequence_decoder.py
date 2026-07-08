"""Sequence decoder conditioned on latent JEPA embeddings."""

from __future__ import annotations

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None
    nn = None


if nn is not None:

    class SequenceDecoder(nn.Module):
        def __init__(self, latent_dim: int = 128, vocab_size: int = 21, depth: int = 3, nhead: int = 4) -> None:
            super().__init__()
            layer = nn.TransformerEncoderLayer(d_model=latent_dim, nhead=nhead, batch_first=True)
            self.transformer = nn.TransformerEncoder(layer, num_layers=depth)
            self.pos_emb = nn.Embedding(1024, latent_dim)
            self.out = nn.Linear(latent_dim, vocab_size)

        def forward(self, latent: torch.Tensor, masked_positions: torch.Tensor) -> torch.Tensor:
            seq_len = masked_positions.shape[-1]
            pos = torch.arange(seq_len, device=latent.device)
            tokens = latent.unsqueeze(1).repeat(1, seq_len, 1) + self.pos_emb(pos)
            hidden = self.transformer(tokens)
            return self.out(hidden)

        def sample(self, logits: torch.Tensor, top_k: int = 5, temperature: float = 1.0) -> torch.Tensor:
            scaled = logits / max(temperature, 1e-6)
            values, indices = torch.topk(scaled, k=min(top_k, scaled.shape[-1]), dim=-1)
            probs = torch.softmax(values, dim=-1)
            sampled = torch.multinomial(probs.view(-1, probs.shape[-1]), 1).view(*probs.shape[:-1], 1)
            return indices.gather(-1, sampled).squeeze(-1)

else:
    import random

    class SequenceDecoder:
        def __init__(self, latent_dim: int = 128, vocab_size: int = 21, depth: int = 3, nhead: int = 4) -> None:
            self.vocab_size = vocab_size

        def forward(self, latent, masked_positions):
            seq_len = len(masked_positions)
            return [[0.0] * self.vocab_size for _ in range(seq_len)]

        def sample(self, logits, top_k: int = 5, temperature: float = 1.0):
            upper = min(self.vocab_size, max(1, top_k))
            return [random.randint(0, upper - 1) for _ in logits]
