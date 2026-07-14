"""JEPA latent prediction losses."""

from __future__ import annotations

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


class JEPALoss:
    def __init__(self, vicreg_weight: float = 0.0) -> None:
        self.vicreg_weight = vicreg_weight

    def __call__(self, predicted, target):
        if torch is None:
            return {"mse": 0.0, "cosine": 0.0, "variance": 0.0, "collapse": 0.0, "total": 0.0}

        mse = ((predicted - target) ** 2).mean()
        cosine = 1.0 - torch.nn.functional.cosine_similarity(predicted, target, dim=-1).mean()
        variance = self._variance_regularization(predicted)
        collapse = torch.relu(1.0 - predicted.std(dim=0)).mean()
        vicreg = self._vicreg(predicted, target) * self.vicreg_weight
        total = mse + cosine + variance + collapse + vicreg
        return {"mse": mse, "cosine": cosine, "variance": variance, "collapse": collapse, "vicreg": vicreg, "total": total}

    def _variance_regularization(self, z):
        if torch is None:
            return 0.0
        std = torch.sqrt(z.var(dim=0) + 1e-4)
        return torch.relu(1.0 - std).mean()

    def _vicreg(self, z_a, z_b):
        if torch is None:
            return 0.0
        sim = ((z_a - z_b) ** 2).mean()
        if z_a.shape[0] <= 1:
            return sim
        z_a = z_a - z_a.mean(dim=0, keepdim=True)
        cov = (z_a.T @ z_a) / (z_a.shape[0] - 1)
        off_diag = cov - torch.diag(torch.diag(cov))
        return sim + off_diag.pow(2).mean()
