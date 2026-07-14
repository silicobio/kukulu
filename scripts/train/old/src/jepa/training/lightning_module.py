"""PyTorch Lightning training module for JEPA antibody modeling."""

from __future__ import annotations

try:
    import pytorch_lightning as pl
    import torch
except Exception:  # pragma: no cover
    pl = None
    torch = None

from ..models.encoders.equivariant_encoder import EncoderConfig, EquivariantEncoder
from ..models.predictors.latent_predictor import LatentPredictor
from ..models.target_encoder import JEPATargetEncoder, TargetEncoderConfig
from ..models.losses.jepa_loss import JEPALoss


if pl is not None and torch is not None:

    class JEPALightningModule(pl.LightningModule):
        def __init__(self, lr: float = 1e-4, latent_dim: int = 128) -> None:
            super().__init__()
            self.save_hyperparameters()
            self.context_encoder = EquivariantEncoder(EncoderConfig(output_dim=latent_dim))
            self.target_encoder = JEPATargetEncoder(TargetEncoderConfig(encoder=EncoderConfig(output_dim=latent_dim)))
            self.predictor = LatentPredictor(dim=latent_dim)
            self.jepa_loss = JEPALoss()
            self.lr = lr

        def training_step(self, batch, batch_idx):
            context = self.context_encoder(batch["x"], batch["pos"], batch["edge_index"], batch["edge_attr"])
            with torch.no_grad():
                target = self.target_encoder(batch["x_full"], batch["pos_full"], batch["edge_index_full"], batch["edge_attr_full"])
            pred = self.predictor(context["graph_embedding"])
            loss_dict = self.jepa_loss(pred, target["graph_embedding"])
            self.log("train_loss", loss_dict["total"])
            self.target_encoder.update_from(self.context_encoder, self.global_step)
            return loss_dict["total"]

        def configure_optimizers(self):
            return torch.optim.AdamW(self.parameters(), lr=self.lr)

else:

    class JEPALightningModule:
        def __init__(self, lr: float = 1e-4, latent_dim: int = 128) -> None:
            self.lr = lr
            self.latent_dim = latent_dim
