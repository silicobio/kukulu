"""Training callbacks."""

from __future__ import annotations

try:
    import pytorch_lightning as pl
except Exception:  # pragma: no cover
    pl = None


if pl is not None:

    class EMAMomentumLoggingCallback(pl.Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if hasattr(pl_module, "target_encoder"):
                momentum = pl_module.target_encoder.ema.scheduler.value(pl_module.global_step)
                pl_module.log("ema_momentum", momentum)

else:

    class EMAMomentumLoggingCallback:
        pass
