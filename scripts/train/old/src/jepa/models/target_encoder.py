"""Target encoder wrapper with EMA updates and frozen gradients."""

from __future__ import annotations

from dataclasses import dataclass, field

from .encoders.equivariant_encoder import EncoderConfig, EquivariantEncoder
from ..training.ema import EMAUpdater, MomentumScheduler


@dataclass(slots=True)
class TargetEncoderConfig:
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    base_momentum: float = 0.99
    final_momentum: float = 0.999
    total_steps: int = 100000


class JEPATargetEncoder:
    def __init__(self, config: TargetEncoderConfig) -> None:
        self.encoder = EquivariantEncoder(config.encoder)
        self.ema = EMAUpdater(
            MomentumScheduler(
                base_momentum=config.base_momentum,
                final_momentum=config.final_momentum,
                total_steps=config.total_steps,
            )
        )
        self.requires_grad_(False)

    def requires_grad_(self, mode: bool) -> None:
        for param in getattr(self.encoder, "parameters", lambda: [])():
            param.requires_grad = mode

    def update_from(self, context_encoder, step: int) -> float:
        return self.ema.update(self.encoder, context_encoder, step)

    def __call__(self, *args, **kwargs):
        return self.encoder(*args, **kwargs)
