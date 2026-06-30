"""EMA helpers for JEPA target encoder updates."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class MomentumScheduler:
    base_momentum: float = 0.99
    final_momentum: float = 0.999
    total_steps: int = 100000

    def value(self, step: int) -> float:
        if self.total_steps <= 0:
            return self.final_momentum
        alpha = min(1.0, max(0.0, step / self.total_steps))
        return self.base_momentum + (self.final_momentum - self.base_momentum) * alpha


class EMAUpdater:
    def __init__(self, momentum_scheduler: MomentumScheduler | None = None) -> None:
        self.scheduler = momentum_scheduler or MomentumScheduler()

    def update(self, target_model, source_model, step: int) -> float:
        momentum = self.scheduler.value(step)
        target_params = getattr(target_model, "parameters", lambda: [])()
        source_params = getattr(source_model, "parameters", lambda: [])()
        for target, source in zip(target_params, source_params):
            target.data = target.data * momentum + source.data * (1.0 - momentum)
        return momentum
