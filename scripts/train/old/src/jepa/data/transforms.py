"""Data transforms including CDR masking."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from random import random
from typing import Iterable, Sequence


@dataclass(slots=True)
class CDRMaskingTransform:
    target_cdrs: Sequence[str] = ("CDR-H3",)
    mask_probability: float = 1.0
    mask_backbone: bool = False

    def __call__(self, graph: object, cdr_mask: Iterable[bool], step: int | None = None) -> object:
        data = deepcopy(graph)
        selected = list(cdr_mask)
        if self.mask_probability < 1.0:
            selected = [flag and (random() <= self._schedule(step)) for flag in selected]

        setattr(data, "mask", selected)
        setattr(data, "visible_mask", [not item for item in selected])
        setattr(data, "target_x", deepcopy(getattr(data, "x")))
        setattr(data, "target_pos", deepcopy(getattr(data, "pos")))

        for idx, masked in enumerate(selected):
            if not masked:
                continue
            if hasattr(data, "x") and data.x[idx]:
                data.x[idx][0] = 0.0
            if self.mask_backbone and hasattr(data, "pos"):
                data.pos[idx] = (0.0, 0.0, 0.0)
        return data

    def _schedule(self, step: int | None) -> float:
        if step is None:
            return self.mask_probability
        return min(1.0, self.mask_probability + 0.001 * step)
