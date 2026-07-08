"""Candidate ranking utilities."""

from __future__ import annotations

from typing import Iterable, List, Mapping


def rank_candidates(candidates: Iterable[Mapping]) -> List[Mapping]:
    return sorted(candidates, key=lambda c: float(c.get("affinity", 0.0)), reverse=True)
