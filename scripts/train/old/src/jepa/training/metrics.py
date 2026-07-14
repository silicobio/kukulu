"""Training and validation metrics."""

from __future__ import annotations

from math import sqrt
from typing import Iterable, Sequence, Tuple


def rmsd(coords_a: Sequence[Tuple[float, float, float]], coords_b: Sequence[Tuple[float, float, float]]) -> float:
    if len(coords_a) != len(coords_b) or not coords_a:
        return 0.0
    squared = []
    for a, b in zip(coords_a, coords_b):
        squared.append((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)
    return sqrt(sum(squared) / len(squared))


def sequence_recovery(pred: Iterable[str], target: Iterable[str]) -> float:
    pred_list = list(pred)
    target_list = list(target)
    if not pred_list or len(pred_list) != len(target_list):
        return 0.0
    correct = sum(1 for p, t in zip(pred_list, target_list) if p == t)
    return correct / len(pred_list)


def interface_contact_recovery(pred_contacts: Iterable[bool], true_contacts: Iterable[bool]) -> float:
    pred_list = list(pred_contacts)
    true_list = list(true_contacts)
    if not true_list or len(pred_list) != len(true_list):
        return 0.0
    true_positive = sum(1 for p, t in zip(pred_list, true_list) if p and t)
    possible = sum(1 for item in true_list if item)
    if possible == 0:
        return 1.0
    return true_positive / possible
