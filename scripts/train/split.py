from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from openpyxl import load_workbook
from torch.utils.data import Subset

try:
    from scripts.convert.atom37_torch import load_pdb_as_tensor
except ImportError:  # pragma: no cover - execution-context fallback
    from convert.atom37_torch import load_pdb_as_tensor


THREE_TO_ONE = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}


@dataclass(frozen=True)
class StructuralSample:
    sample_key: str
    pdb_id: str
    h_chain_seq: str
    l_chain_seq: str


def canonical_pdb_id(value: str) -> str:
    stem = Path(str(value)).stem.lower()
    for suffix in ("_prepared", "_masked", "_generated"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    stem = stem.split("__", 1)[0]
    if stem.startswith("pdb") and len(stem) == 7:
        stem = stem[3:]
    return stem


def _chain_ids_from_sample_key(sample_key: str) -> tuple[str, str]:
    fields = sample_key.split("__")
    if len(fields) < 2 or len(fields[1]) != 2:
        raise ValueError(
            f"Cannot infer heavy/light chain IDs from sample key {sample_key!r}; "
            "expected '<pdb>__<HL>__<antigen>'."
        )
    return fields[1][0], fields[1][1]


def _sequence_for_chain(residue_info: Sequence[Mapping[str, Any]], chain_id: str) -> str:
    return "".join(
        THREE_TO_ONE.get(str(residue["residue_name"]).strip().upper(), "X")
        for residue in residue_info
        if str(residue["chain_id"]).strip() == chain_id
    )


def sample_from_prepared_pdb(path: str | Path) -> StructuralSample:
    prepared_path = Path(path)
    sample_key = prepared_path.stem.removesuffix("_prepared")
    h_chain, l_chain = _chain_ids_from_sample_key(sample_key)
    _, _, residue_info = load_pdb_as_tensor(str(prepared_path))
    h_sequence = _sequence_for_chain(residue_info, h_chain)
    l_sequence = _sequence_for_chain(residue_info, l_chain)
    if not h_sequence or not l_sequence:
        raise ValueError(f"Missing antibody chain sequence in {prepared_path}")
    return StructuralSample(
        sample_key=sample_key,
        pdb_id=canonical_pdb_id(sample_key),
        h_chain_seq=h_sequence,
        l_chain_seq=l_sequence,
    )


def load_benchmark_references(path: str | Path) -> list[StructuralSample]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    worksheet = workbook["Reference PDBs"]
    rows = worksheet.iter_rows(values_only=True)
    header = next(rows)
    columns = {name: index for index, name in enumerate(header)}
    required = {"pdb_id", "h_chain_seq", "l_chain_seq"}
    missing = required - set(columns)
    if missing:
        raise ValueError(f"Reference PDBs sheet is missing columns: {sorted(missing)}")

    references = []
    for row in rows:
        pdb_id = row[columns["pdb_id"]]
        if pdb_id is None:
            continue
        references.append(
            StructuralSample(
                sample_key=str(pdb_id),
                pdb_id=canonical_pdb_id(str(pdb_id)),
                h_chain_seq=str(row[columns["h_chain_seq"]] or "").strip().upper(),
                l_chain_seq=str(row[columns["l_chain_seq"]] or "").strip().upper(),
            )
        )
    workbook.close()
    return references


def _levenshtein_distance(first: str, second: str) -> int:
    """Calculate edit distance with Myers' bit-vector algorithm."""
    if len(first) > len(second):
        first, second = second, first
    pattern_length = len(first)
    if pattern_length == 0:
        return len(second)

    equality_masks: dict[str, int] = {}
    for index, character in enumerate(first):
        equality_masks[character] = equality_masks.get(character, 0) | (1 << index)

    bit_mask = (1 << pattern_length) - 1
    high_bit = 1 << (pattern_length - 1)
    positive = bit_mask
    negative = 0
    distance = pattern_length

    for character in second:
        equal = equality_masks.get(character, 0)
        combined = equal | negative
        horizontal = (((equal & positive) + positive) ^ positive) | equal
        positive_horizontal = negative | ~(horizontal | positive)
        negative_horizontal = positive & horizontal
        if positive_horizontal & high_bit:
            distance += 1
        elif negative_horizontal & high_bit:
            distance -= 1
        positive_horizontal = ((positive_horizontal << 1) | 1) & bit_mask
        negative_horizontal = (negative_horizontal << 1) & bit_mask
        positive = (negative_horizontal | ~(combined | positive_horizontal)) & bit_mask
        negative = positive_horizontal & combined

    return distance


def sequence_identity(first: str, second: str) -> float:
    """Return conservative global identity based on normalized edit distance."""
    first = first.strip().upper()
    second = second.strip().upper()
    if not first or not second:
        return 0.0
    distance = _levenshtein_distance(first, second)
    return 1.0 - distance / max(len(first), len(second))


def antibody_identity(first: StructuralSample, second: StructuralSample) -> float:
    return max(
        sequence_identity(first.h_chain_seq, second.h_chain_seq),
        sequence_identity(first.l_chain_seq, second.l_chain_seq),
    )


def _matches_benchmark(
    sample: StructuralSample,
    references: Sequence[StructuralSample],
    identity_threshold: float,
) -> bool:
    return any(
        sample.pdb_id == reference.pdb_id
        or antibody_identity(sample, reference) >= identity_threshold
        for reference in references
    )


def leakage_safe_split(
    dataset,
    benchmark_references: Sequence[StructuralSample],
    *,
    validation_fraction: float = 0.1,
    benchmark_identity_threshold: float = 0.95,
    seed: int = 1337,
) -> tuple[Subset, Subset, dict[str, Any]]:
    """Split by PDB/sequence groups after excluding benchmark homologs."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    if not 0.0 < benchmark_identity_threshold <= 1.0:
        raise ValueError("benchmark_identity_threshold must be in (0, 1]")

    samples = [sample_from_prepared_pdb(pair[0]) for pair in dataset.pairs]
    excluded_indices = {
        index
        for index, sample in enumerate(samples)
        if _matches_benchmark(sample, benchmark_references, benchmark_identity_threshold)
    }
    eligible = [index for index in range(len(samples)) if index not in excluded_indices]

    parent = {index: index for index in eligible}

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parent[second_root] = first_root

    pdb_groups: dict[str, int] = {}
    sequence_groups: dict[tuple[str, str], int] = {}
    for index in eligible:
        sample = samples[index]
        sequence_key = (sample.h_chain_seq, sample.l_chain_seq)
        if sample.pdb_id in pdb_groups:
            union(index, pdb_groups[sample.pdb_id])
        else:
            pdb_groups[sample.pdb_id] = index
        if sequence_key in sequence_groups:
            union(index, sequence_groups[sequence_key])
        else:
            sequence_groups[sequence_key] = index

    groups: dict[int, list[int]] = {}
    for index in eligible:
        groups.setdefault(find(index), []).append(index)
    if len(groups) < 2:
        raise ValueError(
            "At least two independent non-benchmark PDB/sequence groups are "
            "required for leakage-safe train/validation splitting"
        )

    ordered_groups = sorted(
        groups.values(),
        key=lambda group: hashlib.sha256(
            f"{seed}:{','.join(samples[index].sample_key for index in sorted(group))}".encode()
        ).hexdigest(),
    )
    validation_target = max(1, round(validation_fraction * len(eligible)))
    validation_indices: list[int] = []
    while len(validation_indices) < validation_target and len(ordered_groups) > 1:
        validation_indices.extend(ordered_groups.pop(0))
    training_indices = [index for group in ordered_groups for index in group]

    training_samples = [samples[index] for index in training_indices]
    validation_samples = [samples[index] for index in validation_indices]
    excluded_samples = [samples[index] for index in sorted(excluded_indices)]
    manifest = {
        "version": 1,
        "method": "pdb-and-exact-antibody-sequence-grouped",
        "seed": seed,
        "validation_fraction": validation_fraction,
        "benchmark_identity_threshold": benchmark_identity_threshold,
        "training_samples": [asdict(sample) for sample in training_samples],
        "validation_samples": [asdict(sample) for sample in validation_samples],
        "excluded_benchmark_samples": [asdict(sample) for sample in excluded_samples],
        "benchmark_references": [asdict(sample) for sample in benchmark_references],
    }
    return (
        Subset(dataset, sorted(training_indices)),
        Subset(dataset, sorted(validation_indices)),
        manifest,
    )


def assert_checkpoint_is_leakage_safe(
    checkpoint: Mapping[str, Any],
    benchmark_samples: Iterable[StructuralSample],
    *,
    benchmark_identity_threshold: float = 0.95,
) -> None:
    if (
        not math.isfinite(benchmark_identity_threshold)
        or not 0.0 < benchmark_identity_threshold <= 1.0
    ):
        raise ValueError("benchmark_identity_threshold must be in (0, 1]")

    provenance = checkpoint.get("data_provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("Checkpoint does not contain data_provenance")

    recorded_threshold = float(
        provenance.get("benchmark_identity_threshold", benchmark_identity_threshold)
    )
    if not math.isfinite(recorded_threshold) or not 0.0 < recorded_threshold <= 1.0:
        raise ValueError("Checkpoint data_provenance has an invalid identity threshold")
    if recorded_threshold > benchmark_identity_threshold:
        raise ValueError(
            "Checkpoint provenance used a looser benchmark identity threshold "
            f"({recorded_threshold:.3f}) than the required policy "
            f"({benchmark_identity_threshold:.3f})"
        )
    training_samples = [
        StructuralSample(**sample)
        for sample in provenance.get("training_samples", [])
    ]
    if not training_samples:
        raise ValueError("Checkpoint data_provenance has no training samples")

    for benchmark in benchmark_samples:
        for training in training_samples:
            identity = antibody_identity(benchmark, training)
            if (
                benchmark.pdb_id == training.pdb_id
                or identity >= benchmark_identity_threshold
            ):
                raise ValueError(
                    f"Benchmark {benchmark.pdb_id} overlaps training sample "
                    f"{training.sample_key} (maximum chain identity={identity:.3f}, "
                    f"threshold={benchmark_identity_threshold:.3f})"
                )
