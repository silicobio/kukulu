from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from biopandas.pdb import PandasPdb

try:
    from scripts.prepare.sequence import (
        normalize_insertion_code,
        parse_resnum,
        residue_id_in_range,
        residue_id_sort_key,
    )
except ImportError:  # pragma: no cover - execution-context fallback
    from prepare.sequence import (
        normalize_insertion_code,
        parse_resnum,
        residue_id_in_range,
        residue_id_sort_key,
    )


AtomKey = tuple[str, int, str, str]
ResidueKey = tuple[str, int, str]


def _read_pdb(source: str | Path, *, is_content: bool = False) -> PandasPdb:
    if is_content:
        return PandasPdb().read_pdb_from_list(StringIO(str(source)).readlines())
    return PandasPdb().read_pdb(str(source))


def _atom_map(ppdb: PandasPdb) -> dict[AtomKey, np.ndarray]:
    atoms: dict[AtomKey, np.ndarray] = {}
    for row in ppdb.df["ATOM"].itertuples(index=False):
        alt_loc_value = getattr(row, "alt_loc", "")
        if alt_loc_value is None or alt_loc_value != alt_loc_value:
            alt_loc_value = ""
        alt_loc = str(alt_loc_value).strip()
        if alt_loc not in {"", "A"}:
            continue
        key = (
            str(row.chain_id).strip(),
            int(row.residue_number),
            normalize_insertion_code(row.insertion),
            str(row.atom_name).strip(),
        )
        atoms.setdefault(
            key,
            np.asarray([row.x_coord, row.y_coord, row.z_coord], dtype=np.float64),
        )
    return atoms


def _residue_name_map(ppdb: PandasPdb) -> dict[ResidueKey, str]:
    names: dict[ResidueKey, str] = {}
    for row in ppdb.df["ATOM"].itertuples(index=False):
        key = (
            str(row.chain_id).strip(),
            int(row.residue_number),
            normalize_insertion_code(row.insertion),
        )
        names.setdefault(key, str(row.residue_name).strip().upper())
    return names


def _is_cdr(
    residue: ResidueKey,
    h_chain: str,
    l_chain: str,
    cdr_bounds: Mapping[str, list[tuple[Any, Any]]],
) -> bool:
    chain_id, number, insertion = residue
    if chain_id == h_chain:
        role = "h"
    elif chain_id == l_chain:
        role = "l"
    else:
        return False
    residue_id = (number, insertion)
    return any(
        residue_id_in_range(residue_id, parse_resnum(start), parse_resnum(end))
        for start, end in cdr_bounds[role]
    )


def _fit_transform(
    mobile: np.ndarray,
    target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if len(mobile) < 3:
        raise ValueError("At least three framework CA pairs are required for alignment")
    mobile_center = mobile.mean(axis=0)
    target_center = target.mean(axis=0)
    covariance = (mobile - mobile_center).T @ (target - target_center)
    left, _, right_t = np.linalg.svd(covariance)
    if np.linalg.det(left @ right_t) < 0:
        right_t[-1] *= -1
    rotation = left @ right_t
    translation = target_center - mobile_center @ rotation
    return rotation, translation


def _rmsd(
    reference: dict[AtomKey, np.ndarray],
    generated: dict[AtomKey, np.ndarray],
    keys: list[AtomKey],
    rotation: np.ndarray,
    translation: np.ndarray,
) -> float:
    if not keys:
        return float("nan")
    target = np.stack([reference[key] for key in keys])
    mobile = np.stack([generated[key] for key in keys])
    aligned = mobile @ rotation + translation
    return float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=-1))))


def cdr_structure_metrics(
    reference_pdb_path: str | Path,
    generated_pdb: str,
    *,
    h_chain: str,
    l_chain: str,
    cdr_bounds: Mapping[str, list[tuple[Any, Any]]],
) -> dict[str, float | int]:
    """Calculate aligned CDR RMSDs and generated-structure geometry checks."""
    reference_ppdb = _read_pdb(reference_pdb_path)
    generated_ppdb = _read_pdb(generated_pdb, is_content=True)
    reference = _atom_map(reference_ppdb)
    generated = _atom_map(generated_ppdb)
    reference_residue_names = _residue_name_map(reference_ppdb)
    generated_residue_names = _residue_name_map(generated_ppdb)
    shared_keys = set(reference).intersection(generated)

    framework_ca_keys = sorted(
        (
            key
            for key in shared_keys
            if key[0] in {h_chain, l_chain}
            and key[3] == "CA"
            and not _is_cdr(key[:3], h_chain, l_chain, cdr_bounds)
        ),
        key=lambda key: (key[0], *residue_id_sort_key(key[1:3])),
    )
    if len(framework_ca_keys) < 3:
        raise ValueError("Fewer than three shared framework CA atoms were found")
    framework_reference = np.stack([reference[key] for key in framework_ca_keys])
    framework_generated = np.stack([generated[key] for key in framework_ca_keys])
    rotation, translation = _fit_transform(framework_generated, framework_reference)

    common_cdr_keys = [
        key
        for key in shared_keys
        if _is_cdr(key[:3], h_chain, l_chain, cdr_bounds)
    ]
    ca_keys = [key for key in common_cdr_keys if key[3] == "CA"]
    backbone_keys = [
        key for key in common_cdr_keys if key[3] in {"N", "CA", "C", "O"}
    ]
    reference_cdr_keys = {
        key
        for key in reference
        if _is_cdr(key[:3], h_chain, l_chain, cdr_bounds)
    }
    reference_cdr_residues = {
        key[:3]
        for key in reference_cdr_keys
    }
    all_atom_coverage = (
        len(reference_cdr_keys.intersection(generated)) / len(reference_cdr_keys)
        if reference_cdr_keys
        else float("nan")
    )
    identity_match_fraction = (
        sum(
            generated_residue_names.get(residue)
            == reference_residue_names.get(residue)
            for residue in reference_cdr_residues
        )
        / len(reference_cdr_residues)
        if reference_cdr_residues
        else float("nan")
    )
    all_atom_comparable = (
        all_atom_coverage == 1.0
        and identity_match_fraction == 1.0
    )

    framework_ca_rmsd = _rmsd(
        reference,
        generated,
        framework_ca_keys,
        rotation,
        translation,
    )
    cdr_ca_rmsd = _rmsd(reference, generated, ca_keys, rotation, translation)
    cdr_backbone_rmsd = _rmsd(
        reference,
        generated,
        backbone_keys,
        rotation,
        translation,
    )
    cdr_all_atom_rmsd = _rmsd(
        reference,
        generated,
        sorted(reference_cdr_keys) if all_atom_comparable else [],
        rotation,
        translation,
    )

    generated_residues = sorted(
        {key[:3] for key in generated},
        key=lambda key: (key[0], *residue_id_sort_key(key[1:])),
    )
    residue_order = {key: index for index, key in enumerate(generated_residues)}
    peptide_errors = []
    for left, right in zip(generated_residues, generated_residues[1:]):
        if left[0] != right[0]:
            continue
        if not (
            _is_cdr(left, h_chain, l_chain, cdr_bounds)
            or _is_cdr(right, h_chain, l_chain, cdr_bounds)
        ):
            continue
        c_key = (*left, "C")
        n_key = (*right, "N")
        if c_key in generated and n_key in generated:
            distance = np.linalg.norm(generated[c_key] - generated[n_key])
            peptide_errors.append(distance - 1.329)
    peptide_bond_rmse = (
        float(np.sqrt(np.mean(np.square(peptide_errors))))
        if peptide_errors
        else float("nan")
    )

    cdr_generated = [
        (key, coordinate)
        for key, coordinate in generated.items()
        if _is_cdr(key[:3], h_chain, l_chain, cdr_bounds)
    ]
    framework_generated = [
        (key, coordinate)
        for key, coordinate in generated.items()
        if not _is_cdr(key[:3], h_chain, l_chain, cdr_bounds)
    ]
    clash_count = 0
    for cdr_key, cdr_coordinate in cdr_generated:
        for framework_key, framework_coordinate in framework_generated:
            if (
                cdr_key[0] == framework_key[0]
                and abs(
                    residue_order[cdr_key[:3]]
                    - residue_order[framework_key[:3]]
                )
                <= 1
            ):
                continue
            if np.linalg.norm(cdr_coordinate - framework_coordinate) < 1.5:
                clash_count += 1

    return {
        "framework_ca_rmsd": framework_ca_rmsd,
        "cdr_ca_rmsd": cdr_ca_rmsd,
        "cdr_backbone_rmsd": cdr_backbone_rmsd,
        "cdr_all_atom_rmsd": cdr_all_atom_rmsd,
        "cdr_all_atom_coverage": all_atom_coverage,
        "cdr_identity_match_fraction": identity_match_fraction,
        "cdr_peptide_bond_rmse": peptide_bond_rmse,
        "cdr_clash_count": clash_count,
    }
