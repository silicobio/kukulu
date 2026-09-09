from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

try:
    from scripts.convert.atom37_torch import (
        AA_TO_INDEX,
        AMINO_ACIDS,
        ATOM_INDEX_MAP,
        BACKBONE_ATOMS,
        RESIDUE_ATOMS,
        coords_tensor_to_pdb,
        load_pdb_as_tensor,
    )
except ImportError:  # pragma: no cover - execution-context fallback
    from convert.atom37_torch import (
        AA_TO_INDEX,
        AMINO_ACIDS,
        ATOM_INDEX_MAP,
        BACKBONE_ATOMS,
        RESIDUE_ATOMS,
        coords_tensor_to_pdb,
        load_pdb_as_tensor,
    )


TensorDict = Dict[str, torch.Tensor]


def _build_residue_allowed_atom_mask() -> torch.Tensor:
    allowed = torch.zeros((len(AMINO_ACIDS), len(ATOM_INDEX_MAP)), dtype=torch.float32)
    for aa_idx, aa_name in enumerate(AMINO_ACIDS):
        atom_set = RESIDUE_ATOMS.get(aa_name, set())
        for atom_name in atom_set:
            atom_idx = ATOM_INDEX_MAP.get(atom_name)
            if atom_idx is not None:
                allowed[aa_idx, atom_idx] = 1.0
    return allowed


RESIDUE_ALLOWED_ATOM_MASK = _build_residue_allowed_atom_mask()


def _sample_key_from_filename(path: Path) -> str:
    stem = path.stem
    if stem.endswith("_prepared"):
        return stem[:-9]
    if stem.endswith("_masked"):
        return stem[:-7]
    return stem


def _residue_key(info: Dict[str, Any]) -> Tuple[str, int, str]:
    insertion = info.get("insertion", "")
    if insertion is None or insertion != insertion:
        insertion = ""
    return (
        str(info["chain_id"]).strip(),
        int(info["residue_number"]),
        str(insertion).strip().upper(),
    )


def _normalize_residue_name(name: str) -> str:
    normalized = str(name).strip().upper()
    return normalized if normalized in AA_TO_INDEX else "UNK"


def _deduplicate_residue_entries(
    coords: torch.Tensor,
    atom_mask: torch.Tensor,
    residue_info: List[Dict[str, Any]],
) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, Any]]]:
    """Drop duplicate residue identifiers while preserving first occurrence order."""
    seen: set[Tuple[str, int, str]] = set()
    keep_indices: List[int] = []
    for idx, meta in enumerate(residue_info):
        key = _residue_key(meta)
        if key in seen:
            continue
        seen.add(key)
        keep_indices.append(idx)

    if len(keep_indices) == len(residue_info):
        return coords, atom_mask, residue_info

    index_tensor = torch.tensor(keep_indices, dtype=torch.long, device=coords.device)
    dedup_coords = coords.index_select(0, index_tensor)
    dedup_atom_mask = atom_mask.index_select(0, index_tensor)
    dedup_info = [residue_info[i] for i in keep_indices]
    return dedup_coords, dedup_atom_mask, dedup_info


def _select_atom_subset(coords: torch.Tensor, atom_mask: torch.Tensor, atom_names: Tuple[str, ...]) -> Tuple[torch.Tensor, torch.Tensor]:
    indices = torch.tensor([ATOM_INDEX_MAP[name] for name in atom_names], device=coords.device, dtype=torch.long)
    return coords.index_select(2, indices), atom_mask.index_select(2, indices)


def _build_paired_file_index(prepped_dir: Path, masked_dir: Path) -> Tuple[List[Tuple[Path, Path]], List[str]]:
    prepped = {
        _sample_key_from_filename(path): path
        for path in sorted(prepped_dir.glob("*_prepared.pdb"))
    }
    masked = {
        _sample_key_from_filename(path): path
        for path in sorted(masked_dir.glob("*_masked.pdb"))
    }

    shared = sorted(set(prepped).intersection(masked))
    skipped = sorted(set(prepped).symmetric_difference(masked))
    pairs = [(prepped[k], masked[k]) for k in shared]
    return pairs, skipped


def align_prepped_and_masked(
    prepped_coords: torch.Tensor,
    prepped_atom_mask: torch.Tensor,
    prepped_info: List[Dict[str, Any]],
    masked_coords: torch.Tensor,
    masked_atom_mask: torch.Tensor,
    masked_info: List[Dict[str, Any]],
    expected_cdr_keys: set[Tuple[str, int, str]] | None = None,
    return_alignment_stats: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Dict[str, Any]]] | Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    List[Dict[str, Any]],
    Dict[str, int],
]:
    """
    Align masked residues to prepped residue order.

    Returns:
        context_coords: [L, 37, 3] with missing CDR entries zeroed
        context_atom_mask: [L, 37] with missing CDR entries zeroed
        cdr_mask: [L] True for residues removed by masking
        residue_info: metadata in prepped order
    """
    # Keep prepared residues unchanged so target/context lengths remain aligned.
    # Only deduplicate masked residues to avoid ambiguous key lookups.
    original_masked_len = len(masked_info)
    masked_coords, masked_atom_mask, masked_info = _deduplicate_residue_entries(
        masked_coords,
        masked_atom_mask,
        masked_info,
    )
    masked_duplicates_removed = original_masked_len - len(masked_info)

    prepped_keys = [_residue_key(meta) for meta in prepped_info]
    masked_keys = [_residue_key(meta) for meta in masked_info]

    prepped_key_set = set(prepped_keys)
    unexpected_masked = set(masked_keys) - prepped_key_set
    if unexpected_masked:
        raise ValueError(
            f"Masked structure contains residues absent from prepared structure: "
            f"{sorted(unexpected_masked)}"
        )

    masked_index = {key: i for i, key in enumerate(masked_keys)}
    missing_keys = prepped_key_set - set(masked_keys)
    if expected_cdr_keys is not None:
        expected_cdr_keys = set(expected_cdr_keys)
        if missing_keys != expected_cdr_keys:
            missing_expected = expected_cdr_keys - missing_keys
            unexpected_missing = missing_keys - expected_cdr_keys
            raise ValueError(
                "Prepared/masked residue difference does not match the requested CDR mask "
                f"(present CDR residues={sorted(missing_expected)}, "
                f"unexpected missing residues={sorted(unexpected_missing)})"
            )

    context_coords = torch.zeros_like(prepped_coords)
    context_atom_mask = torch.zeros_like(prepped_atom_mask)
    cdr_mask = torch.zeros(prepped_coords.shape[0], dtype=torch.bool)
    residue_name_mismatches = 0

    for i, meta in enumerate(prepped_info):
        key = _residue_key(meta)
        masked_i = masked_index.get(key)
        if masked_i is None:
            cdr_mask[i] = True
        else:
            prepared_name = _normalize_residue_name(meta.get("residue_name", "UNK"))
            masked_name = _normalize_residue_name(masked_info[masked_i].get("residue_name", "UNK"))
            if prepared_name != masked_name:
                # Treat mismatched residue identities as masked so noisy labels
                # do not corrupt context features.
                residue_name_mismatches += 1
                cdr_mask[i] = True
                continue
            context_coords[i] = masked_coords[masked_i]
            context_atom_mask[i] = masked_atom_mask[masked_i]

    if return_alignment_stats:
        alignment_stats = {
            "masked_duplicates_removed": int(masked_duplicates_removed),
            "residue_name_mismatches": int(residue_name_mismatches),
            "masked_positions_total": int(cdr_mask.sum().item()),
        }
        return context_coords, context_atom_mask, cdr_mask, prepped_info, alignment_stats
    return context_coords, context_atom_mask, cdr_mask, prepped_info


def build_single_masked_batch(
    masked_pdb_path: str | Path,
    prepped_dir: str | Path,
    device: torch.device | str,
) -> Dict[str, Any]:
    """
    Build a model-ready batch for one masked PDB sample.

    This avoids dataset coupling during inference and only requires the
    masked structure path plus its paired prepped structure directory.
    """
    masked_pdb = Path(masked_pdb_path)
    if not masked_pdb.exists():
        raise FileNotFoundError(f"Masked PDB not found: {masked_pdb}")

    sample_key = _sample_key_from_filename(masked_pdb)
    prepped_pdb = Path(prepped_dir) / f"{sample_key}_prepared.pdb"
    if not prepped_pdb.exists():
        raise FileNotFoundError(
            f"Expected paired prepared PDB for {masked_pdb.name} not found: {prepped_pdb}"
        )

    target_coords, target_atom_mask, target_info = load_pdb_as_tensor(str(prepped_pdb))
    masked_coords, masked_atom_mask, masked_info = load_pdb_as_tensor(str(masked_pdb))

    context_coords, context_atom_mask, cdr_mask, residue_info = align_prepped_and_masked(
        target_coords,
        target_atom_mask,
        target_info,
        masked_coords,
        masked_atom_mask,
        masked_info,
    )

    residue_len = int(context_coords.shape[0])
    context_coords_b = context_coords.unsqueeze(0).to(device)
    context_atom_mask_b = context_atom_mask.unsqueeze(0).to(device)
    cdr_mask_b = cdr_mask.unsqueeze(0).to(device)
    residue_mask_b = torch.ones((1, residue_len), dtype=torch.bool, device=device)

    target_residue_type = torch.full((residue_len,), -100, dtype=torch.long)
    for i, info in enumerate(residue_info):
        residue_name = _normalize_residue_name(str(info.get("residue_name", "UNK")))
        if residue_name in AA_TO_INDEX:
            target_residue_type[i] = AA_TO_INDEX[residue_name]

    chain_index = torch.zeros(residue_len, dtype=torch.long)
    chain_to_index: Dict[str, int] = {}
    for i, info in enumerate(residue_info):
        chain_id = str(info["chain_id"])
        if chain_id not in chain_to_index:
            chain_to_index[chain_id] = len(chain_to_index)
        chain_index[i] = chain_to_index[chain_id]

    return {
        "sample_name": [sample_key],
        "target_coords": target_coords.unsqueeze(0).to(device),
        "context_coords": context_coords_b,
        "target_atom_mask": target_atom_mask.unsqueeze(0).to(device),
        "context_atom_mask": context_atom_mask_b,
        "cdr_mask": cdr_mask_b,
        "residue_mask": residue_mask_b,
        "target_residue_type": target_residue_type.unsqueeze(0).to(device),
        "chain_index": chain_index.unsqueeze(0).to(device),
        "residue_lengths": [residue_len],
        "residue_info": [residue_info],
    }


class AntibodyComplexPairDataset(Dataset):
    """
    Paired prepped/masked dataset for JEPA + diffusion training.

    Expected naming:
    - prepped: *_prepared.pdb
    - masked:  *_masked.pdb
    """

    def __init__(self, prepped_dir: str | Path, masked_dir: str | Path):
        self.prepped_dir = Path(prepped_dir)
        self.masked_dir = Path(masked_dir)
        self.pairs, self.skipped_sample_keys = _build_paired_file_index(self.prepped_dir, self.masked_dir)
        if not self.pairs:
            raise ValueError(
                f"No paired PDB files found in {self.prepped_dir} and {self.masked_dir}. "
                "Expected matching '*_prepared.pdb' and '*_masked.pdb' stems."
            )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        prepped_path, masked_path = self.pairs[idx]

        target_coords, target_atom_mask, target_info = load_pdb_as_tensor(str(prepped_path))
        masked_coords, masked_atom_mask, masked_info = load_pdb_as_tensor(str(masked_path))

        try:
            context_coords, context_atom_mask, cdr_mask, residue_info, alignment_stats = align_prepped_and_masked(
                target_coords,
                target_atom_mask,
                target_info,
                masked_coords,
                masked_atom_mask,
                masked_info,
                return_alignment_stats=True,
            )
            alignment_stats["alignment_fallback_used"] = 0
            alignment_stats["alignment_failures"] = 0
        except ValueError as exc:
            # Keep training resilient to malformed prepared/masked residue mappings.
            # Fallback treats the whole structure as masked context.
            context_coords = torch.zeros_like(target_coords)
            context_atom_mask = torch.zeros_like(target_atom_mask)
            cdr_mask = torch.ones(target_coords.shape[0], dtype=torch.bool)
            residue_info = target_info
            alignment_stats = {
                "masked_duplicates_removed": 0,
                "residue_name_mismatches": 0,
                "masked_positions_total": int(cdr_mask.sum().item()),
                "alignment_fallback_used": 1,
                "alignment_failures": 1,
                "failure_reason": str(exc),
            }

        target_residue_type = torch.full((target_coords.shape[0],), -100, dtype=torch.long)
        chain_index = torch.zeros(target_coords.shape[0], dtype=torch.long)
        chain_to_index: Dict[str, int] = {}
        for i, info in enumerate(residue_info):
            residue_name = _normalize_residue_name(str(info.get("residue_name", "UNK")))
            if residue_name in AA_TO_INDEX:
                target_residue_type[i] = AA_TO_INDEX[residue_name]
            chain_id = str(info["chain_id"])
            if chain_id not in chain_to_index:
                chain_to_index[chain_id] = len(chain_to_index)
            chain_index[i] = chain_to_index[chain_id]

        return {
            "sample_name": _sample_key_from_filename(prepped_path),
            "target_coords": target_coords,
            "target_atom_mask": target_atom_mask,
            "context_coords": context_coords,
            "context_atom_mask": context_atom_mask,
            "cdr_mask": cdr_mask,
            "residue_mask": torch.ones(target_coords.shape[0], dtype=torch.bool),
            "target_residue_type": target_residue_type,
            "chain_index": chain_index,
            "residue_info": residue_info,
            "alignment_stats": alignment_stats,
        }


def pad_and_collate_complexes(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pad variable-length residue sequences into a batch."""
    max_len = max(item["target_coords"].shape[0] for item in batch)
    atom_count = batch[0]["target_coords"].shape[1]

    bsz = len(batch)
    target_coords = torch.zeros((bsz, max_len, atom_count, 3), dtype=torch.float32)
    context_coords = torch.zeros((bsz, max_len, atom_count, 3), dtype=torch.float32)
    target_atom_mask = torch.zeros((bsz, max_len, atom_count), dtype=torch.float32)
    context_atom_mask = torch.zeros((bsz, max_len, atom_count), dtype=torch.float32)
    cdr_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    residue_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    target_residue_type = torch.full((bsz, max_len), -100, dtype=torch.long)
    chain_index = torch.full((bsz, max_len), -1, dtype=torch.long)

    residue_lengths: List[int] = []
    sample_names: List[str] = []
    residue_info: List[List[Dict[str, Any]]] = []
    alignment_stats: List[Dict[str, Any]] = []
    alignment_summary = {
        "masked_duplicates_removed": 0,
        "residue_name_mismatches": 0,
        "masked_positions_total": 0,
        "alignment_fallback_used": 0,
        "alignment_failures": 0,
    }

    for i, item in enumerate(batch):
        length = item["target_coords"].shape[0]
        residue_lengths.append(length)
        sample_names.append(item["sample_name"])
        residue_info.append(item["residue_info"])
        item_alignment_stats = item.get("alignment_stats", {})
        alignment_stats.append(item_alignment_stats)
        for key in alignment_summary:
            alignment_summary[key] += int(item_alignment_stats.get(key, 0) or 0)

        target_coords[i, :length] = item["target_coords"]
        context_coords[i, :length] = item["context_coords"]
        target_atom_mask[i, :length] = item["target_atom_mask"]
        context_atom_mask[i, :length] = item["context_atom_mask"]
        cdr_mask[i, :length] = item["cdr_mask"]
        residue_mask[i, :length] = item["residue_mask"]
        target_residue_type[i, :length] = item["target_residue_type"]
        chain_index[i, :length] = item["chain_index"]

    return {
        "sample_name": sample_names,
        "target_coords": target_coords,
        "context_coords": context_coords,
        "target_atom_mask": target_atom_mask,
        "context_atom_mask": context_atom_mask,
        "cdr_mask": cdr_mask,
        "residue_mask": residue_mask,
        "target_residue_type": target_residue_type,
        "chain_index": chain_index,
        "residue_lengths": residue_lengths,
        "residue_info": residue_info,
        "alignment_stats": alignment_stats,
        "alignment_summary": alignment_summary,
    }


def _interpolate_masked_positions(
    positions: torch.Tensor,
    cdr_mask: torch.Tensor,
    chain_index: torch.Tensor,
    residue_mask: torch.Tensor,
    position_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Interpolate masked positions between same-chain framework residues."""
    _, seq_len, _ = positions.shape
    indices = torch.arange(seq_len, device=positions.device).view(1, -1)
    valid = (~cdr_mask) & residue_mask & position_mask & (chain_index >= 0)

    left_idx = torch.where(valid, indices, -torch.ones_like(indices)).cummax(dim=1).values
    right_seed = torch.where(valid, indices, torch.full_like(indices, seq_len))
    right_idx = torch.flip(
        torch.flip(right_seed, dims=(1,)).cummin(dim=1).values,
        dims=(1,),
    )

    safe_left = left_idx.clamp(min=0)
    safe_right = right_idx.clamp(max=max(seq_len - 1, 0))
    left_chain = chain_index.gather(1, safe_left)
    right_chain = chain_index.gather(1, safe_right)
    has_left = (left_idx >= 0) & (left_chain == chain_index)
    has_right = (right_idx < seq_len) & (right_chain == chain_index)

    gather_left = safe_left.unsqueeze(-1).expand(-1, -1, 3)
    gather_right = safe_right.unsqueeze(-1).expand(-1, -1, 3)
    left_pos = positions.gather(1, gather_left)
    right_pos = positions.gather(1, gather_right)

    span = (right_idx - left_idx).clamp_min(1).to(positions.dtype)
    fraction = ((indices - left_idx).to(positions.dtype) / span).unsqueeze(-1)
    interpolated = left_pos + fraction * (right_pos - left_pos)
    anchors = torch.where(
        (has_left & has_right).unsqueeze(-1),
        interpolated,
        torch.where(
            has_left.unsqueeze(-1),
            left_pos,
            torch.where(has_right.unsqueeze(-1), right_pos, torch.zeros_like(positions)),
        ),
    )
    anchor_mask = residue_mask & (has_left | has_right)
    output = torch.where(cdr_mask.unsqueeze(-1), anchors, positions)
    output_mask = torch.where(cdr_mask, anchor_mask, valid)
    return output, output_mask


class SpatialMessageBlock(nn.Module):
    """Invariant distance-weighted message passing between residue tokens."""

    def __init__(self, embed_dim: int, distance_scales: Tuple[float, ...] = (4.0, 8.0, 16.0)):
        super().__init__()
        self.distance_scales = distance_scales
        self.value_projections = nn.ModuleList(
            nn.Linear(embed_dim, embed_dim, bias=False) for _ in distance_scales
        )
        self.message_projection = nn.Linear(embed_dim, embed_dim)
        self.message_norm = nn.LayerNorm(embed_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, 2 * embed_dim),
            nn.SiLU(),
            nn.Linear(2 * embed_dim, embed_dim),
        )
        self.output_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        position_mask: torch.Tensor,
    ) -> torch.Tensor:
        pair_mask = position_mask.unsqueeze(1) & position_mask.unsqueeze(2)
        distances = torch.cdist(positions.float(), positions.float())
        messages = torch.zeros_like(tokens)

        for scale, projection in zip(self.distance_scales, self.value_projections):
            weights = torch.exp(-0.5 * (distances / scale).square())
            weights = weights * pair_mask.to(weights.dtype)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            messages = messages + torch.bmm(weights.to(tokens.dtype), projection(tokens))

        messages = messages / float(len(self.distance_scales))
        updated = self.message_norm(tokens + self.message_projection(messages))
        updated = self.output_norm(updated + self.feed_forward(updated))
        return torch.where(position_mask.unsqueeze(-1), updated, tokens)


class RigidResidueEncoder(nn.Module):
    """
    Encode local residue frames and invariant inter-residue distances.

    ``legacy_cartesian`` retains checkpoint compatibility with the original
    CA-centered flattened-coordinate encoder.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        atom_count: int = 37,
        representation: str = "local_frame",
    ):
        super().__init__()
        if representation not in {"local_frame", "legacy_cartesian"}:
            raise ValueError(f"Unsupported spatial representation: {representation}")
        self.representation = representation
        self.input_dim = atom_count * (4 if representation == "local_frame" else 3)
        self.spatial_proj = nn.Sequential(
            nn.Linear(self.input_dim, 512),
            nn.SiLU(),
            nn.Linear(512, embed_dim),
        )
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.masked_loop_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.spatial_message = (
            SpatialMessageBlock(embed_dim)
            if representation == "local_frame"
            else None
        )

    def forward(
        self,
        coords: torch.Tensor,
        cdr_mask: torch.Tensor,
        is_context: bool = False,
        *,
        atom_mask: torch.Tensor | None = None,
        chain_index: torch.Tensor | None = None,
        residue_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, atom_count, xyz = coords.shape
        if self.representation == "legacy_cartesian":
            atom_mask = coords.abs().sum(dim=-1) > 1e-6
        elif atom_mask is None:
            atom_mask = coords.abs().sum(dim=-1) > 1e-6
        atom_mask = atom_mask > 0.5
        if residue_mask is None:
            residue_mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=coords.device)

        n_idx, ca_idx, c_idx = 0, 1, 2
        ca_coords = coords[:, :, ca_idx : ca_idx + 1, :]
        centered = coords - ca_coords

        if self.representation == "legacy_cartesian":
            features = (centered * atom_mask.unsqueeze(-1)).reshape(
                bsz, seq_len, atom_count * xyz
            )
        else:
            x_axis = F.normalize(
                coords[:, :, c_idx] - coords[:, :, ca_idx],
                dim=-1,
                eps=1e-8,
            )
            n_direction = coords[:, :, n_idx] - coords[:, :, ca_idx]
            cross = torch.cross(x_axis, n_direction, dim=-1)
            frame_valid = (
                atom_mask[:, :, n_idx]
                & atom_mask[:, :, ca_idx]
                & atom_mask[:, :, c_idx]
                & (torch.linalg.vector_norm(cross, dim=-1) > 1e-6)
            )
            z_axis = F.normalize(cross, dim=-1, eps=1e-8)
            y_axis = F.normalize(torch.cross(z_axis, x_axis, dim=-1), dim=-1, eps=1e-8)

            identity = torch.eye(3, device=coords.device, dtype=coords.dtype)
            x_axis = torch.where(frame_valid.unsqueeze(-1), x_axis, identity[0])
            y_axis = torch.where(frame_valid.unsqueeze(-1), y_axis, identity[1])
            z_axis = torch.where(frame_valid.unsqueeze(-1), z_axis, identity[2])
            local_coords = torch.stack(
                (
                    (centered * x_axis.unsqueeze(-2)).sum(dim=-1),
                    (centered * y_axis.unsqueeze(-2)).sum(dim=-1),
                    (centered * z_axis.unsqueeze(-2)).sum(dim=-1),
                ),
                dim=-1,
            )
            local_coords = (
                (local_coords / 10.0)
                * atom_mask.unsqueeze(-1)
                * frame_valid.unsqueeze(-1).unsqueeze(-1)
            )
            features = torch.cat(
                (local_coords, atom_mask.unsqueeze(-1).to(coords.dtype)),
                dim=-1,
            ).reshape(bsz, seq_len, self.input_dim)

        h = self.layer_norm(self.spatial_proj(features))
        if is_context:
            h = torch.where(cdr_mask.unsqueeze(-1), self.masked_loop_token, h)

        if self.spatial_message is not None and chain_index is not None:
            ca = ca_coords.squeeze(-2)
            ca_present = atom_mask[:, :, ca_idx] & residue_mask
            spatial_positions = ca
            spatial_mask = ca_present
            if is_context:
                spatial_positions, spatial_mask = _interpolate_masked_positions(
                    positions=ca,
                    cdr_mask=cdr_mask,
                    chain_index=chain_index,
                    residue_mask=residue_mask,
                    position_mask=ca_present,
                )
            h = self.spatial_message(h, spatial_positions, spatial_mask)

        return h


class JEPASequencePredictor(nn.Module):
    """Transformer predictor over residue tokens with padding awareness."""

    def __init__(self, embed_dim: int = 256, nhead: int = 4, num_layers: int = 4, dropout: float = 0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=4 * embed_dim,
            activation="gelu",
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, context_embeddings: torch.Tensor, residue_mask: torch.Tensor | None = None) -> torch.Tensor:
        seq_len = context_embeddings.shape[1]
        embed_dim = context_embeddings.shape[2]
        positions = torch.arange(seq_len, device=context_embeddings.device, dtype=context_embeddings.dtype)
        frequencies = torch.exp(
            -math.log(10000.0)
            * torch.arange(0, embed_dim, 2, device=context_embeddings.device, dtype=context_embeddings.dtype)
            / max(embed_dim, 1)
        )
        positional = torch.zeros_like(context_embeddings)
        positional[:, :, 0::2] = torch.sin(positions[:, None] * frequencies[None, :])
        positional[:, :, 1::2] = torch.cos(positions[:, None] * frequencies[None, : positional[:, :, 1::2].shape[-1]])
        src_key_padding_mask = None if residue_mask is None else ~residue_mask
        return self.transformer(context_embeddings + positional, src_key_padding_mask=src_key_padding_mask)


class DiffusionTimestepEmbedding(nn.Module):
    """Sinusoidal timestep embedding projected into model dimensionality."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.embed_dim // 2
        device = timesteps.device
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.embed_dim:
            emb = F.pad(emb, (0, self.embed_dim - emb.shape[-1]))
        return self.proj(emb)


class CDRDiffusionHead(nn.Module):
    """
    Conditional diffusion head for CDR atom37 coordinate reconstruction.

    Predicts epsilon noise for coordinates, atom presence logits, and residue logits.
    """

    def __init__(self, embed_dim: int = 256, atom_count: int = 37):
        super().__init__()
        self.atom_count = atom_count
        self.time_embed = DiffusionTimestepEmbedding(embed_dim)
        self.noise_mlp = nn.Sequential(
            nn.Linear(embed_dim + atom_count * 3, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, atom_count * 3),
        )
        self.atom_logits_head = nn.Linear(embed_dim, atom_count)
        self.residue_logits_head = nn.Linear(embed_dim, len(AMINO_ACIDS))

    def forward(
        self,
        predicted_latents: torch.Tensor,
        noisy_coords: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, atom_count, _ = noisy_coords.shape
        t_emb = self.time_embed(timesteps).unsqueeze(1).expand(bsz, seq_len, -1)
        cond = predicted_latents + t_emb

        flat_noisy = noisy_coords.reshape(bsz, seq_len, atom_count * 3)
        eps_pred = self.noise_mlp(torch.cat([cond, flat_noisy], dim=-1)).reshape(bsz, seq_len, atom_count, 3)

        atom_logits = self.atom_logits_head(cond)
        residue_logits = self.residue_logits_head(cond)
        return eps_pred, atom_logits, residue_logits


@dataclass
class DiffusionConfig:
    num_steps: int = 200
    schedule: str = "cosine"
    beta_start: float = 1e-4
    beta_end: float = 5e-2
    cosine_s: float = 0.008
    max_beta: float = 0.999
    auxiliary_min_snr: float = 0.1


class GaussianDiffusionSchedule:
    """Utilities for forward and reverse Gaussian diffusion on coordinates."""

    def __init__(self, config: DiffusionConfig):
        self.config = config
        if config.num_steps < 2:
            raise ValueError("Diffusion requires at least two steps")
        if not math.isfinite(config.auxiliary_min_snr) or config.auxiliary_min_snr < 0.0:
            raise ValueError("auxiliary_min_snr must be finite and non-negative")
        if config.schedule == "linear":
            betas = torch.linspace(config.beta_start, config.beta_end, config.num_steps)
        elif config.schedule == "cosine":
            steps = torch.linspace(0, config.num_steps, config.num_steps + 1)
            alpha_bar = torch.cos(
                ((steps / config.num_steps + config.cosine_s) / (1.0 + config.cosine_s))
                * math.pi
                / 2.0
            ).square()
            alpha_bar = alpha_bar / alpha_bar[0]
            betas = 1.0 - (alpha_bar[1:] / alpha_bar[:-1])
            betas = betas.clamp(min=1e-8, max=config.max_beta)
        else:
            raise ValueError(f"Unsupported diffusion schedule: {config.schedule}")

        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        alpha_bar_prev = F.pad(alpha_bar[:-1], (1, 0), value=1.0)

        self.betas = betas
        self.alphas = alphas
        self.alpha_bar = alpha_bar
        self.alpha_bar_prev = alpha_bar_prev
        self.sqrt_alpha_bar = torch.sqrt(alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)
        self.sqrt_recip_alpha = torch.sqrt(1.0 / alphas)
        self.posterior_variance = (
            betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)
        ).clamp_min(1e-20)

    def to(self, device: torch.device | str) -> "GaussianDiffusionSchedule":
        for name in (
            "betas",
            "alphas",
            "alpha_bar",
            "alpha_bar_prev",
            "sqrt_alpha_bar",
            "sqrt_one_minus_alpha_bar",
            "sqrt_recip_alpha",
            "posterior_variance",
        ):
            setattr(self, name, getattr(self, name).to(device))
        return self

    def q_sample(self, x0: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        c1 = self.sqrt_alpha_bar[timesteps].view(-1, 1, 1, 1)
        c2 = self.sqrt_one_minus_alpha_bar[timesteps].view(-1, 1, 1, 1)
        return c1 * x0 + c2 * noise

    def predict_x0(
        self,
        x_t: torch.Tensor,
        eps_pred: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        c1 = self.sqrt_alpha_bar[timesteps].view(-1, 1, 1, 1)
        c2 = self.sqrt_one_minus_alpha_bar[timesteps].view(-1, 1, 1, 1)
        return (x_t - c2 * eps_pred) / c1.clamp_min(1e-8)

    def p_sample(
        self,
        x_t: torch.Tensor,
        eps_pred: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        beta_t = self.betas[timesteps].view(-1, 1, 1, 1)
        alpha_bar_t = self.alpha_bar[timesteps].view(-1, 1, 1, 1)
        mean = self.sqrt_recip_alpha[timesteps].view(-1, 1, 1, 1) * (
            x_t - (beta_t / torch.sqrt(1.0 - alpha_bar_t).clamp_min(1e-8)) * eps_pred
        )

        if noise is None:
            noise = torch.randn_like(x_t)
        variance = self.posterior_variance[timesteps].view(-1, 1, 1, 1)
        add_noise = (timesteps > 0).view(-1, 1, 1, 1).to(x_t.dtype)
        return mean + add_noise * torch.sqrt(variance) * noise


def masked_vicreg_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    cdr_mask: torch.Tensor,
    residue_mask: torch.Tensor,
    sim_coeff: float = 25.0,
    std_coeff: float = 25.0,
    cov_coeff: float = 1.0,
) -> torch.Tensor:
    token_mask = cdr_mask & residue_mask
    pred_cdr = pred[token_mask]
    target_cdr = target[token_mask]

    if pred_cdr.numel() == 0:
        return pred.sum() * 0.0
    if pred_cdr.shape[0] == 1:
        return sim_coeff * F.mse_loss(pred_cdr, target_cdr)

    sim_loss = F.mse_loss(pred_cdr, target_cdr)

    pred_c = pred_cdr - pred_cdr.mean(dim=0)
    target_c = target_cdr - target_cdr.mean(dim=0)

    std_pred = torch.sqrt(pred_c.var(dim=0) + 1e-4)
    std_target = torch.sqrt(target_c.var(dim=0) + 1e-4)
    std_loss = torch.mean(F.relu(1.0 - std_pred)) + torch.mean(F.relu(1.0 - std_target))

    n_tokens, n_features = pred_cdr.shape
    cov_pred = (pred_c.T @ pred_c) / (n_tokens - 1)
    cov_target = (target_c.T @ target_c) / (n_tokens - 1)
    off_diag_mask = ~torch.eye(n_features, device=pred.device).bool()
    cov_loss = (cov_pred[off_diag_mask].pow(2).sum() + cov_target[off_diag_mask].pow(2).sum()) / n_features

    return (sim_coeff * sim_loss) + (std_coeff * std_loss) + (cov_coeff * cov_loss)


def atom37_reconstruction_loss(
    pred_atom_logits: torch.Tensor,
    pred_coords: torch.Tensor,
    pred_residue_logits: torch.Tensor,
    target_atom_mask: torch.Tensor,
    target_coords: torch.Tensor,
    target_residue_type: torch.Tensor,
    cdr_mask: torch.Tensor,
    residue_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    token_mask = cdr_mask & residue_mask
    if token_mask.sum() == 0:
        zero = pred_coords.sum() * 0.0
        return zero, zero, zero, zero

    token_mask_3d = token_mask.unsqueeze(-1).expand_as(target_atom_mask)
    atom_loss = F.binary_cross_entropy_with_logits(
        pred_atom_logits[token_mask_3d],
        target_atom_mask[token_mask_3d],
    )

    coord_supervision_mask = token_mask.unsqueeze(-1) & (target_atom_mask > 0.5)
    if coord_supervision_mask.any():
        coord_mask_4d = coord_supervision_mask.unsqueeze(-1).expand_as(pred_coords).float()
        coord_residual = F.smooth_l1_loss(pred_coords, target_coords, reduction="none")
        coord_loss = (coord_residual * coord_mask_4d).sum() / coord_mask_4d.sum().clamp_min(1.0)
    else:
        coord_loss = pred_coords.sum() * 0.0

    residue_supervision_mask = token_mask & (target_residue_type >= 0)
    if residue_supervision_mask.any():
        residue_loss = F.cross_entropy(
            pred_residue_logits[residue_supervision_mask],
            target_residue_type[residue_supervision_mask],
        )
    else:
        residue_loss = pred_coords.sum() * 0.0

    total = atom_loss + coord_loss + residue_loss
    return total, atom_loss, coord_loss, residue_loss


def cdr_boundary_geometry_loss(
    pred_coords: torch.Tensor,
    target_coords: torch.Tensor,
    target_atom_mask: torch.Tensor,
    cdr_mask: torch.Tensor,
    residue_mask: torch.Tensor,
    polymer_edge_mask: torch.Tensor,
    atom_indices: Dict[str, int] | None = None,
) -> torch.Tensor:
    """
    Penalize chain-break artifacts at CDR boundaries.

    Matches boundary C-N bond distances to target geometry for transitions:
    framework -> CDR and CDR -> framework.
    """
    atom_indices = atom_indices or ATOM_INDEX_MAP
    n_idx = atom_indices["N"]
    c_idx = atom_indices["C"]

    bsz, seq_len, _, _ = pred_coords.shape
    if seq_len < 2:
        return pred_coords.sum() * 0.0

    left_boundary = cdr_mask.clone()
    left_boundary[:, 0] = False
    left_boundary[:, 1:] = (
        cdr_mask[:, 1:]
        & (~cdr_mask[:, :-1])
        & residue_mask[:, 1:]
        & residue_mask[:, :-1]
        & polymer_edge_mask
    )

    right_boundary = cdr_mask.clone()
    right_boundary[:, -1] = False
    right_boundary[:, :-1] = (
        cdr_mask[:, :-1]
        & (~cdr_mask[:, 1:])
        & residue_mask[:, :-1]
        & residue_mask[:, 1:]
        & polymer_edge_mask
    )

    loss_terms: List[torch.Tensor] = []

    if left_boundary[:, 1:].any():
        pred_dist_left = torch.norm(
            pred_coords[:, :-1, c_idx, :] - pred_coords[:, 1:, n_idx, :],
            dim=-1,
        )
        target_dist_left = torch.norm(
            target_coords[:, :-1, c_idx, :] - target_coords[:, 1:, n_idx, :],
            dim=-1,
        )
        mask_left = (
            left_boundary[:, 1:]
            & (target_atom_mask[:, :-1, c_idx] > 0.5)
            & (target_atom_mask[:, 1:, n_idx] > 0.5)
        )
        if mask_left.any():
            loss_terms.append(F.smooth_l1_loss(pred_dist_left[mask_left], target_dist_left[mask_left]))

    if right_boundary[:, :-1].any():
        pred_dist_right = torch.norm(
            pred_coords[:, :-1, c_idx, :] - pred_coords[:, 1:, n_idx, :],
            dim=-1,
        )
        target_dist_right = torch.norm(
            target_coords[:, :-1, c_idx, :] - target_coords[:, 1:, n_idx, :],
            dim=-1,
        )
        mask_right = (
            right_boundary[:, :-1]
            & (target_atom_mask[:, :-1, c_idx] > 0.5)
            & (target_atom_mask[:, 1:, n_idx] > 0.5)
        )
        if mask_right.any():
            loss_terms.append(F.smooth_l1_loss(pred_dist_right[mask_right], target_dist_right[mask_right]))

    if not loss_terms:
        return pred_coords.sum() * 0.0
    return torch.stack(loss_terms).mean()


def _bond_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.norm(a - b, dim=-1)


def _bond_angle(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    v1 = F.normalize(a - b, dim=-1)
    v2 = F.normalize(c - b, dim=-1)
    cos_theta = (v1 * v2).sum(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos_theta)


def _dihedral(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    b0 = b - a
    b1 = c - b
    b2 = d - c

    b1_unit = F.normalize(b1, dim=-1)
    v = b0 - (b0 * b1_unit).sum(dim=-1, keepdim=True) * b1_unit
    w = b2 - (b2 * b1_unit).sum(dim=-1, keepdim=True) * b1_unit
    x = (v * w).sum(dim=-1)
    y = (torch.cross(b1_unit, v, dim=-1) * w).sum(dim=-1)
    return torch.atan2(y, x)


def cdr_backbone_geometry_loss(
    pred_coords: torch.Tensor,
    target_coords: torch.Tensor,
    target_atom_mask: torch.Tensor,
    cdr_mask: torch.Tensor,
    residue_mask: torch.Tensor,
    polymer_edge_mask: torch.Tensor,
    atom_indices: Dict[str, int] | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Geometry regularization on CDR residues and neighboring peptide links.

    Matches all peptide backbone bonds, angles, and phi/psi/omega torsions
    touching a CDR residue to the native geometry.
    """
    atom_indices = atom_indices or ATOM_INDEX_MAP
    n_idx = atom_indices["N"]
    ca_idx = atom_indices["CA"]
    c_idx = atom_indices["C"]
    o_idx = atom_indices["O"]

    pred = {
        "N": pred_coords[..., n_idx, :],
        "CA": pred_coords[..., ca_idx, :],
        "C": pred_coords[..., c_idx, :],
        "O": pred_coords[..., o_idx, :],
    }
    target = {
        "N": target_coords[..., n_idx, :],
        "CA": target_coords[..., ca_idx, :],
        "C": target_coords[..., c_idx, :],
        "O": target_coords[..., o_idx, :],
    }
    present = {
        "N": target_atom_mask[..., n_idx] > 0.5,
        "CA": target_atom_mask[..., ca_idx] > 0.5,
        "C": target_atom_mask[..., c_idx] > 0.5,
        "O": target_atom_mask[..., o_idx] > 0.5,
    }

    zero = pred_coords.sum() * 0.0
    cdr_tokens = cdr_mask & residue_mask
    bond_terms: List[torch.Tensor] = []
    for first, second in (("N", "CA"), ("CA", "C"), ("C", "O")):
        mask = cdr_tokens & present[first] & present[second]
        if mask.any():
            bond_terms.append(
                F.smooth_l1_loss(
                    _bond_distance(pred[first], pred[second])[mask],
                    _bond_distance(target[first], target[second])[mask],
                )
            )

    angle_terms: List[torch.Tensor] = []
    for first, center, third in (("N", "CA", "C"), ("CA", "C", "O")):
        mask = cdr_tokens & present[first] & present[center] & present[third]
        if mask.any():
            angle_terms.append(
                F.smooth_l1_loss(
                    _bond_angle(pred[first], pred[center], pred[third])[mask],
                    _bond_angle(target[first], target[center], target[third])[mask],
                )
            )

    torsion_terms: List[torch.Tensor] = []
    if pred_coords.shape[1] > 1:
        edge_mask = (
            polymer_edge_mask
            & residue_mask[:, :-1]
            & residue_mask[:, 1:]
            & (cdr_mask[:, :-1] | cdr_mask[:, 1:])
        )

        peptide_bond_mask = edge_mask & present["C"][:, :-1] & present["N"][:, 1:]
        if peptide_bond_mask.any():
            bond_terms.append(
                F.smooth_l1_loss(
                    _bond_distance(pred["C"][:, :-1], pred["N"][:, 1:])[peptide_bond_mask],
                    _bond_distance(target["C"][:, :-1], target["N"][:, 1:])[peptide_bond_mask],
                )
            )

        for pred_atoms, target_atoms, ca_present in (
            (
                (pred["CA"][:, :-1], pred["C"][:, :-1], pred["N"][:, 1:]),
                (target["CA"][:, :-1], target["C"][:, :-1], target["N"][:, 1:]),
                present["CA"][:, :-1],
            ),
            (
                (pred["C"][:, :-1], pred["N"][:, 1:], pred["CA"][:, 1:]),
                (target["C"][:, :-1], target["N"][:, 1:], target["CA"][:, 1:]),
                present["CA"][:, 1:],
            ),
        ):
            angle_mask = (
                edge_mask
                & present["C"][:, :-1]
                & present["N"][:, 1:]
                & ca_present
            )
            if angle_mask.any():
                angle_terms.append(
                    F.smooth_l1_loss(
                        _bond_angle(*pred_atoms)[angle_mask],
                        _bond_angle(*target_atoms)[angle_mask],
                    )
                )

        backbone_edge_mask = (
            edge_mask
            & present["N"][:, :-1]
            & present["CA"][:, :-1]
            & present["C"][:, :-1]
            & present["N"][:, 1:]
            & present["CA"][:, 1:]
            & present["C"][:, 1:]
        )
        if backbone_edge_mask.any():
            torsions = (
                (
                    (pred["N"][:, :-1], pred["CA"][:, :-1], pred["C"][:, :-1], pred["N"][:, 1:]),
                    (target["N"][:, :-1], target["CA"][:, :-1], target["C"][:, :-1], target["N"][:, 1:]),
                ),
                (
                    (pred["CA"][:, :-1], pred["C"][:, :-1], pred["N"][:, 1:], pred["CA"][:, 1:]),
                    (target["CA"][:, :-1], target["C"][:, :-1], target["N"][:, 1:], target["CA"][:, 1:]),
                ),
                (
                    (pred["C"][:, :-1], pred["N"][:, 1:], pred["CA"][:, 1:], pred["C"][:, 1:]),
                    (target["C"][:, :-1], target["N"][:, 1:], target["CA"][:, 1:], target["C"][:, 1:]),
                ),
            )
            for pred_atoms, target_atoms in torsions:
                pred_torsion = _dihedral(*pred_atoms)
                target_torsion = _dihedral(*target_atoms)
                delta = torch.atan2(
                    torch.sin(pred_torsion - target_torsion),
                    torch.cos(pred_torsion - target_torsion),
                )
                torsion_terms.append(
                    F.smooth_l1_loss(
                        delta[backbone_edge_mask],
                        torch.zeros_like(delta[backbone_edge_mask]),
                    )
                )

    bond_loss = torch.stack(bond_terms).mean() if bond_terms else zero
    angle_loss = torch.stack(angle_terms).mean() if angle_terms else zero
    torsion_loss = torch.stack(torsion_terms).mean() if torsion_terms else zero

    total = bond_loss + angle_loss + torsion_loss
    return total, bond_loss, angle_loss, torsion_loss


def cdr_all_atom_geometry_loss(
    pred_coords: torch.Tensor,
    target_coords: torch.Tensor,
    target_atom_mask: torch.Tensor,
    cdr_mask: torch.Tensor,
    residue_mask: torch.Tensor,
) -> torch.Tensor:
    """Match CDR intramolecular distances and preserve sidechain chirality."""
    token_mask = cdr_mask & residue_mask
    if not token_mask.any():
        return pred_coords.sum() * 0.0

    pred_cdr = pred_coords[token_mask]
    target_cdr = target_coords[token_mask]
    atom_mask = target_atom_mask[token_mask] > 0.5

    pred_dist = torch.cdist(pred_cdr, pred_cdr)
    target_dist = torch.cdist(target_cdr, target_cdr)
    pair_mask = atom_mask.unsqueeze(-1) & atom_mask.unsqueeze(-2)
    pair_mask = pair_mask & ~torch.eye(
        pred_dist.shape[-1], device=pred_dist.device, dtype=torch.bool
    ).unsqueeze(0)

    distance_loss = (
        F.smooth_l1_loss(pred_dist[pair_mask], target_dist[pair_mask])
        if pair_mask.any()
        else pred_coords.sum() * 0.0
    )

    n_idx = ATOM_INDEX_MAP["N"]
    ca_idx = ATOM_INDEX_MAP["CA"]
    c_idx = ATOM_INDEX_MAP["C"]
    cb_idx = ATOM_INDEX_MAP["CB"]
    chirality_mask = (
        token_mask
        & (target_atom_mask[..., n_idx] > 0.5)
        & (target_atom_mask[..., ca_idx] > 0.5)
        & (target_atom_mask[..., c_idx] > 0.5)
        & (target_atom_mask[..., cb_idx] > 0.5)
    )
    if chirality_mask.any():
        def signed_volume(coords):
            ca = coords[..., ca_idx, :]
            return (
                torch.cross(
                    coords[..., n_idx, :] - ca,
                    coords[..., c_idx, :] - ca,
                    dim=-1,
                )
                * (coords[..., cb_idx, :] - ca)
            ).sum(dim=-1)

        chirality_loss = F.smooth_l1_loss(
            signed_volume(pred_coords)[chirality_mask],
            signed_volume(target_coords)[chirality_mask],
        )
    else:
        chirality_loss = pred_coords.sum() * 0.0

    return distance_loss + 0.1 * chirality_loss


class StructuralJEPAEngine:
    """
    JEPA + diffusion engine for CDR loop reconstruction and generation.

    Public API intentionally keeps:
    - step(optimizer, batch)
    - evaluate_batch(batch)
    - generate_loops(batch, ...)
    """

    def __init__(
        self,
        embed_dim: int = 256,
        ema_decay: float = 0.995,
        diffusion_config: DiffusionConfig | Dict[str, Any] | None = None,
        diffusion_loss_weight: float = 1.0,
        recon_loss_weight: float = 1.0,
        boundary_loss_weight: float = 2.0,
        backbone_loss_weight: float = 1.0,
        all_atom_geometry_loss_weight: float = 1.0,
        spatial_representation: str = "local_frame",
        diffusion_coordinate_frame: str | None = None,
    ):
        self.ema_decay = ema_decay
        self.diffusion_loss_weight = diffusion_loss_weight
        self.recon_loss_weight = recon_loss_weight
        self.boundary_loss_weight = boundary_loss_weight
        self.backbone_loss_weight = backbone_loss_weight
        self.all_atom_geometry_loss_weight = all_atom_geometry_loss_weight
        if diffusion_coordinate_frame is None:
            diffusion_coordinate_frame = (
                "global"
                if spatial_representation == "legacy_cartesian"
                else "framework"
            )
        if diffusion_coordinate_frame not in {"framework", "global"}:
            raise ValueError(
                f"Unsupported diffusion coordinate frame: {diffusion_coordinate_frame}"
            )
        self.diffusion_coordinate_frame = diffusion_coordinate_frame

        self.context_encoder = RigidResidueEncoder(
            embed_dim=embed_dim,
            representation=spatial_representation,
        )
        self.predictor = JEPASequencePredictor(embed_dim=embed_dim)
        self.diffusion_head = CDRDiffusionHead(embed_dim=embed_dim, atom_count=37)

        self.target_encoder = copy.deepcopy(self.context_encoder)
        for param in self.target_encoder.parameters():
            param.requires_grad = False

        if isinstance(diffusion_config, dict):
            diffusion_config = DiffusionConfig(**diffusion_config)
        self.diffusion = GaussianDiffusionSchedule(diffusion_config or DiffusionConfig())
        self.global_sidechain_template_mean: torch.Tensor | None = None
        self.global_sidechain_template_count: torch.Tensor | None = None

    def to(self, device: torch.device | str) -> "StructuralJEPAEngine":
        self.context_encoder.to(device)
        self.predictor.to(device)
        self.diffusion_head.to(device)
        self.target_encoder.to(device)
        self.diffusion.to(device)
        return self

    def parameters(self):
        for module in (self.context_encoder, self.predictor, self.diffusion_head):
            yield from module.parameters()

    def configure_optimizer(self, lr: float = 1e-4, weight_decay: float = 1e-2) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)

    def _set_train(self) -> None:
        self.context_encoder.train()
        self.predictor.train()
        self.diffusion_head.train()

    def _set_eval(self) -> None:
        self.context_encoder.eval()
        self.predictor.eval()
        self.diffusion_head.eval()
        self.target_encoder.eval()

    def _forward_latents(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        target_coords = batch["target_coords"]
        context_coords = batch["context_coords"]
        cdr_mask = batch["cdr_mask"]
        residue_mask = batch["residue_mask"]
        chain_index = batch["chain_index"]

        with torch.no_grad():
            target_latents = self.target_encoder(
                target_coords,
                cdr_mask,
                is_context=False,
                atom_mask=batch["target_atom_mask"],
                chain_index=chain_index,
                residue_mask=residue_mask,
            )
        context_latents = self.context_encoder(
            context_coords,
            cdr_mask,
            is_context=True,
            atom_mask=batch["context_atom_mask"],
            chain_index=chain_index,
            residue_mask=residue_mask,
        )
        pred_latents = self.predictor(context_latents, residue_mask=residue_mask)
        return pred_latents, target_latents

    def _compute_ca_anchors(
        self,
        context_coords: torch.Tensor,
        cdr_mask: torch.Tensor,
        chain_index: torch.Tensor,
        context_atom_mask: torch.Tensor | None = None,
        residue_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Build per-residue anchor positions from nearest non-CDR residues.

        Anchors are computed in sequence space and used to keep sampled loops
        in a physically plausible neighborhood of the framework.
        """
        ca_idx = ATOM_INDEX_MAP["CA"]
        ca_coords = context_coords[:, :, ca_idx, :]
        if residue_mask is None:
            residue_mask = chain_index >= 0
        if context_atom_mask is None:
            ca_present = torch.linalg.vector_norm(ca_coords, dim=-1) > 1e-8
        else:
            ca_present = context_atom_mask[:, :, ca_idx] > 0.5
        anchors, _ = _interpolate_masked_positions(
            positions=ca_coords,
            cdr_mask=cdr_mask,
            chain_index=chain_index,
            residue_mask=residue_mask,
            position_mask=ca_present,
        )
        return anchors

    def _compute_diffusion_frame(
        self,
        context_coords: torch.Tensor,
        context_atom_mask: torch.Tensor,
        cdr_mask: torch.Tensor,
        chain_index: torch.Tensor,
        residue_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        """Build an equivariant coordinate frame from neighboring framework residues."""
        anchor_ca = self._compute_ca_anchors(
            context_coords,
            cdr_mask,
            chain_index,
            context_atom_mask=context_atom_mask,
            residue_mask=residue_mask,
        )
        if self.diffusion_coordinate_frame == "global":
            return anchor_ca, None

        frame_atom_indices = {
            atom_name: ATOM_INDEX_MAP[atom_name]
            for atom_name in ("N", "CA", "C")
        }
        frame_source_mask = torch.ones_like(residue_mask)
        for atom_index in frame_atom_indices.values():
            positions = context_coords[:, :, atom_index, :]
            frame_source_mask &= (
                (context_atom_mask[:, :, atom_index] > 0.5)
                & torch.isfinite(positions).all(dim=-1)
            )

        interpolated_atoms: Dict[str, torch.Tensor] = {}
        interpolated_masks: List[torch.Tensor] = []
        for atom_name, atom_index in frame_atom_indices.items():
            positions = context_coords[:, :, atom_index, :]
            interpolated, valid = _interpolate_masked_positions(
                positions=positions,
                cdr_mask=cdr_mask,
                chain_index=chain_index,
                residue_mask=residue_mask,
                position_mask=frame_source_mask,
            )
            interpolated_atoms[atom_name] = interpolated
            interpolated_masks.append(valid)

        anchor_ca = interpolated_atoms["CA"]
        x_direction = interpolated_atoms["C"] - anchor_ca
        n_direction = interpolated_atoms["N"] - anchor_ca
        cross = torch.cross(x_direction, n_direction, dim=-1)
        frame_valid = (
            interpolated_masks[0]
            & interpolated_masks[1]
            & interpolated_masks[2]
            & torch.isfinite(x_direction).all(dim=-1)
            & torch.isfinite(n_direction).all(dim=-1)
            & (torch.linalg.vector_norm(x_direction, dim=-1) > 1e-6)
            & (torch.linalg.vector_norm(cross, dim=-1) > 1e-6)
        )
        x_axis = F.normalize(x_direction, dim=-1, eps=1e-8)
        z_axis = F.normalize(cross, dim=-1, eps=1e-8)
        y_axis = F.normalize(torch.cross(z_axis, x_axis, dim=-1), dim=-1, eps=1e-8)
        x_axis = torch.nan_to_num(x_axis)
        y_axis = torch.nan_to_num(y_axis)
        z_axis = torch.nan_to_num(z_axis)

        identity = torch.eye(3, device=context_coords.device, dtype=context_coords.dtype)
        x_axis = torch.where(frame_valid.unsqueeze(-1), x_axis, identity[0])
        y_axis = torch.where(frame_valid.unsqueeze(-1), y_axis, identity[1])
        z_axis = torch.where(frame_valid.unsqueeze(-1), z_axis, identity[2])
        axes = torch.stack((x_axis, y_axis, z_axis), dim=-2)
        return anchor_ca, axes

    @staticmethod
    def _coordinates_to_diffusion_frame(
        coords: torch.Tensor,
        origins: torch.Tensor,
        axes: torch.Tensor | None,
    ) -> torch.Tensor:
        relative = coords - origins.unsqueeze(-2)
        if axes is None:
            return relative
        return torch.einsum("blac,blkc->blak", relative, axes)

    @staticmethod
    def _coordinates_from_diffusion_frame(
        local_coords: torch.Tensor,
        origins: torch.Tensor,
        axes: torch.Tensor | None,
    ) -> torch.Tensor:
        if axes is None:
            return local_coords + origins.unsqueeze(-2)
        return (
            torch.einsum("blak,blkc->blac", local_coords, axes)
            + origins.unsqueeze(-2)
        )

    def _auxiliary_residue_mask(
        self,
        timesteps: torch.Tensor,
        residue_mask: torch.Tensor,
    ) -> torch.Tensor:
        alpha_bar = self.diffusion.alpha_bar[timesteps]
        snr = alpha_bar / (1.0 - alpha_bar).clamp_min(1e-8)
        return residue_mask & (
            snr >= self.diffusion.config.auxiliary_min_snr
        ).unsqueeze(-1)

    def _project_loop_coords_to_anchors(
        self,
        loop_coords: torch.Tensor,
        anchor_ca: torch.Tensor,
        cdr_mask: torch.Tensor,
        max_ca_offset: float = 6.0,
    ) -> torch.Tensor:
        """
        Keep generated CA coordinates close to framework anchors.

        We preserve local residue geometry by translating each residue as a
        rigid atom37 block based on the CA correction vector.
        """
        ca_idx = ATOM_INDEX_MAP["CA"]
        pred_ca = loop_coords[:, :, ca_idx, :]
        offset = pred_ca - anchor_ca
        dist = torch.norm(offset, dim=-1, keepdim=True)
        scale = torch.clamp(max_ca_offset / dist.clamp_min(1e-8), max=1.0)
        corrected_ca = anchor_ca + offset * scale

        residue_shift = (corrected_ca - pred_ca).unsqueeze(-2)
        mask = cdr_mask.unsqueeze(-1).unsqueeze(-1)
        return torch.where(mask, loop_coords + residue_shift, loop_coords)

    def _compute_backbone_frames(
        self,
        coords: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build per-residue orthonormal frames from N-CA-C atoms."""
        n_idx = ATOM_INDEX_MAP["N"]
        ca_idx = ATOM_INDEX_MAP["CA"]
        c_idx = ATOM_INDEX_MAP["C"]

        n = coords[..., n_idx, :]
        ca = coords[..., ca_idx, :]
        c = coords[..., c_idx, :]

        finite_backbone = (
            torch.isfinite(n).all(dim=-1)
            & torch.isfinite(ca).all(dim=-1)
            & torch.isfinite(c).all(dim=-1)
        )
        x_direction = c - ca
        y_hint = n - ca
        cross = torch.cross(x_direction, y_hint, dim=-1)
        has_backbone = (
            (atom_mask[..., n_idx] > 0.5)
            & (atom_mask[..., ca_idx] > 0.5)
            & (atom_mask[..., c_idx] > 0.5)
            & finite_backbone
            & (torch.linalg.vector_norm(x_direction, dim=-1) > 1e-6)
            & (torch.linalg.vector_norm(cross, dim=-1) > 1e-6)
        )

        x_axis = F.normalize(x_direction, dim=-1, eps=1e-8)
        z_axis = F.normalize(torch.cross(x_axis, y_hint, dim=-1), dim=-1, eps=1e-8)
        y_axis = F.normalize(torch.cross(z_axis, x_axis, dim=-1), dim=-1, eps=1e-8)
        x_axis = torch.nan_to_num(x_axis)
        y_axis = torch.nan_to_num(y_axis)
        z_axis = torch.nan_to_num(z_axis)
        return ca, x_axis, y_axis, z_axis, has_backbone

    def _rebuild_sidechains_from_framework_templates(
        self,
        loop_coords: torch.Tensor,
        pred_residue_ids: torch.Tensor,
        pred_atom_mask: torch.Tensor,
        cdr_mask: torch.Tensor,
        residue_mask: torch.Tensor,
        context_coords: torch.Tensor,
        context_atom_mask: torch.Tensor,
        context_residue_ids: torch.Tensor,
        use_global_templates: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Place CDR sidechains using framework-derived local templates.

        For each amino-acid type, we estimate average local atom positions from
        observed framework residues in the same sample, then place predicted
        CDR sidechains into the generated N-CA-C frame.
        """
        bsz, seq_len, atom_count, _ = loop_coords.shape
        aa_count = len(AMINO_ACIDS)
        device = loop_coords.device

        bb_idx = {ATOM_INDEX_MAP[name] for name in BACKBONE_ATOMS}

        ca_ctx, x_ctx, y_ctx, z_ctx, ctx_has_bb = self._compute_backbone_frames(
            context_coords,
            context_atom_mask,
        )

        template_sum = torch.zeros((bsz, aa_count, atom_count, 3), device=device)
        template_count = torch.zeros((bsz, aa_count, atom_count), device=device)
        generic_template_sum = torch.zeros((bsz, atom_count, 3), device=device)
        generic_template_count = torch.zeros((bsz, atom_count), device=device)

        framework_mask = (~cdr_mask) & residue_mask & ctx_has_bb & (context_residue_ids >= 0)
        for b in range(bsz):
            valid_idx = torch.nonzero(framework_mask[b], as_tuple=False).flatten()
            for idx in valid_idx.tolist():
                aa = int(context_residue_ids[b, idx].item())
                ca = ca_ctx[b, idx]
                x = x_ctx[b, idx]
                y = y_ctx[b, idx]
                z = z_ctx[b, idx]

                present_atoms = torch.nonzero(context_atom_mask[b, idx] > 0.5, as_tuple=False).flatten()
                for atom_i in present_atoms.tolist():
                    if atom_i in bb_idx:
                        continue
                    rel = context_coords[b, idx, atom_i] - ca
                    local = torch.stack((torch.dot(rel, x), torch.dot(rel, y), torch.dot(rel, z)))
                    template_sum[b, aa, atom_i] += local
                    template_count[b, aa, atom_i] += 1.0
                    generic_template_sum[b, atom_i] += local
                    generic_template_count[b, atom_i] += 1.0

        ca_pred, x_pred, y_pred, z_pred, pred_has_bb = self._compute_backbone_frames(
            loop_coords,
            pred_atom_mask,
        )

        allowed_atom_mask = RESIDUE_ALLOWED_ATOM_MASK.to(device)[pred_residue_ids]
        rebuilt_coords = loop_coords.clone()
        rebuilt_mask = pred_atom_mask.clone()
        global_mean = None
        global_count = None
        if (
            use_global_templates
            and self.global_sidechain_template_mean is not None
            and self.global_sidechain_template_count is not None
        ):
            global_mean = self.global_sidechain_template_mean.to(device)
            global_count = self.global_sidechain_template_count.to(device)

        cdr_tokens = cdr_mask & residue_mask & pred_has_bb
        for b in range(bsz):
            token_idx = torch.nonzero(cdr_tokens[b], as_tuple=False).flatten()
            for idx in token_idx.tolist():
                aa = int(pred_residue_ids[b, idx].item())
                ca = ca_pred[b, idx]
                x = x_pred[b, idx]
                y = y_pred[b, idx]
                z = z_pred[b, idx]

                atom_idx = torch.nonzero(allowed_atom_mask[b, idx] > 0.5, as_tuple=False).flatten()
                for atom_i in atom_idx.tolist():
                    if atom_i in bb_idx:
                        continue
                    if template_count[b, aa, atom_i] >= 1.0:
                        local = template_sum[b, aa, atom_i] / template_count[b, aa, atom_i]
                    elif global_count is not None and global_count[aa, atom_i] >= 1.0:
                        local = global_mean[aa, atom_i]
                    elif (
                        atom_i == ATOM_INDEX_MAP["CB"]
                        and generic_template_count[b, atom_i] >= 1.0
                    ):
                        local = (
                            generic_template_sum[b, atom_i]
                            / generic_template_count[b, atom_i]
                        )
                    else:
                        continue

                    rebuilt_coords[b, idx, atom_i] = ca + (local[0] * x) + (local[1] * y) + (local[2] * z)
                    rebuilt_mask[b, idx, atom_i] = 1.0

        return rebuilt_coords, rebuilt_mask

    def _decode_residue_ids(
        self,
        residue_logits: torch.Tensor,
        cdr_mask: torch.Tensor,
        sample_residues: bool,
        residue_temperature: float,
    ) -> torch.Tensor:
        """Decode residue IDs with a collapse-resistant fallback for CDR loops."""
        probs = F.softmax(residue_logits / max(residue_temperature, 1e-4), dim=-1)
        if sample_residues:
            pred_ids = torch.multinomial(probs.view(-1, probs.shape[-1]), num_samples=1).view(
                probs.shape[0], probs.shape[1]
            )
        else:
            pred_ids = residue_logits.argmax(dim=-1)

        return pred_ids

    @torch.no_grad()
    def fit_global_sidechain_templates(
        self,
        data_loader,
        device: torch.device | str,
        max_batches: int | None = None,
    ) -> None:
        """
        Build per-amino-acid global sidechain templates from the training set.

        Templates are local atom offsets in each residue N-CA-C frame and act
        as a fallback when a sample has too few framework residues of a type.
        """
        aa_count = len(AMINO_ACIDS)
        atom_count = len(ATOM_INDEX_MAP)
        dev = torch.device(device)

        template_sum = torch.zeros((aa_count, atom_count, 3), dtype=torch.float32, device=dev)
        template_count = torch.zeros((aa_count, atom_count), dtype=torch.float32, device=dev)
        bb_idx = {ATOM_INDEX_MAP[name] for name in BACKBONE_ATOMS}

        for batch_idx, batch in enumerate(data_loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            moved: Dict[str, Any] = {}
            for key, value in batch.items():
                if torch.is_tensor(value):
                    moved[key] = value.to(dev)
                else:
                    moved[key] = value

            target_coords = moved["target_coords"]
            target_atom_mask = moved["target_atom_mask"]
            target_residue_type = moved["target_residue_type"]
            residue_mask = moved["residue_mask"]

            ca, x_axis, y_axis, z_axis, has_backbone = self._compute_backbone_frames(
                target_coords,
                target_atom_mask,
            )
            token_mask = residue_mask & has_backbone & (target_residue_type >= 0)

            bsz = target_coords.shape[0]
            for b in range(bsz):
                valid_idx = torch.nonzero(token_mask[b], as_tuple=False).flatten()
                for idx in valid_idx.tolist():
                    aa = int(target_residue_type[b, idx].item())
                    origin = ca[b, idx]
                    x = x_axis[b, idx]
                    y = y_axis[b, idx]
                    z = z_axis[b, idx]

                    present_atoms = torch.nonzero(target_atom_mask[b, idx] > 0.5, as_tuple=False).flatten()
                    for atom_i in present_atoms.tolist():
                        if atom_i in bb_idx:
                            continue
                        rel = target_coords[b, idx, atom_i] - origin
                        local = torch.stack((torch.dot(rel, x), torch.dot(rel, y), torch.dot(rel, z)))
                        template_sum[aa, atom_i] += local
                        template_count[aa, atom_i] += 1.0

        denom = template_count.unsqueeze(-1).clamp_min(1.0)
        self.global_sidechain_template_mean = template_sum / denom
        self.global_sidechain_template_count = template_count

    def load_global_sidechain_templates(
        self,
        template_mean: torch.Tensor,
        template_count: torch.Tensor,
    ) -> None:
        self.global_sidechain_template_mean = template_mean.detach().clone().float()
        self.global_sidechain_template_count = template_count.detach().clone().float()

    def _diffusion_training_pass(self, batch: Dict[str, torch.Tensor], pred_latents: torch.Tensor) -> Dict[str, torch.Tensor]:
        target_coords = batch["target_coords"]
        target_atom_mask = batch["target_atom_mask"]
        target_residue_type = batch["target_residue_type"]
        cdr_mask = batch["cdr_mask"]
        residue_mask = batch["residue_mask"]
        chain_index = batch["chain_index"]
        polymer_edge_mask = (
            residue_mask[:, :-1]
            & residue_mask[:, 1:]
            & (chain_index[:, :-1] == chain_index[:, 1:])
        )

        bsz = target_coords.shape[0]
        timesteps = torch.randint(
            low=0,
            high=self.diffusion.config.num_steps,
            size=(bsz,),
            device=target_coords.device,
            dtype=torch.long,
        )

        anchor_ca, diffusion_axes = self._compute_diffusion_frame(
            batch["context_coords"],
            batch["context_atom_mask"],
            cdr_mask,
            chain_index,
            residue_mask,
        )
        atom_present_4d = (target_atom_mask > 0.5).unsqueeze(-1)
        local_target_coords = self._coordinates_to_diffusion_frame(
            target_coords,
            anchor_ca,
            diffusion_axes,
        ) * atom_present_4d
        noise = torch.randn_like(local_target_coords)
        noisy_coords = self.diffusion.q_sample(local_target_coords, timesteps, noise)
        eps_pred, atom_logits, residue_logits = self.diffusion_head(pred_latents, noisy_coords, timesteps)

        loop_mask_4d = (
            cdr_mask.unsqueeze(-1).unsqueeze(-1)
            & atom_present_4d
        ).expand_as(eps_pred)
        if loop_mask_4d.any():
            diffusion_loss = F.mse_loss(eps_pred[loop_mask_4d], noise[loop_mask_4d])
        else:
            diffusion_loss = eps_pred.sum() * 0.0

        auxiliary_residue_mask = self._auxiliary_residue_mask(timesteps, residue_mask)
        auxiliary_sample_mask = auxiliary_residue_mask.any(dim=-1)
        auxiliary_mask_4d = auxiliary_sample_mask[:, None, None, None]
        auxiliary_eps = torch.where(auxiliary_mask_4d, eps_pred, noise)
        x0_local_pred = self.diffusion.predict_x0(
            noisy_coords,
            auxiliary_eps,
            timesteps,
        )
        x0_pred = self._coordinates_from_diffusion_frame(
            x0_local_pred,
            anchor_ca,
            diffusion_axes,
        )
        x0_pred = torch.where(auxiliary_mask_4d, x0_pred, target_coords)

        recon_total, atom_loss, coord_loss, residue_loss = atom37_reconstruction_loss(
            pred_atom_logits=atom_logits,
            pred_coords=x0_pred,
            pred_residue_logits=residue_logits,
            target_atom_mask=target_atom_mask,
            target_coords=target_coords,
            target_residue_type=target_residue_type,
            cdr_mask=cdr_mask,
            residue_mask=auxiliary_residue_mask,
        )

        boundary_loss = cdr_boundary_geometry_loss(
            pred_coords=x0_pred,
            target_coords=target_coords,
            target_atom_mask=target_atom_mask,
            cdr_mask=cdr_mask,
            residue_mask=auxiliary_residue_mask,
            polymer_edge_mask=polymer_edge_mask,
        )
        backbone_total, bond_loss, angle_loss, torsion_loss = cdr_backbone_geometry_loss(
            pred_coords=x0_pred,
            target_coords=target_coords,
            target_atom_mask=target_atom_mask,
            cdr_mask=cdr_mask,
            residue_mask=auxiliary_residue_mask,
            polymer_edge_mask=polymer_edge_mask,
        )
        all_atom_geometry_loss = cdr_all_atom_geometry_loss(
            pred_coords=x0_pred,
            target_coords=target_coords,
            target_atom_mask=target_atom_mask,
            cdr_mask=cdr_mask,
            residue_mask=auxiliary_residue_mask,
        )

        return {
            "diffusion_loss": diffusion_loss,
            "recon_total": recon_total,
            "boundary_loss": boundary_loss,
            "backbone_loss": backbone_total,
            "bond_loss": bond_loss,
            "angle_loss": angle_loss,
            "torsion_loss": torsion_loss,
            "all_atom_geometry_loss": all_atom_geometry_loss,
            "atom_loss": atom_loss,
            "coord_loss": coord_loss,
            "residue_loss": residue_loss,
        }

    @torch.no_grad()
    def evaluate_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        self._set_eval()
        pred_latents, target_latents = self._forward_latents(batch)

        jepa_loss = masked_vicreg_loss(
            pred=pred_latents,
            target=target_latents,
            cdr_mask=batch["cdr_mask"],
            residue_mask=batch["residue_mask"],
        )
        d = self._diffusion_training_pass(batch, pred_latents)

        total_loss = (
            jepa_loss
            + self.diffusion_loss_weight * d["diffusion_loss"]
            + self.recon_loss_weight * d["recon_total"]
            + self.boundary_loss_weight * d["boundary_loss"]
            + self.backbone_loss_weight * d["backbone_loss"]
            + self.all_atom_geometry_loss_weight * d["all_atom_geometry_loss"]
        )
        return {
            "loss": float(total_loss.item()),
            "jepa_loss": float(jepa_loss.item()),
            "diffusion_loss": float(d["diffusion_loss"].item()),
            "boundary_loss": float(d["boundary_loss"].item()),
            "backbone_loss": float(d["backbone_loss"].item()),
            "bond_loss": float(d["bond_loss"].item()),
            "angle_loss": float(d["angle_loss"].item()),
            "torsion_loss": float(d["torsion_loss"].item()),
            "all_atom_geometry_loss": float(d["all_atom_geometry_loss"].item()),
            "atom_bce_loss": float(d["atom_loss"].item()),
            "coord_loss": float(d["coord_loss"].item()),
            "residue_ce_loss": float(d["residue_loss"].item()),
        }

    @torch.no_grad()
    def generate_loops(
        self,
        batch: Dict[str, torch.Tensor],
        atom_presence_threshold: float = 0.5,
        sample_residues: bool = True,
        residue_temperature: float = 1.0,
        rebuild_sidechains: bool = True,
        use_global_templates: bool = True,
    ) -> Dict[str, torch.Tensor]:
        self._set_eval()

        context_coords = batch["context_coords"]
        context_atom_mask = batch["context_atom_mask"]
        cdr_mask = batch["cdr_mask"]
        residue_mask = batch["residue_mask"]
        chain_index = batch["chain_index"]

        context_latents = self.context_encoder(
            context_coords,
            cdr_mask,
            is_context=True,
            atom_mask=context_atom_mask,
            chain_index=chain_index,
            residue_mask=residue_mask,
        )
        pred_latents = self.predictor(context_latents, residue_mask=residue_mask)

        anchor_ca, diffusion_axes = self._compute_diffusion_frame(
            context_coords,
            context_atom_mask,
            cdr_mask,
            chain_index,
            residue_mask,
        )
        x_t = torch.randn_like(context_coords)
        loop_mask_4d = cdr_mask.unsqueeze(-1).unsqueeze(-1)
        x_t = torch.where(loop_mask_4d, x_t, torch.zeros_like(x_t))

        num_steps = self.diffusion.config.num_steps

        for step in reversed(range(num_steps)):
            t = torch.full((x_t.shape[0],), step, device=x_t.device, dtype=torch.long)
            eps_pred, atom_logits, residue_logits = self.diffusion_head(pred_latents, x_t, t)

            x_t = self.diffusion.p_sample(x_t, eps_pred, t)

            # Keep framework residues fixed; only denoise CDR positions.
            x_t = torch.where(loop_mask_4d, x_t, torch.zeros_like(x_t))

        loop_coords = self._coordinates_from_diffusion_frame(
            x_t,
            anchor_ca,
            diffusion_axes,
        )
        loop_coords = self._project_loop_coords_to_anchors(loop_coords, anchor_ca, cdr_mask)

        pred_residue_ids = self._decode_residue_ids(
            residue_logits=residue_logits,
            cdr_mask=cdr_mask,
            sample_residues=sample_residues,
            residue_temperature=residue_temperature,
        )

        atom_probs = torch.sigmoid(atom_logits)
        pred_atom_mask = (atom_probs > atom_presence_threshold).float()

        for atom_name in BACKBONE_ATOMS:
            pred_atom_mask[..., ATOM_INDEX_MAP[atom_name]] = 1.0

        allowed_atom_mask = RESIDUE_ALLOWED_ATOM_MASK.to(pred_atom_mask.device)[pred_residue_ids]
        pred_atom_mask = pred_atom_mask * allowed_atom_mask

        if rebuild_sidechains:
            loop_coords, pred_atom_mask = self._rebuild_sidechains_from_framework_templates(
                loop_coords=loop_coords,
                pred_residue_ids=pred_residue_ids,
                pred_atom_mask=pred_atom_mask,
                cdr_mask=cdr_mask,
                residue_mask=residue_mask,
                context_coords=context_coords,
                context_atom_mask=context_atom_mask,
                context_residue_ids=batch["target_residue_type"],
                use_global_templates=use_global_templates,
            )

        generated_coords = context_coords.clone()
        generated_atom_mask = context_atom_mask.clone()

        loop_mask_4d = cdr_mask.unsqueeze(-1).unsqueeze(-1)
        loop_mask_3d = cdr_mask.unsqueeze(-1)
        generated_coords = torch.where(loop_mask_4d, loop_coords, generated_coords)
        generated_atom_mask = torch.where(loop_mask_3d, pred_atom_mask, generated_atom_mask)

        pred_residue_names: List[List[str]] = []
        pred_residue_ids_cpu = pred_residue_ids.cpu().tolist()
        for row in pred_residue_ids_cpu:
            pred_residue_names.append([AMINO_ACIDS[idx] for idx in row])

        return {
            "pred_atom_logits": atom_logits,
            "pred_atom_probs": atom_probs,
            "pred_loop_coords": loop_coords,
            "pred_residue_logits": residue_logits,
            "pred_residue_ids": pred_residue_ids,
            "pred_residue_names": pred_residue_names,
            "generated_coords": generated_coords,
            "generated_atom_mask": generated_atom_mask,
        }

    def update_target_ema(self) -> None:
        with torch.no_grad():
            for c_param, t_param in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
                t_param.data.mul_(self.ema_decay).add_(c_param.data, alpha=1.0 - self.ema_decay)

    def step(self, optimizer: torch.optim.Optimizer, batch: Dict[str, Any]) -> Dict[str, Any]:
        self._set_train()
        optimizer.zero_grad()

        pred_latents, target_latents = self._forward_latents(batch)
        jepa_loss = masked_vicreg_loss(
            pred=pred_latents,
            target=target_latents,
            cdr_mask=batch["cdr_mask"],
            residue_mask=batch["residue_mask"],
        )
        d = self._diffusion_training_pass(batch, pred_latents)

        loss = (
            jepa_loss
            + self.diffusion_loss_weight * d["diffusion_loss"]
            + self.recon_loss_weight * d["recon_total"]
            + self.boundary_loss_weight * d["boundary_loss"]
            + self.backbone_loss_weight * d["backbone_loss"]
            + self.all_atom_geometry_loss_weight * d["all_atom_geometry_loss"]
        )
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            pre_update_weight = next(self.target_encoder.parameters()).clone()
            self.update_target_ema()
            post_update_weight = next(self.target_encoder.parameters())
            ema_functional = not torch.equal(pre_update_weight, post_update_weight)

            token_mask = batch["cdr_mask"] & batch["residue_mask"]
            isolated_targets = target_latents[token_mask]
            if isolated_targets.shape[0] > 1:
                centered = isolated_targets - isolated_targets.mean(dim=0)
                s = torch.linalg.svdvals(centered)
                s_norm = s / (s.sum() + 1e-8)
                eff_rank = torch.exp(-torch.sum(s_norm * torch.log(s_norm + 1e-8))).item()
            elif isolated_targets.shape[0] == 1:
                eff_rank = 1.0
            else:
                eff_rank = 0.0

        return {
            "loss": float(loss.item()),
            "jepa_loss": float(jepa_loss.item()),
            "diffusion_loss": float(d["diffusion_loss"].item()),
            "boundary_loss": float(d["boundary_loss"].item()),
            "backbone_loss": float(d["backbone_loss"].item()),
            "bond_loss": float(d["bond_loss"].item()),
            "angle_loss": float(d["angle_loss"].item()),
            "torsion_loss": float(d["torsion_loss"].item()),
            "all_atom_geometry_loss": float(d["all_atom_geometry_loss"].item()),
            "atom_bce_loss": float(d["atom_loss"].item()),
            "coord_loss": float(d["coord_loss"].item()),
            "residue_ce_loss": float(d["residue_loss"].item()),
            "ema_step_valid": ema_functional,
            "cdr_latent_effective_rank": eff_rank,
        }

    @torch.no_grad()
    def generate_from_masked_pdb(
        self,
        masked_pdb_path: str | Path,
        prepped_dir: str | Path,
        output_dir: str | Path,
        device: torch.device | str,
        atom_presence_threshold: float = 0.5,
        sample_residues: bool = True,
        residue_temperature: float = 1.0,
        rebuild_sidechains: bool = True,
        use_global_templates: bool = True,
        infer_residues: bool = False,
    ) -> Path:
        """Run end-to-end inference for a single masked PDB and write generated PDB."""
        batch = build_single_masked_batch(masked_pdb_path=masked_pdb_path, prepped_dir=prepped_dir, device=device)
        generated = self.generate_loops(
            batch,
            atom_presence_threshold=atom_presence_threshold,
            sample_residues=sample_residues,
            residue_temperature=residue_temperature,
            rebuild_sidechains=rebuild_sidechains,
            use_global_templates=use_global_templates,
        )

        sample_name = batch["sample_name"][0]
        length = int(batch["residue_lengths"][0])
        cdr_mask = batch["cdr_mask"][0, :length].detach().cpu().bool()
        residue_info = batch["residue_info"][0]

        pred_residue_names = generated["pred_residue_names"][0]
        updated_residue_info = []
        for r in range(length):
            residue_meta = dict(residue_info[r])
            if cdr_mask[r]:
                residue_meta["residue_name"] = pred_residue_names[r]
            updated_residue_info.append(residue_meta)

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{sample_name}_generated.pdb"

        coords_tensor_to_pdb(
            coords_tensor=generated["generated_coords"][0, :length].cpu(),
            mask_tensor=generated["generated_atom_mask"][0, :length].cpu(),
            output_path=str(out_path),
            residue_info=updated_residue_info,
            infer_residues=infer_residues,
        )
        return out_path


class BackboneLoopEngine(StructuralJEPAEngine):
    """Backbone-first CDR generator with deterministic sidechain packing."""

    def __init__(
        self,
        embed_dim: int = 192,
        ema_decay: float = 0.995,
        diffusion_config: DiffusionConfig | Dict[str, Any] | None = None,
        diffusion_loss_weight: float = 1.0,
        recon_loss_weight: float = 1.0,
        boundary_loss_weight: float = 2.0,
        backbone_loss_weight: float = 1.0,
        use_amp: bool = True,
        spatial_representation: str = "local_frame",
        diffusion_coordinate_frame: str | None = None,
    ):
        self.ema_decay = ema_decay
        self.diffusion_loss_weight = diffusion_loss_weight
        self.recon_loss_weight = recon_loss_weight
        self.boundary_loss_weight = boundary_loss_weight
        self.backbone_loss_weight = backbone_loss_weight
        self.all_atom_geometry_loss_weight = 0.0
        self.amp_enabled = bool(use_amp and torch.cuda.is_available())
        self.grad_scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        if diffusion_coordinate_frame is None:
            diffusion_coordinate_frame = (
                "global"
                if spatial_representation == "legacy_cartesian"
                else "framework"
            )
        if diffusion_coordinate_frame not in {"framework", "global"}:
            raise ValueError(
                f"Unsupported diffusion coordinate frame: {diffusion_coordinate_frame}"
            )
        self.diffusion_coordinate_frame = diffusion_coordinate_frame

        self.backbone_atom_names = BACKBONE_ATOMS
        self.backbone_atom_indices = tuple(ATOM_INDEX_MAP[name] for name in BACKBONE_ATOMS)
        self.backbone_atom_index_map = {
            name: index for index, name in enumerate(self.backbone_atom_names)
        }
        backbone_atom_count = len(self.backbone_atom_indices)

        self.context_encoder = RigidResidueEncoder(
            embed_dim=embed_dim,
            atom_count=backbone_atom_count,
            representation=spatial_representation,
        )
        self.predictor = JEPASequencePredictor(embed_dim=embed_dim)
        self.diffusion_head = CDRDiffusionHead(embed_dim=embed_dim, atom_count=backbone_atom_count)

        self.target_encoder = copy.deepcopy(self.context_encoder)
        for param in self.target_encoder.parameters():
            param.requires_grad = False

        if isinstance(diffusion_config, dict):
            diffusion_config = DiffusionConfig(**diffusion_config)
        self.diffusion = GaussianDiffusionSchedule(
            diffusion_config or DiffusionConfig(num_steps=100, beta_end=2e-2)
        )
        self.global_sidechain_template_mean: torch.Tensor | None = None
        self.global_sidechain_template_count: torch.Tensor | None = None

    def _backbone_only(self, coords: torch.Tensor, atom_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return _select_atom_subset(coords, atom_mask, self.backbone_atom_names)

    def _forward_latents(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        target_coords, target_atom_mask = self._backbone_only(
            batch["target_coords"],
            batch["target_atom_mask"],
        )
        context_coords, context_atom_mask = self._backbone_only(
            batch["context_coords"],
            batch["context_atom_mask"],
        )
        cdr_mask = batch["cdr_mask"]
        residue_mask = batch["residue_mask"]
        chain_index = batch["chain_index"]

        with torch.no_grad():
            target_latents = self.target_encoder(
                target_coords,
                cdr_mask,
                is_context=False,
                atom_mask=target_atom_mask,
                chain_index=chain_index,
                residue_mask=residue_mask,
            )
        context_latents = self.context_encoder(
            context_coords,
            cdr_mask,
            is_context=True,
            atom_mask=context_atom_mask,
            chain_index=chain_index,
            residue_mask=residue_mask,
        )
        pred_latents = self.predictor(context_latents, residue_mask=residue_mask)
        return pred_latents, target_latents

    def _diffusion_training_pass(self, batch: Dict[str, torch.Tensor], pred_latents: torch.Tensor) -> Dict[str, torch.Tensor]:
        target_coords, target_atom_mask = self._backbone_only(batch["target_coords"], batch["target_atom_mask"])
        target_residue_type = batch["target_residue_type"]
        cdr_mask = batch["cdr_mask"]
        residue_mask = batch["residue_mask"]
        chain_index = batch["chain_index"]
        polymer_edge_mask = (
            residue_mask[:, :-1]
            & residue_mask[:, 1:]
            & (chain_index[:, :-1] == chain_index[:, 1:])
        )

        bsz = target_coords.shape[0]
        timesteps = torch.randint(
            low=0,
            high=self.diffusion.config.num_steps,
            size=(bsz,),
            device=target_coords.device,
            dtype=torch.long,
        )

        anchor_ca, diffusion_axes = self._compute_diffusion_frame(
            batch["context_coords"],
            batch["context_atom_mask"],
            cdr_mask,
            chain_index,
            residue_mask,
        )
        atom_present_4d = (target_atom_mask > 0.5).unsqueeze(-1)
        local_target_coords = self._coordinates_to_diffusion_frame(
            target_coords,
            anchor_ca,
            diffusion_axes,
        ) * atom_present_4d
        noise = torch.randn_like(local_target_coords)
        noisy_coords = self.diffusion.q_sample(local_target_coords, timesteps, noise)
        eps_pred, atom_logits, residue_logits = self.diffusion_head(pred_latents, noisy_coords, timesteps)

        loop_mask_4d = (cdr_mask.unsqueeze(-1).unsqueeze(-1) & atom_present_4d).expand_as(eps_pred)
        diffusion_loss = F.mse_loss(eps_pred[loop_mask_4d], noise[loop_mask_4d]) if loop_mask_4d.any() else eps_pred.sum() * 0.0

        auxiliary_residue_mask = self._auxiliary_residue_mask(timesteps, residue_mask)
        auxiliary_sample_mask = auxiliary_residue_mask.any(dim=-1)
        auxiliary_mask_4d = auxiliary_sample_mask[:, None, None, None]
        auxiliary_eps = torch.where(auxiliary_mask_4d, eps_pred, noise)
        x0_local_pred = self.diffusion.predict_x0(
            noisy_coords,
            auxiliary_eps,
            timesteps,
        )
        x0_pred = self._coordinates_from_diffusion_frame(
            x0_local_pred,
            anchor_ca,
            diffusion_axes,
        )
        x0_pred = torch.where(auxiliary_mask_4d, x0_pred, target_coords)

        recon_total, atom_loss, coord_loss, residue_loss = atom37_reconstruction_loss(
            pred_atom_logits=atom_logits,
            pred_coords=x0_pred,
            pred_residue_logits=residue_logits,
            target_atom_mask=target_atom_mask,
            target_coords=target_coords,
            target_residue_type=target_residue_type,
            cdr_mask=cdr_mask,
            residue_mask=auxiliary_residue_mask,
        )

        boundary_loss = cdr_boundary_geometry_loss(
            pred_coords=x0_pred,
            target_coords=target_coords,
            target_atom_mask=target_atom_mask,
            cdr_mask=cdr_mask,
            residue_mask=auxiliary_residue_mask,
            polymer_edge_mask=polymer_edge_mask,
            atom_indices=self.backbone_atom_index_map,
        )
        backbone_total, bond_loss, angle_loss, torsion_loss = cdr_backbone_geometry_loss(
            pred_coords=x0_pred,
            target_coords=target_coords,
            target_atom_mask=target_atom_mask,
            cdr_mask=cdr_mask,
            residue_mask=auxiliary_residue_mask,
            polymer_edge_mask=polymer_edge_mask,
            atom_indices=self.backbone_atom_index_map,
        )

        return {
            "diffusion_loss": diffusion_loss,
            "recon_total": recon_total,
            "boundary_loss": boundary_loss,
            "backbone_loss": backbone_total,
            "bond_loss": bond_loss,
            "angle_loss": angle_loss,
            "torsion_loss": torsion_loss,
            "atom_loss": atom_loss,
            "coord_loss": coord_loss,
            "residue_loss": residue_loss,
        }

    @torch.no_grad()
    def evaluate_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        self._set_eval()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.amp_enabled):
            pred_latents, target_latents = self._forward_latents(batch)

            jepa_loss = masked_vicreg_loss(
                pred=pred_latents,
                target=target_latents,
                cdr_mask=batch["cdr_mask"],
                residue_mask=batch["residue_mask"],
            )
            d = self._diffusion_training_pass(batch, pred_latents)

            total_loss = (
                jepa_loss
                + self.diffusion_loss_weight * d["diffusion_loss"]
                + self.recon_loss_weight * d["recon_total"]
                + self.boundary_loss_weight * d["boundary_loss"]
                + self.backbone_loss_weight * d["backbone_loss"]
            )
        return {
            "loss": float(total_loss.item()),
            "jepa_loss": float(jepa_loss.item()),
            "diffusion_loss": float(d["diffusion_loss"].item()),
            "boundary_loss": float(d["boundary_loss"].item()),
            "backbone_loss": float(d["backbone_loss"].item()),
            "bond_loss": float(d["bond_loss"].item()),
            "angle_loss": float(d["angle_loss"].item()),
            "torsion_loss": float(d["torsion_loss"].item()),
            "atom_bce_loss": float(d["atom_loss"].item()),
            "coord_loss": float(d["coord_loss"].item()),
            "residue_ce_loss": float(d["residue_loss"].item()),
        }

    def step(self, optimizer: torch.optim.Optimizer, batch: Dict[str, Any]) -> Dict[str, Any]:
        self._set_train()
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.amp_enabled):
            pred_latents, target_latents = self._forward_latents(batch)
            jepa_loss = masked_vicreg_loss(
                pred=pred_latents,
                target=target_latents,
                cdr_mask=batch["cdr_mask"],
                residue_mask=batch["residue_mask"],
            )
            d = self._diffusion_training_pass(batch, pred_latents)

            loss = (
                jepa_loss
                + self.diffusion_loss_weight * d["diffusion_loss"]
                + self.recon_loss_weight * d["recon_total"]
                + self.boundary_loss_weight * d["boundary_loss"]
                + self.backbone_loss_weight * d["backbone_loss"]
            )

        if self.amp_enabled:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.step(optimizer)
            self.grad_scaler.update()
        else:
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            self.update_target_ema()

        return {
            "loss": float(loss.item()),
            "jepa_loss": float(jepa_loss.item()),
            "diffusion_loss": float(d["diffusion_loss"].item()),
            "boundary_loss": float(d["boundary_loss"].item()),
            "backbone_loss": float(d["backbone_loss"].item()),
            "bond_loss": float(d["bond_loss"].item()),
            "angle_loss": float(d["angle_loss"].item()),
            "torsion_loss": float(d["torsion_loss"].item()),
            "atom_bce_loss": float(d["atom_loss"].item()),
            "coord_loss": float(d["coord_loss"].item()),
            "residue_ce_loss": float(d["residue_loss"].item()),
        }

    @torch.no_grad()
    def generate_loops(
        self,
        batch: Dict[str, torch.Tensor],
        atom_presence_threshold: float = 0.5,
        sample_residues: bool = True,
        residue_temperature: float = 1.0,
        rebuild_sidechains: bool = True,
        use_global_templates: bool = True,
    ) -> Dict[str, torch.Tensor]:
        self._set_eval()

        context_coords_37 = batch["context_coords"]
        context_atom_mask_37 = batch["context_atom_mask"]
        cdr_mask = batch["cdr_mask"]
        residue_mask = batch["residue_mask"]
        chain_index = batch["chain_index"]

        context_coords, context_atom_mask = self._backbone_only(context_coords_37, context_atom_mask_37)
        context_latents = self.context_encoder(
            context_coords,
            cdr_mask,
            is_context=True,
            atom_mask=context_atom_mask,
            chain_index=chain_index,
            residue_mask=residue_mask,
        )
        pred_latents = self.predictor(context_latents, residue_mask=residue_mask)

        anchor_ca, diffusion_axes = self._compute_diffusion_frame(
            context_coords_37,
            context_atom_mask_37,
            cdr_mask,
            chain_index,
            residue_mask,
        )
        x_t = torch.randn_like(context_coords)
        loop_mask_4d = cdr_mask.unsqueeze(-1).unsqueeze(-1)
        x_t = torch.where(loop_mask_4d, x_t, torch.zeros_like(x_t))

        for step in reversed(range(self.diffusion.config.num_steps)):
            t = torch.full((x_t.shape[0],), step, device=x_t.device, dtype=torch.long)
            eps_pred, atom_logits, residue_logits = self.diffusion_head(pred_latents, x_t, t)

            x_t = self.diffusion.p_sample(x_t, eps_pred, t)

            x_t = torch.where(loop_mask_4d, x_t, torch.zeros_like(x_t))

        backbone_coords = self._coordinates_from_diffusion_frame(
            x_t,
            anchor_ca,
            diffusion_axes,
        )
        pred_residue_ids = self._decode_residue_ids(
            residue_logits=residue_logits,
            cdr_mask=cdr_mask,
            sample_residues=sample_residues,
            residue_temperature=residue_temperature,
        )

        # Expand backbone coords to atom37 before template packing.
        generated_coords = context_coords_37.clone()
        generated_atom_mask = context_atom_mask_37.clone()
        for local_idx, atom_idx in enumerate(self.backbone_atom_indices):
            generated_coords[:, :, atom_idx, :] = torch.where(loop_mask_4d[..., 0], backbone_coords[:, :, local_idx, :], generated_coords[:, :, atom_idx, :])
            generated_atom_mask[:, :, atom_idx] = torch.where(cdr_mask, torch.ones_like(generated_atom_mask[:, :, atom_idx]), generated_atom_mask[:, :, atom_idx])

        if rebuild_sidechains:
            generated_coords, generated_atom_mask = self._rebuild_sidechains_from_framework_templates(
                loop_coords=generated_coords,
                pred_residue_ids=pred_residue_ids,
                pred_atom_mask=generated_atom_mask,
                cdr_mask=cdr_mask,
                residue_mask=residue_mask,
                context_coords=context_coords_37,
                context_atom_mask=context_atom_mask_37,
                context_residue_ids=batch["target_residue_type"],
                use_global_templates=use_global_templates,
            )

        pred_residue_names: List[List[str]] = []
        for row in pred_residue_ids.cpu().tolist():
            pred_residue_names.append([AMINO_ACIDS[idx] for idx in row])

        atom_probs = torch.sigmoid(atom_logits)
        return {
            "pred_atom_logits": atom_logits,
            "pred_atom_probs": atom_probs,
            "pred_loop_coords": backbone_coords,
            "pred_residue_logits": residue_logits,
            "pred_residue_ids": pred_residue_ids,
            "pred_residue_names": pred_residue_names,
            "generated_coords": generated_coords,
            "generated_atom_mask": generated_atom_mask,
        }

    @torch.no_grad()
    def generate_from_masked_pdb(
        self,
        masked_pdb_path: str | Path,
        prepped_dir: str | Path,
        output_dir: str | Path,
        device: torch.device | str,
        atom_presence_threshold: float = 0.5,
        sample_residues: bool = True,
        residue_temperature: float = 1.0,
        rebuild_sidechains: bool = True,
        use_global_templates: bool = True,
        infer_residues: bool = False,
    ) -> Path:
        batch = build_single_masked_batch(masked_pdb_path=masked_pdb_path, prepped_dir=prepped_dir, device=device)
        generated = self.generate_loops(
            batch,
            atom_presence_threshold=atom_presence_threshold,
            sample_residues=sample_residues,
            residue_temperature=residue_temperature,
            rebuild_sidechains=rebuild_sidechains,
            use_global_templates=use_global_templates,
        )

        sample_name = batch["sample_name"][0]
        length = int(batch["residue_lengths"][0])
        cdr_mask = batch["cdr_mask"][0, :length].detach().cpu().bool()
        residue_info = batch["residue_info"][0]

        pred_residue_names = generated["pred_residue_names"][0]
        updated_residue_info = []
        for r in range(length):
            residue_meta = dict(residue_info[r])
            if cdr_mask[r]:
                residue_meta["residue_name"] = pred_residue_names[r]
            updated_residue_info.append(residue_meta)

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{sample_name}_generated.pdb"

        coords_tensor_to_pdb(
            coords_tensor=generated["generated_coords"][0, :length].cpu(),
            mask_tensor=generated["generated_atom_mask"][0, :length].cpu(),
            output_path=str(out_path),
            residue_info=updated_residue_info,
            infer_residues=infer_residues,
        )
        return out_path
