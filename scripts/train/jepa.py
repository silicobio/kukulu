from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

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
    return (
        str(info["chain_id"]),
        int(info["residue_number"]),
        str(info.get("insertion", "") or ""),
    )


def _normalize_residue_name(name: str) -> str:
    normalized = str(name).strip().upper()
    return normalized if normalized in AA_TO_INDEX else "UNK"


def _antigen_chain_ids_from_sample_key(sample_key: str) -> set[str]:
    parts = sample_key.split("__")
    return set(parts[2]) if len(parts) >= 3 else set()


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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Dict[str, Any]]]:
    """
    Align masked residues to prepped residue order.

    Returns:
        context_coords: [L, 37, 3] with missing CDR entries zeroed
        context_atom_mask: [L, 37] with missing CDR entries zeroed
        cdr_mask: [L] True for residues removed by masking
        residue_info: metadata in prepped order
    """
    masked_index = {_residue_key(meta): i for i, meta in enumerate(masked_info)}

    context_coords = torch.zeros_like(prepped_coords)
    context_atom_mask = torch.zeros_like(prepped_atom_mask)
    cdr_mask = torch.zeros(prepped_coords.shape[0], dtype=torch.bool)

    missing_chain_ids = set()
    for i, meta in enumerate(prepped_info):
        key = _residue_key(meta)
        masked_i = masked_index.get(key)
        if masked_i is None:
            cdr_mask[i] = True
            missing_chain_ids.add(str(meta["chain_id"]))
        else:
            context_coords[i] = masked_coords[masked_i]
            context_atom_mask[i] = masked_atom_mask[masked_i]

    if missing_chain_ids:
        for i, meta in enumerate(prepped_info):
            if str(meta["chain_id"]) not in missing_chain_ids:
                cdr_mask[i] = False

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

    antigen_chain_ids = _antigen_chain_ids_from_sample_key(sample_key)
    antigen_mask = torch.tensor(
        [str(info["chain_id"]) in antigen_chain_ids for info in residue_info],
        dtype=torch.bool,
    )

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
        "antigen_mask": antigen_mask.unsqueeze(0).to(device),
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
        sample_name = _sample_key_from_filename(prepped_path)

        target_coords, target_atom_mask, target_info = load_pdb_as_tensor(str(prepped_path))
        masked_coords, masked_atom_mask, masked_info = load_pdb_as_tensor(str(masked_path))

        context_coords, context_atom_mask, cdr_mask, residue_info = align_prepped_and_masked(
            target_coords,
            target_atom_mask,
            target_info,
            masked_coords,
            masked_atom_mask,
            masked_info,
        )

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

        antigen_chain_ids = _antigen_chain_ids_from_sample_key(sample_name)
        antigen_mask = torch.tensor(
            [str(info["chain_id"]) in antigen_chain_ids for info in residue_info],
            dtype=torch.bool,
        )

        return {
            "sample_name": sample_name,
            "target_coords": target_coords,
            "target_atom_mask": target_atom_mask,
            "context_coords": context_coords,
            "context_atom_mask": context_atom_mask,
            "cdr_mask": cdr_mask,
            "residue_mask": torch.ones(target_coords.shape[0], dtype=torch.bool),
            "target_residue_type": target_residue_type,
            "chain_index": chain_index,
            "antigen_mask": antigen_mask,
            "residue_info": residue_info,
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
    antigen_mask = torch.zeros((bsz, max_len), dtype=torch.bool)

    residue_lengths: List[int] = []
    sample_names: List[str] = []
    residue_info: List[List[Dict[str, Any]]] = []

    for i, item in enumerate(batch):
        length = item["target_coords"].shape[0]
        residue_lengths.append(length)
        sample_names.append(item["sample_name"])
        residue_info.append(item["residue_info"])

        target_coords[i, :length] = item["target_coords"]
        context_coords[i, :length] = item["context_coords"]
        target_atom_mask[i, :length] = item["target_atom_mask"]
        context_atom_mask[i, :length] = item["context_atom_mask"]
        cdr_mask[i, :length] = item["cdr_mask"]
        residue_mask[i, :length] = item["residue_mask"]
        target_residue_type[i, :length] = item["target_residue_type"]
        chain_index[i, :length] = item["chain_index"]
        antigen_mask[i, :length] = item["antigen_mask"]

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
        "antigen_mask": antigen_mask,
        "residue_lengths": residue_lengths,
        "residue_info": residue_info,
    }


class RigidResidueEncoder(nn.Module):
    """
    Encodes per-residue atom37 coordinates into latent tokens.

    This lightweight MLP encoder is a practical baseline. It can be replaced by
    SE(3)-aware modules (e.g., IPA/EGNN) without changing the engine contract.
    """

    def __init__(self, embed_dim: int = 256, atom_count: int = 37):
        super().__init__()
        self.input_dim = atom_count * 3
        self.spatial_proj = nn.Sequential(
            nn.Linear(self.input_dim, 512),
            nn.SiLU(),
            nn.Linear(512, embed_dim),
        )
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.masked_loop_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

    def forward(self, coords: torch.Tensor, cdr_mask: torch.Tensor, is_context: bool = False) -> torch.Tensor:
        bsz, seq_len, atom_count, xyz = coords.shape
        ca_idx = ATOM_INDEX_MAP["CA"]
        atom_mask = coords.abs().sum(dim=-1, keepdim=True) > 1e-6
        ca_coords = coords[:, :, ca_idx : ca_idx + 1, :]
        local_coords = (coords - ca_coords) * atom_mask
        flat_coords = local_coords.reshape(bsz, seq_len, atom_count * xyz)
        h = self.layer_norm(self.spatial_proj(flat_coords))
        if is_context:
            h = torch.where(cdr_mask.unsqueeze(-1), self.masked_loop_token, h)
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
    beta_start: float = 1e-4
    beta_end: float = 5e-2


class GaussianDiffusionSchedule:
    """Utilities for forward and reverse Gaussian diffusion on coordinates."""

    def __init__(self, config: DiffusionConfig):
        self.config = config
        betas = torch.linspace(config.beta_start, config.beta_end, config.num_steps)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)

        self.betas = betas
        self.alphas = alphas
        self.alpha_bar = alpha_bar
        self.sqrt_alpha_bar = torch.sqrt(alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)
        self.sqrt_recip_alpha = torch.sqrt(1.0 / alphas)

    def to(self, device: torch.device | str) -> "GaussianDiffusionSchedule":
        for name in (
            "betas",
            "alphas",
            "alpha_bar",
            "sqrt_alpha_bar",
            "sqrt_one_minus_alpha_bar",
            "sqrt_recip_alpha",
        ):
            setattr(self, name, getattr(self, name).to(device))
        return self

    def q_sample(self, x0: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        c1 = self.sqrt_alpha_bar[timesteps].view(-1, 1, 1, 1)
        c2 = self.sqrt_one_minus_alpha_bar[timesteps].view(-1, 1, 1, 1)
        return c1 * x0 + c2 * noise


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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
            label_smoothing=0.05,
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
) -> torch.Tensor:
    """
    Penalize chain-break artifacts at CDR boundaries.

    Matches boundary C-N bond distances to target geometry for transitions:
    framework -> CDR and CDR -> framework.
    """
    n_idx = ATOM_INDEX_MAP["N"]
    c_idx = ATOM_INDEX_MAP["C"]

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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Geometry regularization on CDR residues and neighboring peptide links.

    Terms:
    - Intra-residue backbone bond lengths (N-CA, CA-C)
    - Intra-residue backbone bond angle (N-CA-C)
    - Inter-residue backbone dihedral (CA_i, C_i, N_{i+1}, CA_{i+1})
    """
    n_idx = ATOM_INDEX_MAP["N"]
    ca_idx = ATOM_INDEX_MAP["CA"]
    c_idx = ATOM_INDEX_MAP["C"]

    backbone_present = (
        (target_atom_mask[..., n_idx] > 0.5)
        & (target_atom_mask[..., ca_idx] > 0.5)
        & (target_atom_mask[..., c_idx] > 0.5)
    )
    cdr_token_mask = cdr_mask & residue_mask & backbone_present

    pred_n = pred_coords[..., n_idx, :]
    pred_ca = pred_coords[..., ca_idx, :]
    pred_c = pred_coords[..., c_idx, :]

    tgt_n = target_coords[..., n_idx, :]
    tgt_ca = target_coords[..., ca_idx, :]
    tgt_c = target_coords[..., c_idx, :]

    if cdr_token_mask.any():
        pred_n_ca = _bond_distance(pred_n, pred_ca)
        pred_ca_c = _bond_distance(pred_ca, pred_c)
        tgt_n_ca = _bond_distance(tgt_n, tgt_ca)
        tgt_ca_c = _bond_distance(tgt_ca, tgt_c)

        bond_loss = 0.5 * (
            F.smooth_l1_loss(pred_n_ca[cdr_token_mask], tgt_n_ca[cdr_token_mask])
            + F.smooth_l1_loss(pred_ca_c[cdr_token_mask], tgt_ca_c[cdr_token_mask])
        )

        pred_angle = _bond_angle(pred_n, pred_ca, pred_c)
        tgt_angle = _bond_angle(tgt_n, tgt_ca, tgt_c)
        angle_loss = F.smooth_l1_loss(pred_angle[cdr_token_mask], tgt_angle[cdr_token_mask])
    else:
        zero = pred_coords.sum() * 0.0
        bond_loss = zero
        angle_loss = zero

    seq_len = pred_coords.shape[1]
    if seq_len > 1:
        edge_mask = (
            polymer_edge_mask
            & residue_mask[:, :-1]
            & residue_mask[:, 1:]
            & backbone_present[:, :-1]
            & backbone_present[:, 1:]
            & (cdr_mask[:, :-1] | cdr_mask[:, 1:])
        )
        if edge_mask.any():
            pred_phi = _dihedral(pred_ca[:, :-1], pred_c[:, :-1], pred_n[:, 1:], pred_ca[:, 1:])
            tgt_phi = _dihedral(tgt_ca[:, :-1], tgt_c[:, :-1], tgt_n[:, 1:], tgt_ca[:, 1:])
            delta = torch.atan2(torch.sin(pred_phi - tgt_phi), torch.cos(pred_phi - tgt_phi))
            torsion_loss = F.smooth_l1_loss(delta[edge_mask], torch.zeros_like(delta[edge_mask]))
        else:
            torsion_loss = pred_coords.sum() * 0.0
    else:
        torsion_loss = pred_coords.sum() * 0.0

    total = bond_loss + angle_loss + torsion_loss
    return total, bond_loss, angle_loss, torsion_loss


def cdr_all_atom_geometry_loss(
    pred_coords: torch.Tensor,
    target_coords: torch.Tensor,
    target_atom_mask: torch.Tensor,
    cdr_mask: torch.Tensor,
    residue_mask: torch.Tensor,
) -> torch.Tensor:
    """Match intramolecular atom-distance geometry for each CDR residue."""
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

    if not pair_mask.any():
        return pred_coords.sum() * 0.0
    return F.smooth_l1_loss(pred_dist[pair_mask], target_dist[pair_mask])


def cdr_antigen_interface_loss(
    pred_coords: torch.Tensor,
    target_coords: torch.Tensor,
    target_atom_mask: torch.Tensor,
    cdr_mask: torch.Tensor,
    residue_mask: torch.Tensor,
    chain_index: torch.Tensor,
    ca_index: int,
    antigen_mask: torch.Tensor | None = None,
    contact_cutoff: float = 8.0,
    contact_width: float = 1.0,
    clash_cutoff: float = 3.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Preserve native CDR-antigen contacts while discouraging CA clashes."""
    sample_contact_losses: List[torch.Tensor] = []
    sample_clash_losses: List[torch.Tensor] = []

    for batch_idx in range(pred_coords.shape[0]):
        cdr_tokens = cdr_mask[batch_idx] & residue_mask[batch_idx]
        if not cdr_tokens.any():
            continue

        if antigen_mask is not None and antigen_mask[batch_idx].any():
            antigen_tokens = residue_mask[batch_idx] & antigen_mask[batch_idx]
        else:
            cdr_chain_ids = torch.unique(chain_index[batch_idx, cdr_tokens])
            antibody_tokens = torch.zeros_like(cdr_tokens)
            for cdr_chain_id in cdr_chain_ids:
                antibody_tokens |= chain_index[batch_idx] == cdr_chain_id
            antigen_tokens = residue_mask[batch_idx] & (~antibody_tokens)
        antigen_tokens &= target_atom_mask[batch_idx, :, ca_index] > 0.5
        if not antigen_tokens.any():
            continue

        pred_distances = torch.cdist(
            pred_coords[batch_idx, cdr_tokens, ca_index],
            target_coords[batch_idx, antigen_tokens, ca_index],
        )
        target_distances = torch.cdist(
            target_coords[batch_idx, cdr_tokens, ca_index],
            target_coords[batch_idx, antigen_tokens, ca_index],
        )
        pred_contacts = torch.sigmoid((contact_cutoff - pred_distances) / contact_width)
        target_contacts = torch.sigmoid((contact_cutoff - target_distances) / contact_width)

        sample_contact_losses.append(F.mse_loss(pred_contacts, target_contacts))
        sample_clash_losses.append(F.relu(clash_cutoff - pred_distances).pow(2).mean())

    if not sample_contact_losses:
        zero = pred_coords.sum() * 0.0
        return zero, zero, zero

    contact_loss = torch.stack(sample_contact_losses).mean()
    clash_loss = torch.stack(sample_clash_losses).mean()
    return contact_loss + clash_loss, contact_loss, clash_loss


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
        diffusion_config: DiffusionConfig | None = None,
        diffusion_loss_weight: float = 1.0,
        recon_loss_weight: float = 1.0,
        boundary_loss_weight: float = 2.0,
        backbone_loss_weight: float = 1.0,
        all_atom_geometry_loss_weight: float = 1.0,
    ):
        self.ema_decay = ema_decay
        self.diffusion_loss_weight = diffusion_loss_weight
        self.recon_loss_weight = recon_loss_weight
        self.boundary_loss_weight = boundary_loss_weight
        self.backbone_loss_weight = backbone_loss_weight
        self.all_atom_geometry_loss_weight = all_atom_geometry_loss_weight

        self.context_encoder = RigidResidueEncoder(embed_dim=embed_dim)
        self.predictor = JEPASequencePredictor(embed_dim=embed_dim)
        self.diffusion_head = CDRDiffusionHead(embed_dim=embed_dim, atom_count=37)

        self.target_encoder = copy.deepcopy(self.context_encoder)
        for param in self.target_encoder.parameters():
            param.requires_grad = False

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

        with torch.no_grad():
            target_latents = self.target_encoder(target_coords, cdr_mask, is_context=False)
        context_latents = self.context_encoder(context_coords, cdr_mask, is_context=True)
        pred_latents = self.predictor(context_latents, residue_mask=residue_mask)
        return pred_latents, target_latents

    def _compute_ca_anchors(
        self,
        context_coords: torch.Tensor,
        cdr_mask: torch.Tensor,
        chain_index: torch.Tensor,
    ) -> torch.Tensor:
        """
        Build per-residue anchor positions from nearest non-CDR residues.

        Anchors are computed in sequence space and used to keep sampled loops
        in a physically plausible neighborhood of the framework.
        """
        ca_idx = ATOM_INDEX_MAP["CA"]
        ca_coords = context_coords[:, :, ca_idx, :]
        anchors = ca_coords.clone()

        bsz, seq_len, _ = ca_coords.shape
        for b in range(bsz):
            for i in range(seq_len):
                if not cdr_mask[b, i]:
                    continue

                chain = chain_index[b, i]

                left = i - 1
                while left >= 0 and chain_index[b, left] == chain and bool(cdr_mask[b, left]):
                    left -= 1
                if left >= 0 and chain_index[b, left] != chain:
                    left = -1

                right = i + 1
                while right < seq_len and chain_index[b, right] == chain and bool(cdr_mask[b, right]):
                    right += 1
                if right < seq_len and chain_index[b, right] != chain:
                    right = seq_len

                if left >= 0 and right < seq_len:
                    left_ca = ca_coords[b, left]
                    right_ca = ca_coords[b, right]
                    frac = float(i - left) / float(right - left)
                    anchors[b, i] = left_ca + frac * (right_ca - left_ca)
                elif left >= 0:
                    anchors[b, i] = ca_coords[b, left]
                elif right < seq_len:
                    anchors[b, i] = ca_coords[b, right]

        return anchors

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
        scale = torch.clamp(max_ca_offset / (dist + 1e-8), max=1.0)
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

        has_backbone = (
            (atom_mask[..., n_idx] > 0.5)
            & (atom_mask[..., ca_idx] > 0.5)
            & (atom_mask[..., c_idx] > 0.5)
        )

        x_axis = F.normalize(c - ca, dim=-1, eps=1e-8)
        y_hint = F.normalize(n - ca, dim=-1, eps=1e-8)
        z_axis = F.normalize(torch.cross(x_axis, y_hint, dim=-1), dim=-1, eps=1e-8)
        y_axis = F.normalize(torch.cross(z_axis, x_axis, dim=-1), dim=-1, eps=1e-8)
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

        ca_pred, x_pred, y_pred, z_pred, pred_has_bb = self._compute_backbone_frames(
            loop_coords,
            pred_atom_mask,
        )

        allowed_atom_mask = RESIDUE_ALLOWED_ATOM_MASK.to(device)[pred_residue_ids]
        rebuilt_coords = loop_coords.clone()
        rebuilt_mask = pred_atom_mask.clone()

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
                    elif (
                        use_global_templates
                        and self.global_sidechain_template_mean is not None
                        and self.global_sidechain_template_count is not None
                    ):
                        global_count = self.global_sidechain_template_count.to(device)
                        if global_count[aa, atom_i] < 1.0:
                            continue
                        global_mean = self.global_sidechain_template_mean.to(device)
                        local = global_mean[aa, atom_i]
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

        anchor_ca = self._compute_ca_anchors(batch["context_coords"], cdr_mask, chain_index)
        atom_present_4d = (target_atom_mask > 0.5).unsqueeze(-1)
        local_target_coords = (target_coords - anchor_ca.unsqueeze(-2)) * atom_present_4d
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

        sqrt_alpha_bar = self.diffusion.sqrt_alpha_bar[timesteps].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_bar = self.diffusion.sqrt_one_minus_alpha_bar[timesteps].view(-1, 1, 1, 1)
        x0_local_pred = (noisy_coords - sqrt_one_minus_alpha_bar * eps_pred) / sqrt_alpha_bar.clamp_min(1e-8)
        x0_pred = x0_local_pred + anchor_ca.unsqueeze(-2)

        recon_total, atom_loss, coord_loss, residue_loss = atom37_reconstruction_loss(
            pred_atom_logits=atom_logits,
            pred_coords=x0_pred,
            pred_residue_logits=residue_logits,
            target_atom_mask=target_atom_mask,
            target_coords=target_coords,
            target_residue_type=target_residue_type,
            cdr_mask=cdr_mask,
            residue_mask=residue_mask,
        )

        boundary_loss = cdr_boundary_geometry_loss(
            pred_coords=x0_pred,
            target_coords=target_coords,
            target_atom_mask=target_atom_mask,
            cdr_mask=cdr_mask,
            residue_mask=residue_mask,
            polymer_edge_mask=polymer_edge_mask,
        )
        backbone_total, bond_loss, angle_loss, torsion_loss = cdr_backbone_geometry_loss(
            pred_coords=x0_pred,
            target_coords=target_coords,
            target_atom_mask=target_atom_mask,
            cdr_mask=cdr_mask,
            residue_mask=residue_mask,
            polymer_edge_mask=polymer_edge_mask,
        )
        all_atom_geometry_loss = cdr_all_atom_geometry_loss(
            pred_coords=x0_pred,
            target_coords=target_coords,
            target_atom_mask=target_atom_mask,
            cdr_mask=cdr_mask,
            residue_mask=residue_mask,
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

        context_latents = self.context_encoder(context_coords, cdr_mask, is_context=True)
        pred_latents = self.predictor(context_latents, residue_mask=residue_mask)

        anchor_ca = self._compute_ca_anchors(context_coords, cdr_mask, chain_index)
        x_t = torch.randn_like(context_coords)
        loop_mask_4d = cdr_mask.unsqueeze(-1).unsqueeze(-1)
        x_t = torch.where(loop_mask_4d, x_t, torch.zeros_like(x_t))

        num_steps = self.diffusion.config.num_steps

        for step in reversed(range(num_steps)):
            t = torch.full((x_t.shape[0],), step, device=x_t.device, dtype=torch.long)
            eps_pred, atom_logits, residue_logits = self.diffusion_head(pred_latents, x_t, t)

            alpha_t = self.diffusion.alphas[t].view(-1, 1, 1, 1)
            alpha_bar_t = self.diffusion.alpha_bar[t].view(-1, 1, 1, 1)
            beta_t = self.diffusion.betas[t].view(-1, 1, 1, 1)

            mean = (1.0 / torch.sqrt(alpha_t)) * (x_t - (beta_t / torch.sqrt(1.0 - alpha_bar_t)) * eps_pred)
            if step > 0:
                z = torch.randn_like(x_t)
                alpha_bar_prev = self.diffusion.alpha_bar[step - 1]
                posterior_variance = beta_t * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)
                sigma = torch.sqrt(posterior_variance.clamp_min(1e-12))
                x_t = mean + sigma * z
            else:
                x_t = mean

            # Keep framework residues fixed; only denoise CDR positions.
            x_t = torch.where(loop_mask_4d, x_t, torch.zeros_like(x_t))

        loop_coords = x_t + anchor_ca.unsqueeze(-2)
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
        diffusion_config: DiffusionConfig | None = None,
        diffusion_loss_weight: float = 1.0,
        recon_loss_weight: float = 1.0,
        boundary_loss_weight: float = 2.0,
        backbone_loss_weight: float = 1.0,
        interface_loss_weight: float = 2.0,
        use_amp: bool = True,
    ):
        self.ema_decay = ema_decay
        self.diffusion_loss_weight = diffusion_loss_weight
        self.recon_loss_weight = recon_loss_weight
        self.boundary_loss_weight = boundary_loss_weight
        self.backbone_loss_weight = backbone_loss_weight
        self.interface_loss_weight = interface_loss_weight
        self.all_atom_geometry_loss_weight = 0.0
        self.amp_enabled = bool(use_amp and torch.cuda.is_available())
        self.grad_scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        self.reward_baseline = 0.0

        self.backbone_atom_names = BACKBONE_ATOMS
        self.backbone_atom_indices = tuple(ATOM_INDEX_MAP[name] for name in BACKBONE_ATOMS)
        backbone_atom_count = len(self.backbone_atom_indices)

        self.context_encoder = RigidResidueEncoder(embed_dim=embed_dim, atom_count=backbone_atom_count)
        self.predictor = JEPASequencePredictor(embed_dim=embed_dim)
        self.diffusion_head = CDRDiffusionHead(embed_dim=embed_dim, atom_count=backbone_atom_count)

        self.target_encoder = copy.deepcopy(self.context_encoder)
        for param in self.target_encoder.parameters():
            param.requires_grad = False

        self.diffusion = GaussianDiffusionSchedule(diffusion_config or DiffusionConfig(num_steps=100, beta_end=2e-2))
        self.global_sidechain_template_mean: torch.Tensor | None = None
        self.global_sidechain_template_count: torch.Tensor | None = None

    def _backbone_only(self, coords: torch.Tensor, atom_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return _select_atom_subset(coords, atom_mask, self.backbone_atom_names)

    def _forward_latents(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        target_coords, _ = self._backbone_only(batch["target_coords"], batch["target_atom_mask"])
        context_coords, _ = self._backbone_only(batch["context_coords"], batch["context_atom_mask"])
        cdr_mask = batch["cdr_mask"]
        residue_mask = batch["residue_mask"]

        with torch.no_grad():
            target_latents = self.target_encoder(target_coords, cdr_mask, is_context=False)
        context_latents = self.context_encoder(context_coords, cdr_mask, is_context=True)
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

        context_coords, _ = self._backbone_only(batch["context_coords"], batch["context_atom_mask"])
        anchor_ca = self._compute_ca_anchors(batch["context_coords"], cdr_mask, chain_index)
        atom_present_4d = (target_atom_mask > 0.5).unsqueeze(-1)
        local_target_coords = (target_coords - anchor_ca.unsqueeze(-2)) * atom_present_4d
        noise = torch.randn_like(local_target_coords)
        noisy_coords = self.diffusion.q_sample(local_target_coords, timesteps, noise)
        eps_pred, atom_logits, residue_logits = self.diffusion_head(pred_latents, noisy_coords, timesteps)

        loop_mask_4d = (cdr_mask.unsqueeze(-1).unsqueeze(-1) & atom_present_4d).expand_as(eps_pred)
        diffusion_loss = F.mse_loss(eps_pred[loop_mask_4d], noise[loop_mask_4d]) if loop_mask_4d.any() else eps_pred.sum() * 0.0

        sqrt_alpha_bar = self.diffusion.sqrt_alpha_bar[timesteps].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_bar = self.diffusion.sqrt_one_minus_alpha_bar[timesteps].view(-1, 1, 1, 1)
        x0_local_pred = (noisy_coords - sqrt_one_minus_alpha_bar * eps_pred) / sqrt_alpha_bar.clamp_min(1e-8)
        x0_pred = x0_local_pred + anchor_ca.unsqueeze(-2)

        recon_total, atom_loss, coord_loss, residue_loss = atom37_reconstruction_loss(
            pred_atom_logits=atom_logits,
            pred_coords=x0_pred,
            pred_residue_logits=residue_logits,
            target_atom_mask=target_atom_mask,
            target_coords=target_coords,
            target_residue_type=target_residue_type,
            cdr_mask=cdr_mask,
            residue_mask=residue_mask,
        )

        boundary_loss = cdr_boundary_geometry_loss(
            pred_coords=x0_pred,
            target_coords=target_coords,
            target_atom_mask=target_atom_mask,
            cdr_mask=cdr_mask,
            residue_mask=residue_mask,
            polymer_edge_mask=polymer_edge_mask,
        )
        backbone_total, bond_loss, angle_loss, torsion_loss = cdr_backbone_geometry_loss(
            pred_coords=x0_pred,
            target_coords=target_coords,
            target_atom_mask=target_atom_mask,
            cdr_mask=cdr_mask,
            residue_mask=residue_mask,
            polymer_edge_mask=polymer_edge_mask,
        )
        interface_total, contact_loss, clash_loss = cdr_antigen_interface_loss(
            pred_coords=x0_pred,
            target_coords=target_coords,
            target_atom_mask=target_atom_mask,
            cdr_mask=cdr_mask,
            residue_mask=residue_mask,
            chain_index=chain_index,
            ca_index=self.backbone_atom_names.index("CA"),
            antigen_mask=batch.get("antigen_mask"),
        )

        return {
            "diffusion_loss": diffusion_loss,
            "recon_total": recon_total,
            "boundary_loss": boundary_loss,
            "backbone_loss": backbone_total,
            "bond_loss": bond_loss,
            "angle_loss": angle_loss,
            "torsion_loss": torsion_loss,
            "interface_loss": interface_total,
            "contact_loss": contact_loss,
            "clash_loss": clash_loss,
            "residue_logits": residue_logits,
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
                + self.interface_loss_weight * d["interface_loss"]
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
            "interface_loss": float(d["interface_loss"].item()),
            "contact_loss": float(d["contact_loss"].item()),
            "clash_loss": float(d["clash_loss"].item()),
            "atom_bce_loss": float(d["atom_loss"].item()),
            "coord_loss": float(d["coord_loss"].item()),
            "residue_ce_loss": float(d["residue_loss"].item()),
        }

    @staticmethod
    def _group_relative_advantages(
        rewards: torch.Tensor,
        scored_mask: torch.Tensor,
        normalize: bool = True,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Centre each complex's sampled rewards on that complex's own samples.

        A running baseline gives a complex whose samples all scored 0 an advantage
        of -baseline, so the update pushes those sequences down for no reason other
        than that the folding model could not score them. Centring within the group
        makes that case exactly 0, and no gradient flows.

        With ``normalize`` the centred rewards are divided by the group's own spread,
        which puts the advantage on an O(1) scale instead of the O(0.02) scale of raw
        ipSAE values, so ``reward_weight`` means roughly what it says. Groups whose
        samples all scored alike have no spread and stay at 0.
        """
        mask = scored_mask.to(rewards.dtype)
        counts = mask.sum(dim=0).clamp_min(1.0)
        mean = (rewards * mask).sum(dim=0) / counts
        centred = (rewards - mean) * mask
        if not normalize:
            return centred
        std = ((centred.pow(2) * mask).sum(dim=0) / counts).sqrt()
        usable = (std > eps).unsqueeze(0).expand_as(centred)
        scaled = centred / std.clamp_min(eps).unsqueeze(0)
        return torch.where(usable, scaled, torch.zeros_like(centred))

    def step(
        self,
        optimizer: torch.optim.Optimizer,
        batch: Dict[str, Any],
        reward_scorer: Callable[[Dict[str, Any], torch.Tensor], Tuple[torch.Tensor, torch.Tensor]] | None = None,
        reward_weight: float = 0.0,
        reward_temperature: float = 1.0,
        reward_group_size: int = 1,
        reward_advantage_norm: bool = True,
        max_grad_norm: float = 1.0,
    ) -> Dict[str, Any]:
        if reward_temperature <= 0:
            raise ValueError("reward_temperature must be positive")
        if reward_group_size < 1:
            raise ValueError("reward_group_size must be at least 1")
        if max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")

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
                + self.interface_loss_weight * d["interface_loss"]
            )

        reward_mean = 0.0
        policy_loss = loss.new_zeros(())
        scored_count = 0
        if reward_scorer is not None and reward_weight > 0.0:
            token_mask = batch["cdr_mask"] & batch["residue_mask"]
            distribution = torch.distributions.Categorical(
                logits=d["residue_logits"].float() / reward_temperature
            )
            # A group samples each complex reward_group_size times, so its advantage
            # can be taken against its own samples instead of a running baseline.
            sampled_residue_ids = (
                distribution.sample((reward_group_size,))
                if reward_group_size > 1
                else distribution.sample()
            )
            rewards, scored_mask = reward_scorer(batch, sampled_residue_ids)
            rewards = rewards.to(loss.device, dtype=torch.float32)
            scored_mask = scored_mask.to(loss.device, dtype=torch.bool)
            if (
                rewards.shape != scored_mask.shape
                or rewards.shape != sampled_residue_ids.shape[:-1]
            ):
                raise ValueError(
                    "reward_scorer must return rewards and masks shaped like the "
                    "sampled residue ids without their length axis"
                )

            if scored_mask.any():
                scored_count = int(scored_mask.sum().item())
                reward_mean = float(rewards[scored_mask].mean().item())
                token_counts = token_mask.sum(dim=1).clamp_min(1)
                log_probs = (
                    distribution.log_prob(sampled_residue_ids) * token_mask
                ).sum(dim=-1) / token_counts
                if reward_group_size > 1:
                    advantages = self._group_relative_advantages(
                        rewards, scored_mask, normalize=reward_advantage_norm
                    )
                else:
                    advantages = rewards - float(self.reward_baseline)
                policy_loss = -(advantages[scored_mask].detach() * log_probs[scored_mask]).mean()
                loss = loss + reward_weight * policy_loss
                self.reward_baseline += 0.1 * (reward_mean - self.reward_baseline)

        if self.amp_enabled:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_grad_norm)
            self.grad_scaler.step(optimizer)
            self.grad_scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_grad_norm)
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
            "interface_loss": float(d["interface_loss"].item()),
            "contact_loss": float(d["contact_loss"].item()),
            "clash_loss": float(d["clash_loss"].item()),
            "policy_reward_loss": float(policy_loss.item()),
            "ipsae_reward": reward_mean,
            "ipsae_reward_baseline": float(self.reward_baseline),
            "ipsae_scored_count": scored_count,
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
        use_global_templates: bool = True,
    ) -> Dict[str, torch.Tensor]:
        self._set_eval()

        context_coords_37 = batch["context_coords"]
        context_atom_mask_37 = batch["context_atom_mask"]
        cdr_mask = batch["cdr_mask"]
        residue_mask = batch["residue_mask"]
        chain_index = batch["chain_index"]

        context_coords, context_atom_mask = self._backbone_only(context_coords_37, context_atom_mask_37)
        context_latents = self.context_encoder(context_coords, cdr_mask, is_context=True)
        pred_latents = self.predictor(context_latents, residue_mask=residue_mask)

        anchor_ca = self._compute_ca_anchors(context_coords_37, cdr_mask, chain_index)
        x_t = torch.randn_like(context_coords)
        loop_mask_4d = cdr_mask.unsqueeze(-1).unsqueeze(-1)
        x_t = torch.where(loop_mask_4d, x_t, torch.zeros_like(x_t))

        for step in reversed(range(self.diffusion.config.num_steps)):
            t = torch.full((x_t.shape[0],), step, device=x_t.device, dtype=torch.long)
            eps_pred, atom_logits, residue_logits = self.diffusion_head(pred_latents, x_t, t)

            alpha_t = self.diffusion.alphas[t].view(-1, 1, 1, 1)
            alpha_bar_t = self.diffusion.alpha_bar[t].view(-1, 1, 1, 1)
            beta_t = self.diffusion.betas[t].view(-1, 1, 1, 1)

            mean = (1.0 / torch.sqrt(alpha_t)) * (x_t - (beta_t / torch.sqrt(1.0 - alpha_bar_t)) * eps_pred)
            if step > 0:
                z = torch.randn_like(x_t)
                alpha_bar_prev = self.diffusion.alpha_bar[step - 1]
                posterior_variance = beta_t * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)
                sigma = torch.sqrt(posterior_variance.clamp_min(1e-12))
                x_t = mean + sigma * z
            else:
                x_t = mean

            x_t = torch.where(loop_mask_4d, x_t, torch.zeros_like(x_t))

        backbone_coords = x_t + anchor_ca.unsqueeze(-2)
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

        if self.global_sidechain_template_mean is not None and self.global_sidechain_template_count is not None:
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
        use_global_templates: bool = True,
        infer_residues: bool = False,
    ) -> Path:
        batch = build_single_masked_batch(masked_pdb_path=masked_pdb_path, prepped_dir=prepped_dir, device=device)
        generated = self.generate_loops(
            batch,
            atom_presence_threshold=atom_presence_threshold,
            sample_residues=sample_residues,
            residue_temperature=residue_temperature,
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
