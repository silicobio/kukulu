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

    return {
        "sample_name": [sample_key],
        "target_coords": target_coords.unsqueeze(0).to(device),
        "context_coords": context_coords_b,
        "target_atom_mask": target_atom_mask.unsqueeze(0).to(device),
        "context_atom_mask": context_atom_mask_b,
        "cdr_mask": cdr_mask_b,
        "residue_mask": residue_mask_b,
        "target_residue_type": target_residue_type.unsqueeze(0).to(device),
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

        context_coords, context_atom_mask, cdr_mask, residue_info = align_prepped_and_masked(
            target_coords,
            target_atom_mask,
            target_info,
            masked_coords,
            masked_atom_mask,
            masked_info,
        )

        target_residue_type = torch.full((target_coords.shape[0],), -100, dtype=torch.long)
        for i, info in enumerate(residue_info):
            residue_name = _normalize_residue_name(str(info.get("residue_name", "UNK")))
            if residue_name in AA_TO_INDEX:
                target_residue_type[i] = AA_TO_INDEX[residue_name]

        return {
            "sample_name": _sample_key_from_filename(prepped_path),
            "target_coords": target_coords,
            "target_atom_mask": target_atom_mask,
            "context_coords": context_coords,
            "context_atom_mask": context_atom_mask,
            "cdr_mask": cdr_mask,
            "residue_mask": torch.ones(target_coords.shape[0], dtype=torch.bool),
            "target_residue_type": target_residue_type,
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

    return {
        "sample_name": sample_names,
        "target_coords": target_coords,
        "context_coords": context_coords,
        "target_atom_mask": target_atom_mask,
        "context_atom_mask": context_atom_mask,
        "cdr_mask": cdr_mask,
        "residue_mask": residue_mask,
        "target_residue_type": target_residue_type,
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
        flat_coords = coords.reshape(bsz, seq_len, atom_count * xyz)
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
        src_key_padding_mask = None if residue_mask is None else ~residue_mask
        return self.transformer(context_embeddings, src_key_padding_mask=src_key_padding_mask)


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
    num_steps: int = 100
    beta_start: float = 1e-4
    beta_end: float = 2e-2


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
        )
    else:
        residue_loss = pred_coords.sum() * 0.0

    total = atom_loss + coord_loss + residue_loss
    return total, atom_loss, coord_loss, residue_loss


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
    ):
        self.ema_decay = ema_decay
        self.diffusion_loss_weight = diffusion_loss_weight
        self.recon_loss_weight = recon_loss_weight

        self.context_encoder = RigidResidueEncoder(embed_dim=embed_dim)
        self.predictor = JEPASequencePredictor(embed_dim=embed_dim)
        self.diffusion_head = CDRDiffusionHead(embed_dim=embed_dim, atom_count=37)

        self.target_encoder = copy.deepcopy(self.context_encoder)
        for param in self.target_encoder.parameters():
            param.requires_grad = False

        self.diffusion = GaussianDiffusionSchedule(diffusion_config or DiffusionConfig())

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

    def _compute_ca_anchors(self, context_coords: torch.Tensor, cdr_mask: torch.Tensor) -> torch.Tensor:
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

                left = i - 1
                while left >= 0 and bool(cdr_mask[b, left]):
                    left -= 1

                right = i + 1
                while right < seq_len and bool(cdr_mask[b, right]):
                    right += 1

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

        # If CDR decode collapses to one amino acid, force stochastic decode.
        for b in range(pred_ids.shape[0]):
            cdr_ids = pred_ids[b][cdr_mask[b]]
            if cdr_ids.numel() > 1 and cdr_ids.unique().numel() == 1:
                cdr_probs = probs[b][cdr_mask[b]]
                sampled = torch.multinomial(cdr_probs, num_samples=1).squeeze(-1)
                pred_ids[b][cdr_mask[b]] = sampled

        return pred_ids

    def _diffusion_training_pass(self, batch: Dict[str, torch.Tensor], pred_latents: torch.Tensor) -> Dict[str, torch.Tensor]:
        target_coords = batch["target_coords"]
        target_atom_mask = batch["target_atom_mask"]
        target_residue_type = batch["target_residue_type"]
        cdr_mask = batch["cdr_mask"]
        residue_mask = batch["residue_mask"]

        bsz = target_coords.shape[0]
        timesteps = torch.randint(
            low=0,
            high=self.diffusion.config.num_steps,
            size=(bsz,),
            device=target_coords.device,
            dtype=torch.long,
        )

        noise = torch.randn_like(target_coords)
        noisy_coords = self.diffusion.q_sample(target_coords, timesteps, noise)
        eps_pred, atom_logits, residue_logits = self.diffusion_head(pred_latents, noisy_coords, timesteps)

        loop_mask_4d = cdr_mask.unsqueeze(-1).unsqueeze(-1).float()
        if loop_mask_4d.sum() > 0:
            diffusion_loss = ((eps_pred - noise) ** 2 * loop_mask_4d).sum() / loop_mask_4d.sum().clamp_min(1.0)
        else:
            diffusion_loss = eps_pred.sum() * 0.0

        recon_total, atom_loss, coord_loss, residue_loss = atom37_reconstruction_loss(
            pred_atom_logits=atom_logits,
            pred_coords=target_coords - eps_pred,
            pred_residue_logits=residue_logits,
            target_atom_mask=target_atom_mask,
            target_coords=target_coords,
            target_residue_type=target_residue_type,
            cdr_mask=cdr_mask,
            residue_mask=residue_mask,
        )

        return {
            "diffusion_loss": diffusion_loss,
            "recon_total": recon_total,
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

        total_loss = jepa_loss + self.diffusion_loss_weight * d["diffusion_loss"] + self.recon_loss_weight * d["recon_total"]
        return {
            "loss": float(total_loss.item()),
            "jepa_loss": float(jepa_loss.item()),
            "diffusion_loss": float(d["diffusion_loss"].item()),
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
    ) -> Dict[str, torch.Tensor]:
        self._set_eval()

        context_coords = batch["context_coords"]
        context_atom_mask = batch["context_atom_mask"]
        cdr_mask = batch["cdr_mask"]
        residue_mask = batch["residue_mask"]

        context_latents = self.context_encoder(context_coords, cdr_mask, is_context=True)
        pred_latents = self.predictor(context_latents, residue_mask=residue_mask)

        anchor_ca = self._compute_ca_anchors(context_coords, cdr_mask)
        x_t = context_coords.clone()
        loop_noise = torch.randn_like(context_coords)
        loop_mask_4d = cdr_mask.unsqueeze(-1).unsqueeze(-1)
        x_t = torch.where(loop_mask_4d, context_coords + loop_noise, context_coords)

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
                sigma = torch.sqrt(beta_t)
                x_t = mean + sigma * z
            else:
                x_t = mean

            # Keep framework residues fixed; only denoise CDR positions.
            x_t = torch.where(loop_mask_4d, x_t, context_coords)

        loop_coords = self._project_loop_coords_to_anchors(x_t, anchor_ca, cdr_mask)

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

        loss = jepa_loss + self.diffusion_loss_weight * d["diffusion_loss"] + self.recon_loss_weight * d["recon_total"]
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
        infer_residues: bool = False,
    ) -> Path:
        """Run end-to-end inference for a single masked PDB and write generated PDB."""
        batch = build_single_masked_batch(masked_pdb_path=masked_pdb_path, prepped_dir=prepped_dir, device=device)
        generated = self.generate_loops(
            batch,
            atom_presence_threshold=atom_presence_threshold,
            sample_residues=sample_residues,
            residue_temperature=residue_temperature,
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
