from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from convert.atom37_torch import ATOM_INDEX_MAP, RESIDUE_ATOMS, load_pdb_as_tensor

BACKBONE_ATOMS = ("N", "CA", "C", "O")
AMINO_ACIDS = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
]
AA_TO_INDEX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}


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
    Align masked structure residues to prepped structure residue order.

    Returns context coords/masks with zeros at removed loop residues and
    a residue-level CDR mask identifying residues present in prepped but
    absent in masked for antibody chains.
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

    # Restrict "missing" residues to antibody chains inferred by loop deletion.
    if missing_chain_ids:
        for i, meta in enumerate(prepped_info):
            if str(meta["chain_id"]) not in missing_chain_ids:
                cdr_mask[i] = False

    return context_coords, context_atom_mask, cdr_mask, prepped_info


class AntibodyComplexPairDataset(Dataset):
    """
    Pairs prepped and masked antibody-antigen complexes and produces aligned
    tensors for JEPA training.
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


# =====================================================================
# 1. ALPHAFOLD-STYLE 37-ATOM RESIDUE ENCODER
# =====================================================================

class RigidResidueEncoder(nn.Module):
    """
    Processes AlphaFold-style [B, L, 37, 3] coordinate tensors.
    In projects requiring strict SE(3)-invariance, this would be an IPA 
    (Invariant Point Attention) or EGNN block. For this JEPA pipeline, 
    we project local structural configurations into a dense embedding space.
    """
    def __init__(self, embed_dim: int = 256):
        super().__init__()
        ## 37 atoms * 3 spatial coordinates (X, Y, Z) = 111 features per residue
        self.input_dim = 37 * 3
        self.layer_norm = nn.LayerNorm(embed_dim)
        
        self.spatial_proj = nn.Sequential(
            nn.Linear(self.input_dim, 512),
            nn.SiLU(),
            nn.Linear(512, embed_dim)
        )
        
        ## Learnable token representation indicating a missing/masked CDR residue
        self.masked_loop_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

    def forward(self, coords: torch.Tensor, cdr_mask: torch.Tensor, is_context: bool = False) -> torch.Tensor:
        """
        Args:
            coords: Real-valued coordinates of shape [B, L, 37, 3]
            cdr_mask: Boolean tensor of shape [B, L] (True where residue belongs to CDR)
            is_context: If True, replaces CDR loop positions with the mask token
        """
        B, L, Natoms, C = coords.shape
        ## Flatten structural coordinates per residue
        flat_coords = coords.reshape(B, L, Natoms * C)
        
        ## Project spatial configurations to latent representations
        h = self.spatial_proj(flat_coords)
        h = self.layer_norm(h)
        
        if is_context:
            ## Broadcast the learnable mask token to match shape [B, L, embed_dim]
            mask_expanded = cdr_mask.unsqueeze(-1)  # [B, L, 1]
            h = torch.where(mask_expanded, self.masked_loop_token, h)
            
        return h


class JEPASequencePredictor(nn.Module):
    """
    A Transformer-style network that takes the full context representation 
    and predicts the target embeddings specifically at the missing CDR positions.
    """
    def __init__(self, embed_dim: int = 256, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=nhead, dim_feedforward=512, 
            activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, context_embeddings: torch.Tensor, residue_mask: torch.Tensor | None = None) -> torch.Tensor:
        ## Cross-residue attention allows the framework and antigen chains 
        ## to contextually fill in information for the CDR loop tokens
        src_key_padding_mask = None
        if residue_mask is not None:
            src_key_padding_mask = ~residue_mask
        return self.transformer(context_embeddings, src_key_padding_mask=src_key_padding_mask)


class CDRLoopGeneratorHead(nn.Module):
    """
    Converts predicted residue latents to 37-atom occupancy and coordinates.
    """

    def __init__(self, embed_dim: int = 256, atom_count: int = 37):
        super().__init__()
        self.atom_count = atom_count
        self.atom_logits_head = nn.Linear(embed_dim, atom_count)
        self.residue_logits_head = nn.Linear(embed_dim, len(AMINO_ACIDS))
        self.coord_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, atom_count * 3),
        )

    def forward(self, latents: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        atom_logits = self.atom_logits_head(latents)
        coords = self.coord_head(latents).view(latents.shape[0], latents.shape[1], self.atom_count, 3)
        residue_logits = self.residue_logits_head(latents)
        return atom_logits, coords, residue_logits

# =====================================================================
# 2. MASKED VICREG LOSS (Token-Level Collapse Prevention)
# =====================================================================

def masked_vicreg_loss(
    pred: torch.Tensor, 
    target: torch.Tensor, 
    cdr_mask: torch.Tensor,
    residue_mask: torch.Tensor,
    sim_coeff: float = 25.0, 
    std_coeff: float = 25.0, 
    cov_coeff: float = 1.0
) -> torch.Tensor:
    """
    Computes VICReg metrics strictly on the generated CDR loop tokens.
    Flattens all valid masked tokens across the batch into a single 2D matrix 
    to preserve variance calculations without padding interference.
    """
    ## Isolate only valid CDR loop tokens: [B, L, D] -> [N_cdr_tokens, D]
    token_mask = cdr_mask & residue_mask
    pred_cdr = pred[token_mask]
    target_cdr = target[token_mask]

    if pred_cdr.numel() == 0:
        return pred.sum() * 0.0
    if pred_cdr.shape[0] == 1:
        return sim_coeff * F.mse_loss(pred_cdr, target_cdr)
    
    ## 1. Invariance Loss (MSE)
    sim_loss = F.mse_loss(pred_cdr, target_cdr)
    
    ## Center the embeddings across the pooled token dimension
    pred_c = pred_cdr - pred_cdr.mean(dim=0)
    target_c = target_cdr - target_cdr.mean(dim=0)
    
    ## 2. Variance Loss (Push variance per feature column toward 1.0)
    std_pred = torch.sqrt(pred_c.var(dim=0) + 1e-4)
    std_target = torch.sqrt(target_c.var(dim=0) + 1e-4)
    std_loss = torch.mean(F.relu(1.0 - std_pred)) + torch.mean(F.relu(1.0 - std_target))
    
    ## 3. Covariance Loss (Off-diagonal feature decorrelation)
    num_tokens, num_features = pred_cdr.shape
    cov_pred = (pred_c.T @ pred_c) / (num_tokens - 1)
    cov_target = (target_c.T @ target_c) / (num_tokens - 1)
    
    mask = ~torch.eye(num_features, device=pred.device).bool()
    cov_loss = (cov_pred[mask].pow(2).sum() + cov_target[mask].pow(2).sum()) / num_features
    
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
    logits = pred_atom_logits[token_mask_3d]
    target_atoms = target_atom_mask[token_mask_3d]
    atom_loss = F.binary_cross_entropy_with_logits(logits, target_atoms)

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
    def __init__(self, embed_dim: int = 256, ema_decay: float = 0.995):
        self.ema_decay = ema_decay
        self.context_encoder = RigidResidueEncoder(embed_dim=embed_dim)
        self.predictor = JEPASequencePredictor(embed_dim=embed_dim)
        self.generator_head = CDRLoopGeneratorHead(embed_dim=embed_dim, atom_count=37)
        
        ## Instantiate Target Encoder via deepcopy; decouple from default autograd
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for param in self.target_encoder.parameters():
            param.requires_grad = False

    def to(self, device: torch.device | str) -> "StructuralJEPAEngine":
        self.context_encoder.to(device)
        self.predictor.to(device)
        self.generator_head.to(device)
        self.target_encoder.to(device)
        return self

    def parameters(self):
        for module in (self.context_encoder, self.predictor, self.generator_head):
            yield from module.parameters()

    def configure_optimizer(self, lr: float = 1e-4, weight_decay: float = 1e-2) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)

    @torch.no_grad()
    def evaluate_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        self.context_encoder.eval()
        self.predictor.eval()
        self.generator_head.eval()
        self.target_encoder.eval()

        target_coords = batch["target_coords"]
        context_coords = batch["context_coords"]
        target_atom_mask = batch["target_atom_mask"]
        target_residue_type = batch["target_residue_type"]
        cdr_mask = batch["cdr_mask"]
        residue_mask = batch["residue_mask"]

        target_latents = self.target_encoder(target_coords, cdr_mask, is_context=False)
        context_latents = self.context_encoder(context_coords, cdr_mask, is_context=True)
        predicted_latents = self.predictor(context_latents, residue_mask=residue_mask)

        jepa_loss = masked_vicreg_loss(predicted_latents, target_latents, cdr_mask, residue_mask)
        pred_atom_logits, pred_loop_coords, pred_residue_logits = self.generator_head(predicted_latents)
        recon_total, atom_loss, coord_loss, residue_loss = atom37_reconstruction_loss(
            pred_atom_logits,
            pred_loop_coords,
            pred_residue_logits,
            target_atom_mask,
            target_coords,
            target_residue_type,
            cdr_mask,
            residue_mask,
        )
        total_loss = jepa_loss + recon_total

        return {
            "loss": float(total_loss.item()),
            "jepa_loss": float(jepa_loss.item()),
            "atom_bce_loss": float(atom_loss.item()),
            "coord_loss": float(coord_loss.item()),
            "residue_ce_loss": float(residue_loss.item()),
        }

    @torch.no_grad()
    def generate_loops(
        self,
        batch: Dict[str, torch.Tensor],
        atom_presence_threshold: float = 0.5,
        sample_residues: bool = True,
        residue_temperature: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        self.context_encoder.eval()
        self.predictor.eval()
        self.generator_head.eval()

        context_coords = batch["context_coords"]
        context_atom_mask = batch["context_atom_mask"]
        cdr_mask = batch["cdr_mask"]
        residue_mask = batch["residue_mask"]

        context_latents = self.context_encoder(context_coords, cdr_mask, is_context=True)
        predicted_latents = self.predictor(context_latents, residue_mask=residue_mask)
        atom_logits, loop_coords, residue_logits = self.generator_head(predicted_latents)

        if sample_residues:
            probs = F.softmax(residue_logits / max(residue_temperature, 1e-4), dim=-1)
            pred_residue_ids = torch.multinomial(probs.view(-1, probs.shape[-1]), num_samples=1).view(
                probs.shape[0], probs.shape[1]
            )
        else:
            pred_residue_ids = residue_logits.argmax(dim=-1)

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
            
    def update_target_ema(self):
        with torch.no_grad():
            for c_param, t_param in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
                t_param.data.mul_(self.ema_decay).add_(c_param.data, alpha=1.0 - self.ema_decay)

    def step(self, optimizer: torch.optim.Optimizer, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        self.context_encoder.train()
        self.predictor.train()
        self.generator_head.train()
        optimizer.zero_grad()
        
        ## Unpack inputs matching your exact dataset dimensions
        target_coords = batch['target_coords']  # [B, 387, 37, 3]
        context_coords = batch['context_coords']  # [B, 387, 37, 3] (with CDR regions zeroed)
        target_atom_mask = batch["target_atom_mask"]
        target_residue_type = batch["target_residue_type"]
        cdr_mask = batch['cdr_mask']
        residue_mask = batch["residue_mask"]
        
        ## 1. Latent Target Extraction (Stop-Grad Context)
        with torch.no_grad():
            self.target_encoder.eval()
            target_latents = self.target_encoder(target_coords, cdr_mask, is_context=False)
            
        ## 2. Context Latent Ingestion (Masked inputs swapped for learnable token)
        context_latents = self.context_encoder(context_coords, cdr_mask, is_context=True)
        
        ## 3. Latent Space Sequence Filling via Predictor
        predicted_latents = self.predictor(context_latents, residue_mask=residue_mask)
        
        ## 4. Masked Optimization Objective
        jepa_loss = masked_vicreg_loss(predicted_latents, target_latents, cdr_mask, residue_mask)
        pred_atom_logits, pred_loop_coords, pred_residue_logits = self.generator_head(predicted_latents)
        recon_total, atom_loss, coord_loss, residue_loss = atom37_reconstruction_loss(
            pred_atom_logits,
            pred_loop_coords,
            pred_residue_logits,
            target_atom_mask,
            target_coords,
            target_residue_type,
            cdr_mask,
            residue_mask,
        )

        loss = jepa_loss + recon_total
        loss.backward()
        optimizer.step()
        
        ## 5. EMA Update & Validation Checking
        pre_update_weight = next(self.target_encoder.parameters()).clone()
        self.update_target_ema()
        post_update_weight = next(self.target_encoder.parameters())
        ema_functional = not torch.equal(pre_update_weight, post_update_weight)
        
        ## 6. Spectral Monitoring (Isolate target loops to inspect dimensionality)
        with torch.no_grad():
            token_mask = cdr_mask & residue_mask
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
            "loss": loss.item(),
            "jepa_loss": jepa_loss.item(),
            "atom_bce_loss": atom_loss.item(),
            "coord_loss": coord_loss.item(),
            "residue_ce_loss": residue_loss.item(),
            "ema_step_valid": ema_functional,
            "cdr_latent_effective_rank": eff_rank
        }