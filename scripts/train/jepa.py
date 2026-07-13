import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Tuple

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
        # 37 atoms * 3 spatial coordinates (X, Y, Z) = 111 features per residue
        self.input_dim = 37 * 3
        self.layer_norm = nn.LayerNorm(embed_dim)
        
        self.spatial_proj = nn.Sequential(
            nn.Linear(self.input_dim, 512),
            nn.SiLU(),
            nn.Linear(512, embed_dim)
        )
        
        # Learnable token representation indicating a missing/masked CDR residue
        self.masked_loop_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

    def forward(self, coords: torch.Tensor, cdr_mask: torch.Tensor, is_context: bool = False) -> torch.Tensor:
        """
        Args:
            coords: Real-valued coordinates of shape [B, L, 37, 3]
            cdr_mask: Boolean tensor of shape [B, L] (True where residue belongs to CDR)
            is_context: If True, replaces CDR loop positions with the mask token
        """
        B, L, Natoms, C = coords.shape
        # Flatten structural coordinates per residue
        flat_coords = coords.reshape(B, L, Natoms * C)
        
        # Project spatial configurations to latent representations
        h = self.spatial_proj(flat_coords)
        h = self.layer_norm(h)
        
        if is_context:
            # Broadcast the learnable mask token to match shape [B, L, embed_dim]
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
        
    def forward(self, context_embeddings: torch.Tensor) -> torch.Tensor:
        # Cross-residue attention allows the framework and antigen chains 
        # to contextually fill in information for the CDR loop tokens
        return self.transformer(context_embeddings)

# =====================================================================
# 2. MASKED VICREG LOSS (Token-Level Collapse Prevention)
# =====================================================================

def masked_vicreg_loss(
    pred: torch.Tensor, 
    target: torch.Tensor, 
    cdr_mask: torch.Tensor,
    sim_coeff: float = 25.0, 
    std_coeff: float = 25.0, 
    cov_coeff: float = 1.0
) -> torch.Tensor:
    """
    Computes VICReg metrics strictly on the generated CDR loop tokens.
    Flattens all valid masked tokens across the batch into a single 2D matrix 
    to preserve variance calculations without padding interference.
    """
    # Isolate only the CDR loop tokens: Shape transforms from [B, L, D] -> [N_cdr_tokens, D]
    pred_cdr = pred[cdr_mask]
    target_cdr = target[cdr_mask]
    
    # 1. Invariance Loss (MSE)
    sim_loss = F.mse_loss(pred_cdr, target_cdr)
    
    # Center the embeddings across the pooled token dimension
    pred_c = pred_cdr - pred_cdr.mean(dim=0)
    target_c = target_cdr - target_cdr.mean(dim=0)
    
    # 2. Variance Loss (Push variance per feature column toward 1.0)
    std_pred = torch.sqrt(pred_c.var(dim=0) + 1e-4)
    std_target = torch.sqrt(target_c.var(dim=0) + 1e-4)
    std_loss = torch.mean(F.relu(1.0 - std_pred)) + torch.mean(F.relu(1.0 - std_target))
    
    # 3. Covariance Loss (Off-diagonal feature decorrelation)
    num_tokens, num_features = pred_cdr.shape
    cov_pred = (pred_c.T @ pred_c) / (num_tokens - 1)
    cov_target = (target_c.T @ target_c) / (num_tokens - 1)
    
    mask = ~torch.eye(num_features, device=pred.device).bool()
    cov_loss = (cov_pred[mask].pow(2).sum() + cov_target[mask].pow(2).sum()) / num_features
    
    return (sim_coeff * sim_loss) + (std_coeff * std_loss) + (cov_coeff * cov_loss)


class StructuralJEPAEngine:
    def __init__(self, embed_dim: int = 256, ema_decay: float = 0.995):
        self.ema_decay = ema_decay
        self.context_encoder = RigidResidueEncoder(embed_dim=embed_dim)
        self.predictor = JEPASequencePredictor(embed_dim=embed_dim)
        
        # Instantiate Target Encoder via deepcopy; decouple from default autograd
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for param in self.target_encoder.parameters():
            param.requires_grad = False
            
    def update_target_ema(self):
        with torch.no_grad():
            for c_param, t_param in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
                t_param.data.mul_(self.ema_decay).add_(c_param.data, alpha=1.0 - self.ema_decay)

    def step(self, optimizer: torch.optim.Optimizer, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        self.context_encoder.train()
        self.predictor.train()
        optimizer.zero_grad()
        
        # Unpack inputs matching your exact dataset dimensions
        target_coords = batch['target_coords']  # [B, 387, 37, 3]
        context_coords = batch['context_coords']  # [B, 387, 37, 3] (with CDR regions zeroed)
        cdr_mask = batch['cdr_mask']  # [B, 387] (True for loop tokens)
        
        # 1. Latent Target Extraction (Stop-Grad Context)
        with torch.no_grad():
            self.target_encoder.eval()
            target_latents = self.target_encoder(target_coords, cdr_mask, is_context=False)
            
        # 2. Context Latent Ingestion (Masked inputs swapped for learnable token)
        context_latents = self.context_encoder(context_coords, cdr_mask, is_context=True)
        
        # 3. Latent Space Sequence Filling via Predictor
        predicted_latents = self.predictor(context_latents)
        
        # 4. Masked Optimization Objective
        loss = masked_vicreg_loss(predicted_latents, target_latents, cdr_mask)
        loss.backward()
        optimizer.step()
        
        # 5. EMA Update & Validation Checking
        pre_update_weight = next(self.target_encoder.parameters()).clone()
        self.update_target_ema()
        post_update_weight = next(self.target_encoder.parameters())
        ema_functional = not torch.equal(pre_update_weight, post_update_weight)
        
        # 6. Spectral Monitoring (Isolate target loops to inspect dimensionality)
        with torch.no_grad():
            isolated_targets = target_latents[cdr_mask]
            centered = isolated_targets - isolated_targets.mean(dim=0)
            s = torch.linalg.svdvals(centered)
            s_norm = s / (s.sum() + 1e-8)
            eff_rank = torch.exp(-torch.sum(s_norm * torch.log(s_norm + 1e-8))).item()
            
        return {
            "loss": loss.item(),
            "ema_step_valid": ema_functional,
            "cdr_latent_effective_rank": eff_rank
        }