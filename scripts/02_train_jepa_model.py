from pathlib import Path
import random
import torch
from torch.utils.data import DataLoader

from train.jepa import (
    AntibodyComplexPairDataset,
    BackboneLoopEngine,
    pad_and_collate_complexes,
)
from train.split import leakage_safe_split, load_benchmark_references

SEED = 1337
random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PREPPED_DIR = Path("../data/pdbs/prepped")
MASKED_DIR = Path("../data/pdbs/masked")
BENCHMARK_XLSX = Path("../paper/benchmarks/antibody_benchmarks.xlsx")

dataset = AntibodyComplexPairDataset(PREPPED_DIR, MASKED_DIR)
print(f"Paired samples: {len(dataset)}")
if dataset.skipped_sample_keys:
    print(f"Skipped unpaired samples: {dataset.skipped_sample_keys}")
print(f"Using device: {DEVICE}")


## Build train/validation loaders
import os

benchmark_references = load_benchmark_references(BENCHMARK_XLSX)
split_cache_path = Path("../data/cache/leakage_safe_split_manifest.json")
train_ds, val_ds, data_provenance = leakage_safe_split(
    dataset,
    benchmark_references,
    validation_fraction=0.1,
    benchmark_identity_threshold=0.95,
    seed=SEED,
    cache_path=split_cache_path,
)

## Throughput-tuned defaults for larger datasets.
batch_size = 64 if DEVICE.type == "cuda" else 8
num_workers = min(8, max(1, (os.cpu_count() or 1) - 1))
pin_memory = DEVICE.type == "cuda"
loader_kwargs = {
    "batch_size": batch_size,
    "collate_fn": pad_and_collate_complexes,
    "drop_last": False,
    "num_workers": num_workers,
    "pin_memory": pin_memory,
}
if num_workers > 0:
    loader_kwargs["persistent_workers"] = True
    loader_kwargs["prefetch_factor"] = 4

train_loader = DataLoader(
    train_ds,
    shuffle=True,
    **loader_kwargs,
    )

val_loader = DataLoader(
    val_ds,
    shuffle=False,
    **loader_kwargs,
    )

print(f"Train samples: {len(train_ds):,} | Val samples: {len(val_ds):,}")
print(f"Split cache: {split_cache_path}")
print(f"DataLoader config: batch_size={batch_size}, num_workers={num_workers}, pin_memory={pin_memory}")


def move_batch_to_device(batch, device):
    out = {}
    non_blocking = device.type == "cuda"
    for key, value in batch.items():
        if torch.is_tensor(value):
            out[key] = value.to(device, non_blocking=non_blocking)
        else:
            out[key] = value
    return out

import time

MODEL_CONFIG = {
    "embed_dim": 192,
    "spatial_representation": "local_frame",
    "diffusion_coordinate_frame": "framework",
    "diffusion_config": {"num_steps": 100, "schedule": "cosine", "auxiliary_min_snr": 0.1},
}
engine = BackboneLoopEngine(**MODEL_CONFIG).to(DEVICE)
optimizer = engine.configure_optimizer(lr=1e-4, weight_decay=1e-2)
engine.fit_global_sidechain_templates(train_loader, DEVICE)

if DEVICE.type == "cuda":
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

## Print the size of the model parameters
total_params = sum(p.numel() for p in engine.parameters())
print(f"Total model parameters: {total_params:,}")

## Define checkpoint directory and path
checkpoint_dir = Path("../data/models")
checkpoint_dir.mkdir(parents=True, exist_ok=True)
checkpoint_path = checkpoint_dir / f"kukulu_20260909_001.pt"
best_val_loss = float("inf")

N_EPOCHS = 100
val_every = 1

for epoch in range(N_EPOCHS):
    epoch_start = time.perf_counter()
    train_loss = 0.0
    train_jepa = 0.0
    train_diffusion = 0.0
    train_boundary = 0.0
    train_backbone = 0.0
    train_atom = 0.0
    train_coord = 0.0
    train_residue = 0.0
    train_alignment_duplicates = 0
    train_alignment_mismatches = 0
    train_alignment_fallbacks = 0
    train_alignment_failures = 0

    for step_idx, batch in enumerate(train_loader, start=1):
        alignment_summary = batch.get("alignment_summary", {})
        train_alignment_duplicates += int(alignment_summary.get("masked_duplicates_removed", 0) or 0)
        train_alignment_mismatches += int(alignment_summary.get("residue_name_mismatches", 0) or 0)
        train_alignment_fallbacks += int(alignment_summary.get("alignment_fallback_used", 0) or 0)
        train_alignment_failures += int(alignment_summary.get("alignment_failures", 0) or 0)

        batch = move_batch_to_device(batch, DEVICE)
        metrics = engine.step(optimizer, batch)
        train_loss += metrics["loss"]
        train_jepa += metrics["jepa_loss"]
        train_diffusion += metrics["diffusion_loss"]
        train_boundary += metrics["boundary_loss"]
        train_backbone += metrics["backbone_loss"]
        train_atom += metrics["atom_bce_loss"]
        train_coord += metrics["coord_loss"]
        train_residue += metrics["residue_ce_loss"]

        if step_idx % 50 == 0:
            elapsed = time.perf_counter() - epoch_start
            print(
                f"Epoch {epoch + 1:02d} step {step_idx:04d}/{len(train_loader):04d} | "
                f"elapsed={elapsed/60:.1f}m | "
                f"align(dup={train_alignment_duplicates}, mismatch={train_alignment_mismatches}, "
                f"fallback={train_alignment_fallbacks}, fail={train_alignment_failures})"
            )

    train_steps = max(1, len(train_loader))
    train_loss /= train_steps
    train_jepa /= train_steps
    train_diffusion /= train_steps
    train_boundary /= train_steps
    train_backbone /= train_steps
    train_atom /= train_steps
    train_coord /= train_steps
    train_residue /= train_steps

    val_loss = float("nan")
    val_jepa = float("nan")
    val_diffusion = float("nan")
    val_boundary = float("nan")
    val_backbone = float("nan")
    val_atom = float("nan")
    val_coord = float("nan")
    val_residue = float("nan")
    val_alignment_duplicates = 0
    val_alignment_mismatches = 0
    val_alignment_fallbacks = 0
    val_alignment_failures = 0

    run_validation = ((epoch + 1) % val_every == 0)
    if run_validation:
        val_loss = 0.0
        val_jepa = 0.0
        val_diffusion = 0.0
        val_boundary = 0.0
        val_backbone = 0.0
        val_atom = 0.0
        val_coord = 0.0
        val_residue = 0.0

        with torch.no_grad():
            for batch in val_loader:
                alignment_summary = batch.get("alignment_summary", {})
                val_alignment_duplicates += int(alignment_summary.get("masked_duplicates_removed", 0) or 0)
                val_alignment_mismatches += int(alignment_summary.get("residue_name_mismatches", 0) or 0)
                val_alignment_fallbacks += int(alignment_summary.get("alignment_fallback_used", 0) or 0)
                val_alignment_failures += int(alignment_summary.get("alignment_failures", 0) or 0)

                batch = move_batch_to_device(batch, DEVICE)
                val_metrics = engine.evaluate_batch(batch)
                val_loss += val_metrics["loss"]
                val_jepa += val_metrics["jepa_loss"]
                val_diffusion += val_metrics["diffusion_loss"]
                val_boundary += val_metrics["boundary_loss"]
                val_backbone += val_metrics["backbone_loss"]
                val_atom += val_metrics["atom_bce_loss"]
                val_coord += val_metrics["coord_loss"]
                val_residue += val_metrics["residue_ce_loss"]

        val_steps = max(1, len(val_loader))
        val_loss /= val_steps
        val_jepa /= val_steps
        val_diffusion /= val_steps
        val_boundary /= val_steps
        val_backbone /= val_steps
        val_atom /= val_steps
        val_coord /= val_steps
        val_residue /= val_steps

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "context_encoder": engine.context_encoder.state_dict(),
                    "predictor": engine.predictor.state_dict(),
                    "diffusion_head": engine.diffusion_head.state_dict(),
                    "target_encoder": engine.target_encoder.state_dict(),
                    "global_sidechain_template_mean": engine.global_sidechain_template_mean,
                    "global_sidechain_template_count": engine.global_sidechain_template_count,
                    "model_config": MODEL_CONFIG,
                    "data_provenance": data_provenance,
                    "best_val_loss": best_val_loss,
                    "epoch": epoch + 1,
                },
                checkpoint_path,
            )

    epoch_minutes = (time.perf_counter() - epoch_start) / 60.0
    print(
        f"Epoch {epoch + 1:02d}/{N_EPOCHS} ({epoch_minutes:.1f} min) | "
        f"train_loss={train_loss:.4f} "
        f"(jepa={train_jepa:.4f}, diff={train_diffusion:.4f}, boundary={train_boundary:.4f}, backbone={train_backbone:.4f}, atom={train_atom:.4f}, coord={train_coord:.4f}, residue={train_residue:.4f}) | "
        f"val_loss={val_loss:.4f} "
        f"(jepa={val_jepa:.4f}, diff={val_diffusion:.4f}, boundary={val_boundary:.4f}, backbone={val_backbone:.4f}, atom={val_atom:.4f}, coord={val_coord:.4f}, residue={val_residue:.4f})"
    )
    print(
        f"Alignment warnings | train: dup={train_alignment_duplicates}, mismatch={train_alignment_mismatches}, "
        f"fallback={train_alignment_fallbacks}, fail={train_alignment_failures} | "
        f"val: dup={val_alignment_duplicates}, mismatch={val_alignment_mismatches}, "
        f"fallback={val_alignment_fallbacks}, fail={val_alignment_failures}"
    )

print(f"Best checkpoint: {checkpoint_path} (val_loss={best_val_loss:.4f})")



## Generate CDR loops from one masked PDB and export a single generated PDB file
from pathlib import Path
import importlib
import torch
import train.jepa as jepa_module

importlib.reload(jepa_module)
BackboneLoopEngine = jepa_module.BackboneLoopEngine

if "DEVICE" not in globals():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if "PREPPED_DIR" not in globals():
    PREPPED_DIR = Path("../data/pdbs/prepped")
if "MASKED_DIR" not in globals():
    MASKED_DIR = Path("../data/pdbs/masked")

checkpoint_path = Path("../data/models/kukulu_20260909_001.pt")
if not checkpoint_path.exists():
    raise FileNotFoundError(f"Train Cell 5 first; compatible checkpoint not found: {checkpoint_path}")

torch_version = tuple(int(part) for part in torch.__version__.split("+", 1)[0].split(".")[:2])
if torch_version < (2, 6):
    raise RuntimeError("PyTorch 2.6 or newer is required for safe checkpoint loading")
ckpt = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)

model_config = ckpt.get("model_config")
if not isinstance(model_config, dict):
    raise RuntimeError("Compatible checkpoint is missing model_config")

engine = BackboneLoopEngine(**model_config).to(DEVICE)
engine.context_encoder.load_state_dict(ckpt["context_encoder"])
engine.predictor.load_state_dict(ckpt["predictor"])
engine.diffusion_head.load_state_dict(ckpt["diffusion_head"])
engine.target_encoder.load_state_dict(ckpt["target_encoder"])
if ckpt.get("global_sidechain_template_mean") is not None:
    engine.load_global_sidechain_templates(
        ckpt["global_sidechain_template_mean"],
        ckpt["global_sidechain_template_count"],
    )
print(f"Loaded checkpoint: {checkpoint_path}")

input_masked_pdb = MASKED_DIR / "8dz4__WX__I_masked.pdb"
output_dir = Path("../data/pdbs/generated")

generated_pdb_path = engine.generate_from_masked_pdb(
    masked_pdb_path=input_masked_pdb,
    prepped_dir=PREPPED_DIR,
    output_dir=output_dir,
    device=DEVICE,
    atom_presence_threshold=0.5,
    sample_residues=True,
    residue_temperature=1.2,
    use_global_templates=False,
    infer_residues=False,
)

print(f"Wrote generated structure with predicted CDR residues: {generated_pdb_path}")