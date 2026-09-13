from pathlib import Path
import random
import torch
from torch.utils.data import DataLoader, random_split

from train.jepa import (
    AntibodyComplexPairDataset,
    BackboneLoopEngine,
    pad_and_collate_complexes,
)

SEED = 1337
random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PREPPED_DIR = Path("../data/pdbs/prepped")
MASKED_DIR = Path("../data/pdbs/masked")

dataset = AntibodyComplexPairDataset(PREPPED_DIR, MASKED_DIR)
print(f"Paired samples: {len(dataset)}")
if dataset.skipped_sample_keys:
    print(f"Skipped unpaired samples: {dataset.skipped_sample_keys}")
print(f"Using device: {DEVICE}")


## Build leakage-resistant train/validation loaders
import os
from collections import defaultdict
from torch.utils.data import Subset

## Keep all variants from the same source structure in one split.
groups = defaultdict(list)
for index, (prepped_path, _) in enumerate(dataset.pairs):
    structure_id = prepped_path.stem.split("__", 1)[0].lower()
    groups[structure_id].append(index)

group_ids = sorted(groups)
split_generator = random.Random(SEED)
split_generator.shuffle(group_ids)

if len(group_ids) > 1:
    val_group_count = max(1, round(0.1 * len(group_ids)))
    val_groups = set(group_ids[:val_group_count])
    train_indices = [index for group_id in group_ids if group_id not in val_groups for index in groups[group_id]]
    val_indices = [index for group_id in group_ids if group_id in val_groups for index in groups[group_id]]
    train_ds = Subset(dataset, train_indices)
    val_ds = Subset(dataset, val_indices)
else:
    ## A one-complex dataset cannot provide an independent validation estimate.
    train_ds = dataset
    val_ds = dataset
    print("WARNING: only one structure group; validation metrics are training-set diagnostics only.")

batch_size = 32 if DEVICE.type == "cuda" else 8
num_workers = min(8, max(1, (os.cpu_count() or 1) - 1))
loader_kwargs = {
    "batch_size": batch_size,
    "collate_fn": pad_and_collate_complexes,
    "drop_last": False,
    "num_workers": num_workers,
    "pin_memory": DEVICE.type == "cuda",
}
if num_workers > 0:
    loader_kwargs.update(persistent_workers=True, prefetch_factor=4)

train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

print(f"Structure groups: {len(group_ids):,}")
print(f"Train samples: {len(train_ds):,} | Val samples: {len(val_ds):,}")
print(f"DataLoader config: batch_size={batch_size}, num_workers={num_workers}")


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
    "embed_dim": 384,
    "interface_loss_weight": 2.0,
}
engine = BackboneLoopEngine(**MODEL_CONFIG).to(DEVICE)
optimizer = engine.configure_optimizer(lr=1e-4, weight_decay=1e-2)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-6
)

if DEVICE.type == "cuda":
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

total_params = sum(parameter.numel() for parameter in engine.parameters())
print(f"Total model parameters: {total_params:,}")

checkpoint_dir = Path("../data/models")
checkpoint_dir.mkdir(parents=True, exist_ok=True)
checkpoint_path = checkpoint_dir / "kukulu_20260912_8M.pt"
best_val_loss = float("inf")
epochs_without_improvement = 0

N_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 15
METRIC_KEYS = (
    "loss", "jepa_loss", "diffusion_loss", "boundary_loss",
    "backbone_loss", "interface_loss", "contact_loss", "clash_loss",
    "atom_bce_loss", "coord_loss", "residue_ce_loss",
)

def run_epoch(loader, training):
    totals = {key: 0.0 for key in METRIC_KEYS}
    for step_index, batch in enumerate(loader, start=1):
        batch = move_batch_to_device(batch, DEVICE)
        metrics = engine.step(optimizer, batch) if training else engine.evaluate_batch(batch)
        for key in METRIC_KEYS:
            totals[key] += metrics[key]
        if training and step_index % 50 == 0:
            print(f"  step {step_index:04d}/{len(loader):04d}")
    steps = max(1, len(loader))
    return {key: value / steps for key, value in totals.items()}


for epoch in range(N_EPOCHS):
    epoch_start = time.perf_counter()
    torch.manual_seed(SEED + epoch)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(SEED + epoch)
    train_metrics = run_epoch(train_loader, training=True)

    ## Fix diffusion timesteps/noise so validation is comparable across epochs.
    torch.manual_seed(SEED + 10_000)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(SEED + 10_000)
    with torch.no_grad():
        val_metrics = run_epoch(val_loader, training=False)

    scheduler.step(val_metrics["loss"])
    improved = val_metrics["loss"] < best_val_loss - 1e-4
    if improved:
        best_val_loss = val_metrics["loss"]
        epochs_without_improvement = 0
        torch.save(
            {
                "context_encoder": engine.context_encoder.state_dict(),
                "predictor": engine.predictor.state_dict(),
                "diffusion_head": engine.diffusion_head.state_dict(),
                "target_encoder": engine.target_encoder.state_dict(),
                "optimizer": optimizer.state_dict(),
                "model_config": MODEL_CONFIG,
                "best_val_loss": best_val_loss,
                "epoch": epoch + 1,
                "split_seed": SEED,
            },
            checkpoint_path,
        )
    else:
        epochs_without_improvement += 1

    epoch_minutes = (time.perf_counter() - epoch_start) / 60.0
    lr = optimizer.param_groups[0]["lr"]
    print(
        f"Epoch {epoch + 1:03d}/{N_EPOCHS} ({epoch_minutes:.1f} min, lr={lr:.2e}) | "
        f"train={train_metrics['loss']:.4f} val={val_metrics['loss']:.4f} | "
        f"val residue={val_metrics['residue_ce_loss']:.4f} "
        f"interface={val_metrics['interface_loss']:.4f} "
        f"contact={val_metrics['contact_loss']:.4f} clash={val_metrics['clash_loss']:.4f}"
    )

    if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
        print(f"Early stopping after {epoch + 1} epochs.")
        break

print(f"Best checkpoint: {checkpoint_path} (val_loss={best_val_loss:.4f})")
