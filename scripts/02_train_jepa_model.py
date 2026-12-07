"""Runnable version of 02_train_jepa_model.ipynb."""

from __future__ import annotations

import os
import random
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from train.ipsae_loop import IPSAETrainingConfig, fit_with_ipsae
from train.ipsae_reward import ESMFoldIPSAEScorer
from train.jepa import (
    AntibodyComplexPairDataset,
    BackboneLoopEngine,
    pad_and_collate_complexes,
)


SEED = 1337
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"
PREPPED_DIR = DATA_DIR / "pdbs" / "prepped"
MASKED_DIR = DATA_DIR / "pdbs" / "masked"


def build_loaders(dataset, device):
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
        train_indices = [
            index
            for group_id in group_ids
            if group_id not in val_groups
            for index in groups[group_id]
        ]
        val_indices = [
            index
            for group_id in group_ids
            if group_id in val_groups
            for index in groups[group_id]
        ]
        train_ds = Subset(dataset, train_indices)
        val_ds = Subset(dataset, val_indices)
    else:
        train_ds = dataset
        val_ds = dataset
        print(
            "WARNING: only one structure group; validation metrics are "
            "training-set diagnostics only."
        )

    batch_size = 32 if device.type == "cuda" else 8
    num_workers = min(8, max(1, (os.cpu_count() or 1) - 1))
    loader_kwargs = {
        "batch_size": batch_size,
        "collate_fn": pad_and_collate_complexes,
        "drop_last": False,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        loader_kwargs.update(persistent_workers=True, prefetch_factor=2)

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    print(f"Structure groups: {len(group_ids):,}")
    print(f"Train samples: {len(train_ds):,} | Val samples: {len(val_ds):,}")
    print(f"DataLoader config: batch_size={batch_size}, num_workers={num_workers}")
    return train_loader, val_loader


def move_batch_to_device(batch, device):
    non_blocking = device.type == "cuda"
    return {
        key: value.to(device, non_blocking=non_blocking)
        if torch.is_tensor(value)
        else value
        for key, value in batch.items()
    }


def train(device):
    random.seed(SEED)
    torch.manual_seed(SEED)

    dataset = AntibodyComplexPairDataset(PREPPED_DIR, MASKED_DIR)
    print(f"Paired samples: {len(dataset)}")
    if dataset.skipped_sample_keys:
        print(f"Skipped unpaired samples: {dataset.skipped_sample_keys}")
    print(f"Using device: {device}")

    train_loader, val_loader = build_loaders(dataset, device)

    model_config = {
        "embed_dim": 192,
        "interface_loss_weight": 2.0,
    }
    training_config = IPSAETrainingConfig(
        epochs=100,
        early_stopping_patience=15,
        reward_every=100,
        reward_weight=1.0,
        reward_temperature=1.0,
        validation_interval=5,
        checkpoint_scale=20.0,
        max_grad_norm=1.0,
        seed=SEED,
    )

    engine = BackboneLoopEngine(**model_config).to(device)
    optimizer = engine.configure_optimizer(lr=1e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4,
        min_lr=1e-6,
    )
    ipsae_scorer = ESMFoldIPSAEScorer(
        model_id="biohub/ESMFold2-Fast",
        device=device,
        num_loops=3,
        num_sampling_steps=50,
        num_diffusion_samples=25,
        max_samples=1,
        seed=SEED,
    )

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(f"Total model parameters: {sum(p.numel() for p in engine.parameters()):,}")
    print(
        "ipSAE rewards: "
        f"every {training_config.reward_every} steps, "
        f"weight={training_config.reward_weight}, "
        f"temperature={training_config.reward_temperature}, "
        f"fold ensemble={ipsae_scorer.num_diffusion_samples}"
    )

    checkpoint_path = DATA_DIR / "models" / "kukulu_20260911_ipsae.pt"
    training_result = fit_with_ipsae(
        engine=engine,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        ipsae_scorer=ipsae_scorer,
        device=device,
        checkpoint_path=checkpoint_path,
        model_config=model_config,
        config=training_config,
    )
    print(
        f"Best checkpoint: {training_result['checkpoint_path']} "
        f"(objective={training_result['best_validation_objective']:.4f}, "
        f"ipSAE={training_result['best_validation_ipsae']})"
    )
    return checkpoint_path


def generate_candidate(checkpoint_path, device):
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Run the training step first; checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_config = checkpoint.get("model_config")
    if not isinstance(model_config, dict):
        raise RuntimeError("Compatible checkpoint is missing model_config")

    engine = BackboneLoopEngine(**model_config).to(device)
    engine.context_encoder.load_state_dict(checkpoint["context_encoder"])
    engine.predictor.load_state_dict(checkpoint["predictor"])
    engine.diffusion_head.load_state_dict(checkpoint["diffusion_head"])
    engine.target_encoder.load_state_dict(checkpoint["target_encoder"])
    print(f"Loaded checkpoint: {checkpoint_path}")

    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)

    generated_pdb_path = engine.generate_from_masked_pdb(
        masked_pdb_path=MASKED_DIR / "8dz4__WX__I_masked.pdb",
        prepped_dir=PREPPED_DIR,
        output_dir=DATA_DIR / "pdbs" / "generated",
        device=device,
        sample_residues=True,
        residue_temperature=0.8,
        use_global_templates=False,
        infer_residues=False,
    )
    print(
        "Candidate for independent complex and affinity ranking: "
        f"{generated_pdb_path}"
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = train(device)
    generate_candidate(checkpoint_path, device)


if __name__ == "__main__":
    main()
