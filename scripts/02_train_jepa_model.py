"""Runnable version of 02_train_jepa_model.ipynb."""

from __future__ import annotations

import argparse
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


def _resolve_reward_device(requested, train_device):
    """Pick the device ESMFold2 folds on.

    ``auto`` moves folding to a second GPU when the job was allocated one. The reward
    is scored while the training graph for the current batch is still resident, so a
    separate GPU removes that contention rather than merely reducing it.
    """
    if requested and requested != "auto":
        return torch.device(requested)
    if train_device.type == "cuda" and torch.cuda.device_count() > 1:
        return torch.device("cuda:1")
    return train_device


def _resolve_resume_path(requested, checkpoint_path, fallback_path=None):
    """Map ``--resume`` onto a file on disk.

    With no explicit path it searches the rolling ``*_last.pt`` and then the best
    checkpoint, first for the file this run will write and then for the default one.
    The second pair matters because starting a new training phase means resuming
    from the previous run while writing somewhere new, so
    ``--resume --checkpoint <a file that does not exist yet>`` has to find the
    previous run rather than fail.
    """
    if requested is None:
        return None
    if requested != "auto":
        path = Path(requested)
        if not path.exists():
            raise FileNotFoundError(f"--resume {path} does not exist")
        return path

    candidates: list[Path] = []
    for base in (checkpoint_path, fallback_path):
        if base is None:
            continue
        base = Path(base)
        for candidate in (
            base.with_name(f"{base.stem}_last{base.suffix}"),
            base,
        ):
            if candidate not in candidates:
                candidates.append(candidate)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "--resume was requested but none of these exist: "
        + ", ".join(str(candidate) for candidate in candidates)
    )


def build_loaders(dataset, device, batch_size=None):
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

    if batch_size is None:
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


def train(device, args):
    random.seed(SEED)
    torch.manual_seed(SEED)

    dataset = AntibodyComplexPairDataset(PREPPED_DIR, MASKED_DIR)
    print(f"Paired samples: {len(dataset)}")
    if dataset.skipped_sample_keys:
        print(f"Skipped unpaired samples: {dataset.skipped_sample_keys}")
    print(f"Using device: {device}")

    train_loader, val_loader = build_loaders(dataset, device, args.batch_size)

    model_config = {
        "embed_dim": 192,
        "interface_loss_weight": 2.0,
    }
    training_config = IPSAETrainingConfig(
        epochs=args.epochs,
        early_stopping_patience=15,
        reward_every=args.reward_every,
        reward_weight=args.reward_weight,
        reward_temperature=args.reward_temperature,
        reward_group_size=args.reward_group_size,
        reward_advantage_norm=not args.no_advantage_norm,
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
    reward_device = _resolve_reward_device(args.reward_device, device)
    # Folding several diffusion samples in one call is much faster but allocates all
    # of their activations at once. That is safe when folding has a GPU to itself and
    # was the original OOM, so default to the whole ensemble there and one at a time
    # when it shares a GPU with the training graph.
    if args.fold_chunk is not None:
        fold_chunk = args.fold_chunk
    else:
        fold_chunk = args.fold_ensemble if reward_device != device else 1
    if reward_device != device:
        print(f"ipSAE folding device: {reward_device} (training on {device})")
    ipsae_scorer = ESMFoldIPSAEScorer(
        model_id="biohub/ESMFold2-Fast",
        device=reward_device,
        num_loops=3,
        num_sampling_steps=50,
        num_diffusion_samples=args.fold_ensemble,
        fold_chunk=fold_chunk,
        max_samples=1,
        ensemble_reduction=args.ensemble_reduction,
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
        f"group={training_config.reward_group_size}"
        f"{' (normalised)' if training_config.reward_advantage_norm else ''}, "
        f"fold ensemble={ipsae_scorer.num_diffusion_samples} "
        f"in chunks of {ipsae_scorer.fold_chunk} "
        f"reduced by {ipsae_scorer.ensemble_reduction}"
    )
    print(
        f"  folds per scoring event: "
        f"{training_config.reward_group_size * ipsae_scorer.num_diffusion_samples}"
    )

    default_checkpoint = DATA_DIR / "models" / "kukulu_20261217_ipsae.pt"
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else default_checkpoint
    resume_from = _resolve_resume_path(args.resume, checkpoint_path, default_checkpoint)
    if resume_from is not None:
        print(f"Resuming from {resume_from}")
    print(f"Writing checkpoints to {checkpoint_path}")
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
        resume_from=resume_from,
        reset_objective=args.reset_best,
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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        metavar="CHECKPOINT",
        help=(
            "Resume training from a checkpoint. With no value, use the rolling "
            "'<name>_last.pt' written each epoch, falling back to the best "
            "checkpoint, and then to the same pair for the default checkpoint path "
            "so a new --checkpoint still continues from the previous run."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Override the checkpoint path written during training.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Total epochs, counting those already completed in a resumed run.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Training batch size (default: 32 on GPU, 8 on CPU).",
    )
    parser.add_argument(
        "--reward-device",
        default="auto",
        help=(
            "Device for ESMFold2 ipSAE folding. 'auto' uses a second GPU when the job "
            "has one, otherwise the training device."
        ),
    )
    parser.add_argument(
        "--reset-best",
        action="store_true",
        help=(
            "When resuming, keep the weights but discard the stored best objective, "
            "early-stopping counter and best ipSAE. Use this whenever the reward "
            "settings changed, since the old best is not comparable with the new one."
        ),
    )
    parser.add_argument(
        "--reward-group-size",
        type=int,
        default=4,
        help=(
            "Sequences sampled per complex per scoring event. Above 1 the advantage "
            "is taken within the group, so a complex whose samples all score alike "
            "contributes no gradient (default: 4)."
        ),
    )
    parser.add_argument(
        "--no-advantage-norm",
        action="store_true",
        help="Do not divide group advantages by the group's spread.",
    )
    parser.add_argument(
        "--fold-ensemble",
        type=int,
        default=8,
        help=(
            "ESMFold2 diffusion samples folded per sampled sequence. ipSAE is 0 for "
            "any fold that misses the interface, so a larger ensemble is what makes "
            "a sequence's score graded rather than near-binary (default: 4)."
        ),
    )
    parser.add_argument(
        "--fold-chunk",
        type=int,
        default=None,
        help=(
            "Diffusion samples folded per call. Default: the whole ensemble when "
            "folding has its own GPU, otherwise 1. A chunk that runs out of memory "
            "falls back to single folds rather than losing the score."
        ),
    )
    parser.add_argument(
        "--ensemble-reduction",
        default="mean",
        choices=("mean", "max", "median"),
        help=(
            "How one sequence's folded ensemble becomes a reward. 'median' was the "
            "old behaviour and is 0 unless half the folds score (default: mean)."
        ),
    )
    parser.add_argument(
        "--reward-weight", type=float, default=1.0, help="Weight of the policy term."
    )
    parser.add_argument(
        "--reward-temperature",
        type=float,
        default=1.0,
        help="Sampling temperature for the scored sequences.",
    )
    parser.add_argument(
        "--reward-every",
        type=int,
        default=100,
        help="Optimizer steps between scoring events (default: 100).",
    )
    parser.add_argument(
        "--skip-generate",
        action="store_true",
        help="Stop after training instead of generating a candidate complex.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = train(device, args)
    if args.skip_generate:
        return
    generate_candidate(checkpoint_path, device)


if __name__ == "__main__":
    main()
