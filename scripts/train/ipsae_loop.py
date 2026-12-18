from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch


@dataclass(frozen=True)
class IPSAETrainingConfig:
    epochs: int = 100
    early_stopping_patience: int = 15
    reward_every: int = 100
    reward_weight: float = 1.0
    reward_temperature: float = 1.0
    reward_group_size: int = 4
    reward_advantage_norm: bool = True
    validation_interval: int = 5
    checkpoint_scale: float = 20.0
    max_grad_norm: float = 1.0
    seed: int = 1337

    def __post_init__(self) -> None:
        if self.reward_every <= 0 or self.validation_interval <= 0:
            raise ValueError("reward_every and validation_interval must be positive")
        if self.reward_weight < 0 or self.reward_temperature <= 0:
            raise ValueError("reward_weight must be nonnegative and reward_temperature positive")
        if self.reward_group_size < 1:
            raise ValueError("reward_group_size must be at least 1")


METRIC_KEYS = (
    "loss",
    "jepa_loss",
    "diffusion_loss",
    "boundary_loss",
    "backbone_loss",
    "interface_loss",
    "contact_loss",
    "clash_loss",
    "atom_bce_loss",
    "coord_loss",
    "residue_ce_loss",
    "policy_reward_loss",
)


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    non_blocking = device.type == "cuda"
    return {
        key: value.to(device, non_blocking=non_blocking) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def _run_epoch(
    loader: Iterator[dict[str, Any]],
    *,
    training: bool,
    engine: Any,
    optimizer: torch.optim.Optimizer,
    ipsae_scorer: Any,
    device: torch.device,
    config: IPSAETrainingConfig,
    global_step: int,
) -> tuple[dict[str, float], int]:
    totals = {key: 0.0 for key in METRIC_KEYS}
    sample_total = 0
    reward_total = 0.0
    reward_count = 0

    for step_index, raw_batch in enumerate(loader, start=1):
        batch = _move_batch_to_device(raw_batch, device)
        batch_size = len(batch["sample_name"])
        if training:
            global_step += 1
            reward_scorer = ipsae_scorer if global_step % config.reward_every == 0 else None
            metrics = engine.step(
                optimizer,
                batch,
                reward_scorer=reward_scorer,
                reward_weight=config.reward_weight,
                reward_temperature=config.reward_temperature,
                reward_group_size=config.reward_group_size,
                reward_advantage_norm=config.reward_advantage_norm,
                max_grad_norm=config.max_grad_norm,
            )
        else:
            metrics = engine.evaluate_batch(batch)

        for key in METRIC_KEYS:
            totals[key] += float(metrics.get(key, 0.0)) * batch_size
        sample_total += batch_size
        if training:
            scored = int(metrics["ipsae_scored_count"])
            reward_total += float(metrics["ipsae_reward"]) * scored
            reward_count += scored
        if training and step_index % 50 == 0:
            print(f"  step {step_index:04d}/{len(loader):04d}")

    result = {key: value / max(1, sample_total) for key, value in totals.items()}
    result["ipsae_reward"] = reward_total / max(1, reward_count)
    result["ipsae_scored_count"] = float(reward_count)
    return result, global_step


def _measure_validation_ipsae(
    probe_batch: dict[str, Any],
    engine: Any,
    ipsae_scorer: Any,
    device: torch.device,
    config: IPSAETrainingConfig,
) -> float | None:
    torch.manual_seed(config.seed + 20_000)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed + 20_000)
    batch = _move_batch_to_device(probe_batch, device)
    generated = engine.generate_loops(
        batch,
        sample_residues=True,
        residue_temperature=config.reward_temperature,
    )
    rewards, scored_mask = ipsae_scorer(batch, generated["pred_residue_ids"])
    if not scored_mask.any():
        # The scorer skips samples it cannot fold (a CUDA OOM, for instance). Report
        # the epoch as unscored instead of aborting an otherwise healthy run; the
        # caller already treats ``None`` as "no ipSAE measurement this epoch".
        print("WARNING: validation ipSAE scorer returned no scored examples", flush=True)
        return None
    return float(rewards[scored_mask].mean().item())


def _restore_training_state(
    resume_from: str | Path,
    *,
    engine: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    device: torch.device,
    steps_per_epoch: int,
) -> dict[str, Any]:
    """Reload a checkpoint written by :func:`fit_with_ipsae`.

    Everything the loop mutates is restored, the best-objective bookkeeping included:
    without it the first epoch after a restart always counts as an improvement and
    overwrites the very checkpoint being resumed from.
    """
    resume_path = Path(resume_from)
    if not resume_path.exists():
        raise FileNotFoundError(f"Cannot resume; checkpoint not found: {resume_path}")

    state = torch.load(resume_path, map_location=device, weights_only=False)
    for module_name in ("context_encoder", "predictor", "diffusion_head", "target_encoder"):
        getattr(engine, module_name).load_state_dict(state[module_name])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if "grad_scaler" in state and hasattr(engine, "grad_scaler"):
        engine.grad_scaler.load_state_dict(state["grad_scaler"])
    if "reward_baseline" in state:
        engine.reward_baseline = state["reward_baseline"]

    start_epoch = int(state.get("epoch", 0))
    # Checkpoints written before this field existed only record the epoch; approximate
    # the step count from it so the ``reward_every`` cadence stays roughly aligned.
    restored = {
        "epoch": start_epoch,
        "global_step": int(
            state.get("global_step", start_epoch * max(1, steps_per_epoch))
        ),
        "best_validation_objective": float(
            state.get("best_validation_objective", float("inf"))
        ),
        "best_validation_ipsae": state.get("best_validation_ipsae"),
        "epochs_without_improvement": int(state.get("epochs_without_improvement", 0)),
    }
    print(
        f"Resumed from {resume_path} | next epoch {start_epoch + 1} | "
        f"global_step {restored['global_step']} | "
        f"best objective {restored['best_validation_objective']:.4f}",
        flush=True,
    )
    return restored


def fit_with_ipsae(
    *,
    engine: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    train_loader: Iterator[dict[str, Any]],
    val_loader: Iterator[dict[str, Any]],
    ipsae_scorer: Any,
    device: torch.device,
    checkpoint_path: str | Path,
    model_config: dict[str, Any],
    config: IPSAETrainingConfig = IPSAETrainingConfig(),
    resume_from: str | Path | None = None,
    reset_objective: bool = False,
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    # The best checkpoint can sit up to ``early_stopping_patience`` epochs behind the
    # current state, so keep a rolling per-epoch copy to resume a crashed run from.
    last_checkpoint_path = checkpoint_path.with_name(
        f"{checkpoint_path.stem}_last{checkpoint_path.suffix}"
    )
    best_validation_objective = float("inf")
    best_validation_ipsae: float | None = None
    epochs_without_improvement = 0
    global_step = 0
    start_epoch = 0

    if resume_from is not None:
        restored = _restore_training_state(
            resume_from,
            engine=engine,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            steps_per_epoch=len(train_loader),
        )
        start_epoch = restored["epoch"]
        global_step = restored["global_step"]
        if reset_objective:
            # Changing the reward changes what the objective measures, so the stored
            # best is not comparable with what the new epochs will score. Keeping it
            # would let the first epoch under a larger reward look like an
            # improvement for that reason alone.
            print(
                "Resumed weights but reset the objective: "
                f"best {restored['best_validation_objective']:.4f} discarded.",
                flush=True,
            )
        else:
            best_validation_objective = restored["best_validation_objective"]
            best_validation_ipsae = restored["best_validation_ipsae"]
            epochs_without_improvement = restored["epochs_without_improvement"]
        if start_epoch >= config.epochs:
            print(
                f"Checkpoint is already at epoch {start_epoch} of {config.epochs}; "
                "raise the epoch budget to train further.",
                flush=True,
            )

    for epoch in range(start_epoch, config.epochs):
        epoch_start = time.perf_counter()
        torch.manual_seed(config.seed + epoch)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(config.seed + epoch)
        train_metrics, global_step = _run_epoch(
            train_loader,
            training=True,
            engine=engine,
            optimizer=optimizer,
            ipsae_scorer=ipsae_scorer,
            device=device,
            config=config,
            global_step=global_step,
        )

        torch.manual_seed(config.seed + 10_000)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(config.seed + 10_000)
        with torch.inference_mode():
            val_metrics, global_step = _run_epoch(
                val_loader,
                training=False,
                engine=engine,
                optimizer=optimizer,
                ipsae_scorer=ipsae_scorer,
                device=device,
                config=config,
                global_step=global_step,
            )

        val_ipsae = best_validation_ipsae
        if (epoch + 1) % config.validation_interval == 0 or epoch == 0:
            with torch.inference_mode():
                val_ipsae = _measure_validation_ipsae(
                    next(iter(val_loader)), engine, ipsae_scorer, device, config
                )

        scheduler.step(val_metrics["loss"])
        validation_objective = val_metrics["loss"]
        if val_ipsae is not None:
            validation_objective -= config.checkpoint_scale * val_ipsae
        improved = validation_objective < best_validation_objective - 1e-4

        if improved:
            best_validation_objective = validation_objective
            best_validation_ipsae = val_ipsae
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        checkpoint_state = {
            "context_encoder": engine.context_encoder.state_dict(),
            "predictor": engine.predictor.state_dict(),
            "diffusion_head": engine.diffusion_head.state_dict(),
            "target_encoder": engine.target_encoder.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "grad_scaler": engine.grad_scaler.state_dict(),
            "model_config": model_config,
            "best_validation_objective": best_validation_objective,
            "best_validation_ipsae": best_validation_ipsae,
            "reward_baseline": engine.reward_baseline,
            "epoch": epoch + 1,
            "global_step": global_step,
            "epochs_without_improvement": epochs_without_improvement,
            "split_seed": config.seed,
        }
        if improved:
            torch.save(checkpoint_state, checkpoint_path)
        torch.save(checkpoint_state, last_checkpoint_path)

        elapsed_minutes = (time.perf_counter() - epoch_start) / 60.0
        ipsae_text = "n/a" if val_ipsae is None else f"{val_ipsae:.4f}"
        train_reward_text = (
            "n/a"
            if train_metrics["ipsae_scored_count"] == 0
            else f"{train_metrics['ipsae_reward']:.4f}"
        )
        print(
            f"Epoch {epoch + 1:03d}/{config.epochs} "
            f"({elapsed_minutes:.1f} min, lr={optimizer.param_groups[0]['lr']:.2e}) | "
            f"train={train_metrics['loss']:.4f} val={val_metrics['loss']:.4f} "
            f"val ipSAE={ipsae_text} train ipSAE={train_reward_text} | "
            f"val residue={val_metrics['residue_ce_loss']:.4f} "
            f"interface={val_metrics['interface_loss']:.4f} "
            f"contact={val_metrics['contact_loss']:.4f} "
            f"clash={val_metrics['clash_loss']:.4f}"
        )

        if epochs_without_improvement >= config.early_stopping_patience:
            print(f"Early stopping after {epoch + 1} epochs.")
            break

    return {
        "checkpoint_path": checkpoint_path,
        "last_checkpoint_path": last_checkpoint_path,
        "best_validation_objective": best_validation_objective,
        "best_validation_ipsae": best_validation_ipsae,
    }
