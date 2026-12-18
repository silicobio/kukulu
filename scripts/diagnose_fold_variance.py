"""Measure how much of an ipSAE score is the sequence and how much is the fold.

ESMFold2's diffusion sampling gives the same sequence a different structure each
time, and ipSAE returns exactly 0 for any fold that misses the interface. So a
sequence's reward is only as meaningful as the ensemble behind it. This folds
several sampled sequences many times each, for several complexes, and splits the
spread three ways: between folds of one sequence, between sequences of one
complex, and between complexes.

The middle one is what matters. A group-relative advantage centres each complex's
rewards on its own samples, so complex-to-complex differences cancel by
construction and the policy gradient only ever sees sequence differences within a
complex. The ensemble has to be large enough that fold noise does not drown those.

    python diagnose_fold_variance.py \\
        --checkpoint ../data/models/kukulu_20261217_ipsae_last.pt \\
        --complexes 3 --sequences 4 --folds 12

Budget: --complexes x --sequences x --folds folds in total, so 3 x 4 x 12 = 144.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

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


def summarise(scores: list[list[float]]) -> dict[str, float]:
    """Split the spread of per-fold ipSAE into fold noise and sequence signal.

    ``scores[s][f]`` is one fold of sequence ``s``, all for the same complex.
    Returns the within-sequence variance, an unbiased estimate of the
    between-sequence variance, and the ensemble size at which the standard error
    of a sequence's mean falls to half the between-sequence spread.
    """
    n_seq = len(scores)
    n_fold = len(scores[0])
    if n_seq < 2 or n_fold < 2:
        raise ValueError("need at least 2 sequences and 2 folds to split the variance")
    if any(len(row) != n_fold for row in scores):
        raise ValueError("every sequence needs the same number of folds")

    flat = [value for row in scores for value in row]
    means = [sum(row) / n_fold for row in scores]
    within = sum(
        sum((value - mean) ** 2 for value in row) / (n_fold - 1)
        for row, mean in zip(scores, means)
    ) / n_seq
    grand = sum(means) / n_seq
    observed_between = sum((mean - grand) ** 2 for mean in means) / (n_seq - 1)
    # the spread of the means already contains within/n_fold of fold noise
    between = max(0.0, observed_between - within / n_fold)

    if between > 0:
        folds_needed = max(1, math.ceil(within / (0.5 * 0.5 * between)))
    else:
        folds_needed = float("inf")

    return {
        "sequences": n_seq,
        "folds_per_sequence": n_fold,
        "mean_ipsae": grand,
        "zero_fraction": sum(1 for value in flat if value == 0.0) / len(flat),
        "within_sequence_sd": math.sqrt(within),
        "between_sequence_sd": math.sqrt(between),
        "noise_to_signal": (math.sqrt(within / between) if between > 0 else float("inf")),
        "folds_for_half_signal_se": folds_needed,
        "p_nonzero_per_fold": sum(1 for value in flat if value > 0.0) / len(flat),
    }


def summarise_many(per_complex: dict[str, list[list[float]]]) -> dict[str, object]:
    """Pool per-complex decompositions and separate the complex-to-complex spread.

    Pooling averages each complex's own within- and between-sequence variances
    rather than lumping every score together, because lumping would count
    complex-to-complex differences as sequence signal. Those differences are
    reported separately, as context: a group-relative advantage removes them, so
    they must not drive the ensemble size.
    """
    if not per_complex:
        raise ValueError("need at least one complex")
    stats = {name: summarise(rows) for name, rows in per_complex.items()}

    n_complex = len(stats)
    within = sum(s["within_sequence_sd"] ** 2 for s in stats.values()) / n_complex
    between = sum(s["between_sequence_sd"] ** 2 for s in stats.values()) / n_complex

    first = next(iter(stats.values()))
    n_seq, n_fold = first["sequences"], first["folds_per_sequence"]
    complex_means = [s["mean_ipsae"] for s in stats.values()]
    grand = sum(complex_means) / n_complex
    if n_complex > 1:
        observed = sum((m - grand) ** 2 for m in complex_means) / (n_complex - 1)
        # each complex mean carries between/n_seq + within/(n_seq*n_fold) of noise
        complex_variance = max(
            0.0, observed - between / n_seq - within / (n_seq * n_fold)
        )
    else:
        complex_variance = 0.0

    if between > 0:
        folds_needed = max(1, math.ceil(within / (0.5 * 0.5 * between)))
    else:
        folds_needed = float("inf")

    flat = [v for rows in per_complex.values() for row in rows for v in row]
    return {
        "per_complex": stats,
        "complexes": n_complex,
        "sequences": n_seq,
        "folds_per_sequence": n_fold,
        "total_folds": len(flat),
        "mean_ipsae": grand,
        "zero_fraction": sum(1 for v in flat if v == 0.0) / len(flat),
        "within_sequence_sd": math.sqrt(within),
        "between_sequence_sd": math.sqrt(between),
        "between_complex_sd": math.sqrt(complex_variance),
        "noise_to_signal": (math.sqrt(within / between) if between > 0 else float("inf")),
        "folds_for_half_signal_se": folds_needed,
    }


def report(pooled: dict[str, object]) -> None:
    stats = pooled["per_complex"]
    print()
    print(f"{'complex':<28} {'mean':>7} {'zero%':>7} {'fold sd':>8} {'seq sd':>8} {'folds':>7}")
    for name, s in stats.items():
        needed = s["folds_for_half_signal_se"]
        print(
            f"{name[:28]:<28} {s['mean_ipsae']:>7.4f} {s['zero_fraction']:>6.0%} "
            f"{s['within_sequence_sd']:>8.4f} {s['between_sequence_sd']:>8.4f} "
            f"{'n/a' if needed == float('inf') else needed:>7}"
        )
    print()
    print(f"complexes x sequences x folds : "
          f"{pooled['complexes']} x {pooled['sequences']} x {pooled['folds_per_sequence']}"
          f"  ({pooled['total_folds']} folds)")
    print(f"mean ipSAE over all folds     : {pooled['mean_ipsae']:.4f}")
    print(f"folds scoring exactly zero    : {pooled['zero_fraction']:.1%}")
    print(f"within-sequence sd (fold)     : {pooled['within_sequence_sd']:.4f}")
    print(f"between-sequence sd (signal)  : {pooled['between_sequence_sd']:.4f}")
    print(f"between-complex sd (cancelled): {pooled['between_complex_sd']:.4f}")
    print()
    if pooled["between_sequence_sd"] == 0.0:
        print("Within every complex, the sampled sequences did not differ by more than")
        print("fold noise. Either the model is not yet making distinguishable sequences")
        print("or the ensemble is too small to tell them apart. More folds, a higher")
        print("sampling temperature, or both.")
        return
    print(f"fold noise / sequence signal  : {pooled['noise_to_signal']:.2f}")
    print()
    print(f"--fold-ensemble {pooled['folds_for_half_signal_se']} puts the standard error of a")
    print("sequence's mean at half the spread between sequences of the same complex.")
    print("Below that the policy gradient is ranking folds as much as sequences.")
    if pooled["between_complex_sd"] > pooled["between_sequence_sd"]:
        print()
        print("Complexes differ more than sequences within a complex, which is why the")
        print("advantage is centred per complex: a running baseline would have spent")
        print("most of its signal on which complex was drawn.")


def collect(args) -> dict[str, list[list[float]]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_config = checkpoint.get("model_config")
    if not isinstance(model_config, dict):
        raise RuntimeError(f"{args.checkpoint} has no model_config")

    engine = BackboneLoopEngine(**model_config).to(device)
    for name in ("context_encoder", "predictor", "diffusion_head", "target_encoder"):
        getattr(engine, name).load_state_dict(checkpoint[name])
    print(f"Loaded {args.checkpoint} (epoch {checkpoint.get('epoch', '?')})")

    dataset = AntibodyComplexPairDataset(PREPPED_DIR, MASKED_DIR)
    chooser = random.Random(SEED)
    indices = chooser.sample(range(len(dataset)), min(args.complexes, len(dataset)))
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=1,
        shuffle=False,
        collate_fn=pad_and_collate_complexes,
    )
    total = len(indices) * args.sequences * args.folds
    print(f"{len(indices)} complexes x {args.sequences} sequences x {args.folds} folds "
          f"= {total} folds", flush=True)

    scorer = ESMFoldIPSAEScorer(
        model_id=args.model_id,
        device=args.reward_device or device,
        num_loops=3,
        num_sampling_steps=50,
        num_diffusion_samples=1,   # one fold per call, so every score is a single fold
        fold_chunk=1,
        max_samples=1,
        seed=SEED,
    )

    torch.manual_seed(SEED)
    done = 0
    per_complex: dict[str, list[list[float]]] = {}
    for complex_index, batch in enumerate(loader):
        batch = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        name = batch["sample_name"][0]
        rows: list[list[float]] = []
        for sequence_index in range(args.sequences):
            with torch.inference_mode():
                generated = engine.generate_loops(
                    batch, sample_residues=True, residue_temperature=args.temperature
                )
            sampled_ids = generated["pred_residue_ids"]
            row: list[float] = []
            for fold_index in range(args.folds):
                # score_one seeds from scorer.seed, so vary it for independent folds
                scorer.seed = (
                    SEED + 100_000 * complex_index + 1_000 * sequence_index + fold_index
                )
                row.append(float(scorer.score_one(batch, sampled_ids, 0)))
                done += 1
                print(f"  [{done}/{total}] {name} seq {sequence_index + 1} "
                      f"fold {fold_index + 1}: {row[-1]:.4f}", flush=True)
            rows.append(row)
        per_complex[name] = rows
    return per_complex


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--complexes", type=int, default=3)
    parser.add_argument("--sequences", type=int, default=4)
    parser.add_argument("--folds", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--reward-device", default=None)
    parser.add_argument("--model-id", default="biohub/ESMFold2-Fast")
    parser.add_argument("--out", type=Path, default=Path("fold_variance.csv"))
    args = parser.parse_args()
    if args.sequences < 2 or args.folds < 2:
        parser.error("--sequences and --folds must both be at least 2")

    per_complex = collect(args)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["complex", "sequence", "fold", "ipsae"])
        for name, rows in per_complex.items():
            for sequence_index, row in enumerate(rows):
                for fold_index, value in enumerate(row):
                    writer.writerow([name, sequence_index, fold_index, f"{value:.6f}"])
    print(f"\nWrote {args.out}")
    report(summarise_many(per_complex))


if __name__ == "__main__":
    main()
