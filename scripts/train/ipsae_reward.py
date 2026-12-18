from __future__ import annotations

import importlib
import json
import tempfile
from pathlib import Path
from statistics import median
from typing import Any

import torch

try:
    from scripts.convert.atom37_torch import AMINO_ACIDS
except ImportError:  # pragma: no cover - notebook execution from scripts/
    from convert.atom37_torch import AMINO_ACIDS


# ``torch.OutOfMemoryError`` is the modern spelling; the legacy CUDA class is kept so
# the guard in ``__call__`` also fires on older torch builds.
_OOM_TYPES = tuple(
    error_type
    for error_type in (
        getattr(torch, "OutOfMemoryError", None),
        getattr(torch.cuda, "OutOfMemoryError", None),
    )
    if error_type is not None
)


def _is_oom(error: BaseException) -> bool:
    """True when ``error`` is a CUDA out-of-memory failure."""
    if _OOM_TYPES and isinstance(error, _OOM_TYPES):
        return True
    return isinstance(error, RuntimeError) and "out of memory" in str(error).lower()


def _release_cuda_memory() -> None:
    """Hand cached blocks back to the driver so a large fold can be mapped."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


THREE_TO_ONE = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}


def _median_score(scores: list[float]) -> float:
    if not scores:
        raise ValueError("Cannot calculate a median ipSAE score without values")
    return float(median(scores))


ENSEMBLE_REDUCTIONS = ("mean", "max", "median")


def _reduce_scores(scores: list[float], reduction: str) -> float:
    """Collapse one sequence's folded ensemble into a single reward.

    ipSAE returns exactly 0 whenever a fold has no residue pair under its PAE
    cutoff, so the ensemble is zero-inflated. A median is 0 unless at least half
    the folds score, which discards every sequence that folded confidently only
    once; with four folds that was most of them. The default here is the mean,
    which keeps a lone confident fold in the reward while still damping a lucky
    one, and ``max`` is available when the ensemble best is what should be
    rewarded.
    """
    if not scores:
        raise ValueError("Cannot reduce an ipSAE ensemble without values")
    if reduction == "mean":
        return float(sum(scores) / len(scores))
    if reduction == "max":
        return float(max(scores))
    if reduction == "median":
        return _median_score(scores)
    raise ValueError(
        f"Unknown ensemble reduction {reduction!r}; expected one of {ENSEMBLE_REDUCTIONS}"
    )


def _generated_chain_sequences(
    batch: dict[str, Any],
    sampled_residue_ids: torch.Tensor,
    batch_index: int,
) -> tuple[dict[str, str], set[str], set[str]]:
    length = int(batch["residue_lengths"][batch_index])
    residue_info = batch["residue_info"][batch_index]
    if len(residue_info) < length:
        raise ValueError("residue_info is shorter than residue_lengths")

    sampled_ids = sampled_residue_ids[batch_index, :length].detach().cpu().tolist()
    cdr_mask = batch["cdr_mask"][batch_index, :length].detach().cpu().bool().tolist()
    antigen_mask = batch["antigen_mask"][batch_index, :length].detach().cpu().bool().tolist()
    chains: dict[str, list[str]] = {}
    antibody_chains: set[str] = set()
    antigen_chains: set[str] = set()

    for position, info in enumerate(residue_info[:length]):
        chain_id = str(info["chain_id"])
        residue_name = (
            AMINO_ACIDS[int(sampled_ids[position])]
            if cdr_mask[position]
            else str(info.get("residue_name", "")).upper()
        )
        one_letter = THREE_TO_ONE.get(residue_name)
        if one_letter is None:
            raise ValueError(
                f"Cannot fold {batch['sample_name'][batch_index]} residue "
                f"{position + 1} with unsupported residue {residue_name!r}"
            )
        chains.setdefault(chain_id, []).append(one_letter)
        (antigen_chains if antigen_mask[position] else antibody_chains).add(chain_id)

    if not antibody_chains or not antigen_chains:
        raise ValueError(
            f"{batch['sample_name'][batch_index]} must contain both antibody and antigen chains"
        )
    if antibody_chains & antigen_chains:
        raise ValueError(
            f"{batch['sample_name'][batch_index]} has inconsistent antigen annotations"
        )
    return {chain_id: "".join(sequence) for chain_id, sequence in chains.items()}, antibody_chains, antigen_chains


class ESMFoldIPSAEScorer:
    """Fold an ensemble and reward the reduced antibody-antigen ipSAE score."""

    def __init__(
        self,
        model_id: str = "biohub/ESMFold2-Fast",
        device: str | torch.device = "cpu",
        num_loops: int = 3,
        num_sampling_steps: int = 50,
        num_diffusion_samples: int = 25,
        fold_chunk: int = 1,
        max_samples: int = 1,
        ensemble_reduction: str = "mean",
        seed: int = 0,
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(device)
        self.num_loops = num_loops
        self.num_sampling_steps = num_sampling_steps
        self.num_diffusion_samples = num_diffusion_samples
        if fold_chunk < 1:
            raise ValueError("fold_chunk must be at least 1")
        self.fold_chunk = fold_chunk
        self.max_samples = max_samples
        if ensemble_reduction not in ENSEMBLE_REDUCTIONS:
            raise ValueError(
                f"ensemble_reduction must be one of {ENSEMBLE_REDUCTIONS}, "
                f"got {ensemble_reduction!r}"
            )
        self.ensemble_reduction = ensemble_reduction
        self.seed = seed
        self._model = None
        self._builder = None
        self._input_types = None
        if self.num_diffusion_samples < 1:
            raise ValueError("num_diffusion_samples must be positive")

    def _load_folding_model(self) -> None:
        if self._model is not None:
            return
        try:
            esmfold2 = importlib.import_module("esm.models.esmfold2")
        except ImportError as exc:
            raise ImportError(
                "ipSAE rewards require the Biohub `esm` package. Install it before training."
            ) from exc

        self._model = esmfold2.EsmFold2Model.from_pretrained(
            self.model_id, device=self.device
        ).eval()
        self._builder = esmfold2.ESMFold2InputBuilder()
        self._input_types = esmfold2.ProteinInput, esmfold2.StructurePredictionInput

    def _fold_chunk(self, prediction_input: Any, size: int, offset: int) -> list[Any]:
        """Fold ``size`` diffusion samples in one call, seeded from ``offset``."""
        folded = self._builder.fold(
            self._model,
            prediction_input,
            num_loops=self.num_loops,
            num_sampling_steps=self.num_sampling_steps,
            num_diffusion_samples=size,
            seed=self.seed + offset,
            lm_dropout=0.0,
        )
        return list(folded) if isinstance(folded, list) else [folded]

    def score_one(
        self,
        batch: dict[str, Any],
        sampled_residue_ids: torch.Tensor,
        batch_index: int,
    ) -> float:
        self._load_folding_model()
        try:
            score_interactions = importlib.import_module("ipsae").score_interactions
        except ImportError as exc:
            raise ImportError(
                "ipSAE rewards require `ipsae2`. Install it before training."
            ) from exc

        ProteinInput, StructurePredictionInput = self._input_types
        chain_sequences, antibody_ids, antigen_ids = _generated_chain_sequences(
            batch, sampled_residue_ids, batch_index
        )
        prediction_input = StructurePredictionInput(
            sequences=[
                ProteinInput(id=chain_id, sequence=chain_sequences[chain_id])
                for chain_id in chain_sequences
            ]
        )
        # Fold the ensemble in chunks. One call for everything allocates every
        # sample's activations at once, which is what pushed the GPU past capacity
        # while the training graph was still resident; one sample per call is safe
        # but slow. When folding has a GPU to itself a large chunk is both safe and
        # much faster, and a chunk that turns out not to fit drops back to single
        # folds rather than losing the sequence's score.
        _release_cuda_memory()
        results: list[Any] = []
        chunk = max(1, min(self.fold_chunk, self.num_diffusion_samples))
        offset = 0
        while offset < self.num_diffusion_samples:
            size = min(chunk, self.num_diffusion_samples - offset)
            try:
                results.extend(self._fold_chunk(prediction_input, size, offset))
            except Exception as error:  # noqa: BLE001 - re-raised unless an OOM
                if size == 1 or not _is_oom(error):
                    raise
                _release_cuda_memory()
                print(
                    f"WARNING: folding {size} samples at once ran out of memory; "
                    "falling back to one fold at a time for this sequence",
                    flush=True,
                )
                chunk = 1
                continue
            offset += size

        token_chain_ids = [
            chain_id
            for chain_id, sequence in chain_sequences.items()
            for _ in sequence
        ]
        antibody_group = self._group_spec(antibody_ids)
        antigen_group = self._group_spec(antigen_ids)
        groups = tuple(
            spec
            for ids, spec in (
                (antibody_ids, antibody_group),
                (antigen_ids, antigen_group),
            )
            if len(ids) > 1
        )
        if len(results) != self.num_diffusion_samples:
            raise RuntimeError(
                f"ESMFold2 returned {len(results)} samples; "
                f"expected {self.num_diffusion_samples}"
            )

        ensemble_scores: list[float] = []
        with tempfile.TemporaryDirectory(prefix="kukulu-ipsae-") as temp_dir:
            temp_path = Path(temp_dir)
            for sample_index, sample_result in enumerate(results):
                if sample_result.pae is None:
                    raise RuntimeError(
                        f"ESMFold2 sample {sample_index + 1} did not return a PAE matrix"
                    )
                pae = sample_result.pae.detach().float().cpu()
                if pae.ndim > 2:
                    pae = pae.squeeze(0)
                expected_shape = (len(token_chain_ids), len(token_chain_ids))
                if pae.shape != expected_shape:
                    raise RuntimeError(
                        f"ESMFold2 sample {sample_index + 1} PAE shape "
                        f"{tuple(pae.shape)} does not match {len(token_chain_ids)} "
                        "generated residues"
                    )

                structure_path = temp_path / f"folded_{sample_index:03d}.cif"
                pae_path = temp_path / f"folded_{sample_index:03d}_pae.json"
                structure_path.write_text(
                    sample_result.complex.to_mmcif(), encoding="utf-8"
                )
                pae_path.write_text(
                    json.dumps(
                        {
                            "pae": pae.tolist(),
                            "token_chain_ids": token_chain_ids,
                        }
                    ),
                    encoding="utf-8",
                )
                scored = score_interactions(
                    pae_path,
                    structure_path,
                    groups=groups,
                )
                score = scored.get_score(
                    antibody_group,
                    antigen_group,
                    metric="ipSAE",
                    score_type="max",
                )
                if score is None:
                    raise RuntimeError(
                        f"ipSAE could not score ESMFold2 sample {sample_index + 1}: "
                        f"antibody group {antibody_group} / "
                        f"antigen group {antigen_group}"
                    )
                ensemble_scores.append(float(score))
                # Release the folded structure and its PAE as soon as it is scored
                # rather than holding the whole ensemble until the loop ends.
                results[sample_index] = None
                del sample_result

        _release_cuda_memory()
        return _reduce_scores(ensemble_scores, self.ensemble_reduction)

    @torch.no_grad()
    def __call__(
        self,
        batch: dict[str, Any],
        sampled_residue_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fold sampled sequences and return their ipSAE rewards.

        ``sampled_residue_ids`` is either ``(batch, length)``, one sampled sequence
        per complex, or ``(group, batch, length)``, several sequences sampled for
        the same complexes. The grouped form lets the caller take each complex's
        advantage against its own samples rather than a running baseline, so a
        complex whose samples all score the same contributes no gradient at all.
        Rewards and the scored mask come back shaped like the input without its
        length axis.
        """
        grouped = sampled_residue_ids.ndim == 3
        if sampled_residue_ids.ndim not in (2, 3):
            raise ValueError(
                "sampled_residue_ids must be (batch, length) or (group, batch, length)"
            )
        group_count = int(sampled_residue_ids.shape[0]) if grouped else 1
        batch_size = int(sampled_residue_ids.shape[1 if grouped else 0])
        if batch_size == 0:
            raise ValueError("Cannot score an empty batch")
        sample_count = min(self.max_samples, batch_size)
        indices = torch.randperm(batch_size)[:sample_count].tolist()
        shape = (group_count, batch_size) if grouped else (batch_size,)
        rewards = torch.zeros(shape, dtype=torch.float32)
        scored_mask = torch.zeros(shape, dtype=torch.bool)

        names = batch.get("sample_name") or []
        for group_index in range(group_count):
            ids = sampled_residue_ids[group_index] if grouped else sampled_residue_ids
            for batch_index in indices:
                try:
                    score = self.score_one(batch, ids, batch_index)
                except Exception as error:  # noqa: BLE001 - re-raised unless an OOM
                    if not _is_oom(error):
                        raise
                    # Skipping one sample costs a single policy-gradient term;
                    # raising costs the whole run. Its mask entry stays False, so
                    # the caller simply trains without it.
                    _release_cuda_memory()
                    label = (
                        names[batch_index]
                        if batch_index < len(names)
                        else f"batch index {batch_index}"
                    )
                    print(
                        f"WARNING: ipSAE reward skipped for {label} "
                        f"(sample {group_index + 1} of {group_count}): CUDA out of "
                        "memory during ESMFold2 folding",
                        flush=True,
                    )
                    continue
                if grouped:
                    rewards[group_index, batch_index] = score
                    scored_mask[group_index, batch_index] = True
                else:
                    rewards[batch_index] = score
                    scored_mask[batch_index] = True
        return rewards, scored_mask

    @staticmethod
    def _group_spec(chain_ids: set[str]) -> str:
        return "+".join(sorted(chain_ids))
