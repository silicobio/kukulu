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
    """Fold an ensemble and reward the median antibody-antigen ipSAE score."""

    def __init__(
        self,
        model_id: str = "biohub/ESMFold2-Fast",
        device: str | torch.device = "cpu",
        num_loops: int = 3,
        num_sampling_steps: int = 50,
        num_diffusion_samples: int = 25,
        max_samples: int = 1,
        seed: int = 0,
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(device)
        self.num_loops = num_loops
        self.num_sampling_steps = num_sampling_steps
        self.num_diffusion_samples = num_diffusion_samples
        self.max_samples = max_samples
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
        # Fold one diffusion sample per call. Folding the ensemble in a single call
        # allocates every sample's activations at once, which is what pushed the GPU
        # past capacity while the training graph for the batch was still resident.
        _release_cuda_memory()
        results: list[Any] = []
        for sample_offset in range(self.num_diffusion_samples):
            folded = self._builder.fold(
                self._model,
                prediction_input,
                num_loops=self.num_loops,
                num_sampling_steps=self.num_sampling_steps,
                num_diffusion_samples=1,
                seed=self.seed + sample_offset,
                lm_dropout=0.0,
            )
            results.extend(folded if isinstance(folded, list) else [folded])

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
        return _median_score(ensemble_scores)

    @torch.no_grad()
    def __call__(
        self,
        batch: dict[str, Any],
        sampled_residue_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = int(sampled_residue_ids.shape[0])
        if batch_size == 0:
            raise ValueError("Cannot score an empty batch")
        sample_count = min(self.max_samples, batch_size)
        indices = torch.randperm(batch_size)[:sample_count].tolist()
        rewards = torch.zeros(batch_size, dtype=torch.float32)
        scored_mask = torch.zeros(batch_size, dtype=torch.bool)
        for batch_index in indices:
            try:
                rewards[batch_index] = self.score_one(
                    batch, sampled_residue_ids, batch_index
                )
            except Exception as error:  # noqa: BLE001 - re-raised unless it is an OOM
                if not _is_oom(error):
                    raise
                # Skipping one reward sample costs a single policy-gradient update;
                # raising costs the whole run. ``scored_mask`` stays False, so the
                # caller simply trains without the reward term for this step.
                _release_cuda_memory()
                names = batch.get("sample_name") or []
                label = (
                    names[batch_index]
                    if batch_index < len(names)
                    else f"batch index {batch_index}"
                )
                print(
                    f"WARNING: ipSAE reward skipped for {label}: CUDA out of memory "
                    "during ESMFold2 folding",
                    flush=True,
                )
                continue
            scored_mask[batch_index] = True
        return rewards, scored_mask

    @staticmethod
    def _group_spec(chain_ids: set[str]) -> str:
        return "+".join(sorted(chain_ids))
