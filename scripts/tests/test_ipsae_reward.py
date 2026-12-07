import sys
from pathlib import Path
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.train.ipsae_reward import (
    ESMFoldIPSAEScorer,
    _generated_chain_sequences,
    _median_score,
)
from scripts.train.jepa import BackboneLoopEngine, DiffusionConfig


def _batch():
    return {
        "sample_name": ["example"],
        "residue_lengths": [6],
        "residue_info": [[
            {"chain_id": "H", "residue_name": "ALA"},
            {"chain_id": "H", "residue_name": "ARG"},
            {"chain_id": "H", "residue_name": "ASN"},
            {"chain_id": "A", "residue_name": "ASP"},
            {"chain_id": "A", "residue_name": "CYS"},
            {"chain_id": "A", "residue_name": "GLN"},
        ]],
        "cdr_mask": torch.tensor([[False, True, True, False, False, False]]),
        "antigen_mask": torch.tensor([[False, False, False, True, True, True]]),
    }


def test_generated_sequences_replace_only_cdr_residues():
    sampled = torch.tensor([[0, 6, 7, 0, 0, 0]])
    sequences, antibody, antigen = _generated_chain_sequences(_batch(), sampled, 0)

    assert sequences == {"H": "AEG", "A": "DCQ"}
    assert antibody == {"H"}
    assert antigen == {"A"}


def test_group_spec_is_stable_and_compatible_with_ipsae():
    assert ESMFoldIPSAEScorer._group_spec({"L", "H"}) == "H+L"


def test_ensemble_reward_uses_median_not_outlier_mean():
    assert _median_score([0.1, 0.1, 0.6, 0.9, 0.9]) == pytest.approx(0.6)


def test_ensemble_size_defaults_to_twenty_five():
    assert ESMFoldIPSAEScorer().num_diffusion_samples >= 25


def test_engine_step_accepts_external_policy_reward():
    engine = BackboneLoopEngine(
        embed_dim=16,
        diffusion_config=DiffusionConfig(num_steps=2),
        use_amp=False,
    )
    optimizer = engine.configure_optimizer(lr=1e-4)
    batch = {
        "target_coords": torch.zeros((1, 3, 37, 3)),
        "context_coords": torch.zeros((1, 3, 37, 3)),
        "target_atom_mask": torch.ones((1, 3, 37)),
        "context_atom_mask": torch.ones((1, 3, 37)),
        "cdr_mask": torch.tensor([[False, True, False]]),
        "residue_mask": torch.ones((1, 3), dtype=torch.bool),
        "target_residue_type": torch.tensor([[0, 1, 2]]),
        "chain_index": torch.tensor([[0, 0, 0]]),
        "antigen_mask": torch.tensor([[False, False, False]]),
    }

    def reward_scorer(batch, sampled_ids):
        assert sampled_ids.shape == (1, 3)
        return torch.tensor([0.8]), torch.tensor([True])

    metrics = engine.step(
        optimizer,
        batch,
        reward_scorer=reward_scorer,
        reward_weight=1.0,
    )

    assert metrics["ipsae_reward"] == pytest.approx(0.8)
    assert metrics["ipsae_scored_count"] == 1
    assert metrics["policy_reward_loss"] > 0
