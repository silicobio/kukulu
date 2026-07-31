import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import torch

from scripts.convert.atom37_torch import load_pdb_as_tensor
from scripts.prepare.sequence import parse_resnum, residue_id_in_range
from scripts.train.jepa import (
    DiffusionConfig,
    GaussianDiffusionSchedule,
    RigidResidueEncoder,
    StructuralJEPAEngine,
    align_prepped_and_masked,
    cdr_backbone_geometry_loss,
)
from scripts.train.split import (
    StructuralSample,
    assert_checkpoint_is_leakage_safe,
    canonical_pdb_id,
    sequence_identity,
)


class PreprocessingTests(unittest.TestCase):
    def test_insertion_aware_ranges(self):
        self.assertEqual(parse_resnum("96A"), (96, "A"))
        self.assertEqual(parse_resnum("-1"), (-1, ""))
        self.assertFalse(residue_id_in_range((96, ""), (96, "A"), (97, "")))
        self.assertTrue(residue_id_in_range((96, "B"), (96, "A"), (97, "")))

    def test_alignment_validates_explicit_cdr_mask(self):
        prepared = torch.zeros((3, 37, 3))
        prepared_mask = torch.ones((3, 37))
        masked = torch.zeros((2, 37, 3))
        masked_mask = torch.ones((2, 37))
        prepared_info = [
            {"chain_id": "H", "residue_number": index, "insertion": "", "residue_name": "ALA"}
            for index in (1, 2, 3)
        ]
        masked_info = [prepared_info[0], prepared_info[2]]

        _, _, cdr_mask, _ = align_prepped_and_masked(
            prepared,
            prepared_mask,
            prepared_info,
            masked,
            masked_mask,
            masked_info,
            expected_cdr_keys={("H", 2, "")},
        )
        self.assertEqual(cdr_mask.tolist(), [False, True, False])

        with self.assertRaises(ValueError):
            align_prepped_and_masked(
                prepared,
                prepared_mask,
                prepared_info,
                masked,
                masked_mask,
                masked_info,
                expected_cdr_keys={("H", 3, "")},
            )


class ModelGeometryTests(unittest.TestCase):
    def test_local_frame_encoder_is_rigid_transform_invariant(self):
        torch.manual_seed(7)
        encoder = RigidResidueEncoder(embed_dim=8, atom_count=4).eval()
        coords = torch.tensor(
            [[
                [[-0.5, -1.0, 0.0], [0.0, 0.0, 0.0], [1.5, 0.2, 0.0], [1.7, -0.7, 0.5]],
                [[3.2, -1.0, 0.1], [3.8, 0.0, 0.0], [5.2, 0.3, 0.0], [5.4, -0.6, 0.5]],
            ]],
            dtype=torch.float32,
        )
        atom_mask = torch.ones((1, 2, 4))
        cdr_mask = torch.zeros((1, 2), dtype=torch.bool)
        residue_mask = torch.ones((1, 2), dtype=torch.bool)
        chain_index = torch.zeros((1, 2), dtype=torch.long)

        angle = 0.7
        rotation = torch.tensor(
            [
                [math.cos(angle), -math.sin(angle), 0.0],
                [math.sin(angle), math.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        transformed = coords @ rotation.T + torch.tensor([4.0, -3.0, 2.0])
        first = encoder(
            coords,
            cdr_mask,
            atom_mask=atom_mask,
            chain_index=chain_index,
            residue_mask=residue_mask,
        )
        second = encoder(
            transformed,
            cdr_mask,
            atom_mask=atom_mask,
            chain_index=chain_index,
            residue_mask=residue_mask,
        )
        torch.testing.assert_close(first, second, atol=2e-5, rtol=2e-5)

        atom_mask[:, 1, 0] = 0.0
        invalid_first = encoder(
            coords,
            cdr_mask,
            atom_mask=atom_mask,
            chain_index=chain_index,
            residue_mask=residue_mask,
        )
        invalid_second = encoder(
            transformed,
            cdr_mask,
            atom_mask=atom_mask,
            chain_index=chain_index,
            residue_mask=residue_mask,
        )
        torch.testing.assert_close(invalid_first, invalid_second, atol=2e-5, rtol=2e-5)

    def test_cosine_schedule_and_vectorized_anchors(self):
        schedule = GaussianDiffusionSchedule(
            DiffusionConfig(num_steps=20, schedule="cosine")
        )
        self.assertTrue(torch.all(schedule.betas > 0))
        self.assertTrue(torch.all(schedule.alpha_bar[1:] < schedule.alpha_bar[:-1]))

        coords = torch.zeros((1, 6, 37, 3))
        atom_mask = torch.zeros((1, 6, 37))
        ca_index = 1
        coords[0, :, ca_index, 0] = torch.tensor([0.0, 0.0, 2.0, 10.0, 0.0, 12.0])
        atom_mask[0, [0, 2, 3, 5], ca_index] = 1.0
        cdr_mask = torch.tensor([[False, True, False, False, True, False]])
        chain_index = torch.tensor([[0, 0, 0, 1, 1, 1]])
        residue_mask = torch.ones((1, 6), dtype=torch.bool)
        anchors = StructuralJEPAEngine._compute_ca_anchors(
            None,
            coords,
            cdr_mask,
            chain_index,
            context_atom_mask=atom_mask,
            residue_mask=residue_mask,
        )
        torch.testing.assert_close(anchors[0, 1], torch.tensor([1.0, 0.0, 0.0]))
        torch.testing.assert_close(anchors[0, 4], torch.tensor([11.0, 0.0, 0.0]))

    def test_backbone_geometry_supports_atom37_and_backbone_views(self):
        coords = torch.zeros((1, 2, 37, 3))
        coords[0, 0, 0] = torch.tensor([0.0, 0.0, 0.0])
        coords[0, 0, 1] = torch.tensor([1.45, 0.0, 0.0])
        coords[0, 0, 2] = torch.tensor([2.00, 1.40, 0.0])
        coords[0, 0, 4] = torch.tensor([1.40, 2.35, 0.0])
        coords[0, 1, 0] = torch.tensor([3.30, 1.50, 0.0])
        coords[0, 1, 1] = torch.tensor([4.00, 2.75, 0.0])
        coords[0, 1, 2] = torch.tensor([5.50, 2.60, 0.0])
        coords[0, 1, 4] = torch.tensor([6.10, 3.65, 0.0])
        atom_mask = torch.zeros((1, 2, 37))
        atom_mask[..., [0, 1, 2, 4]] = 1.0
        cdr_mask = torch.tensor([[True, True]])
        residue_mask = torch.ones((1, 2), dtype=torch.bool)
        edge_mask = torch.ones((1, 1), dtype=torch.bool)

        full_loss = cdr_backbone_geometry_loss(
            coords,
            coords,
            atom_mask,
            cdr_mask,
            residue_mask,
            edge_mask,
        )[0]
        backbone_coords = coords[..., [0, 1, 2, 4], :]
        backbone_mask = atom_mask[..., [0, 1, 2, 4]]
        backbone_loss = cdr_backbone_geometry_loss(
            backbone_coords,
            backbone_coords,
            backbone_mask,
            cdr_mask,
            residue_mask,
            edge_mask,
            atom_indices={"N": 0, "CA": 1, "C": 2, "O": 3},
        )[0]
        self.assertAlmostEqual(float(full_loss), 0.0, places=7)
        self.assertAlmostEqual(float(backbone_loss), 0.0, places=7)


class ProvenanceTests(unittest.TestCase):
    def test_sequence_identity_and_checkpoint_overlap(self):
        self.assertEqual(canonical_pdb_id("pdb5JXE.pdb"), "5jxe")
        self.assertAlmostEqual(sequence_identity("ABCDE", "ABCXE"), 0.8)
        self.assertAlmostEqual(sequence_identity("ABCDEF", "BCDEFA"), 2 / 3)
        sample = StructuralSample("5jxe__HC__A", "5jxe", "ABCDE", "FGHIJ")
        checkpoint = {
            "data_provenance": {
                "benchmark_identity_threshold": 0.95,
                "training_samples": [
                    {
                        "sample_key": sample.sample_key,
                        "pdb_id": sample.pdb_id,
                        "h_chain_seq": sample.h_chain_seq,
                        "l_chain_seq": sample.l_chain_seq,
                    }
                ],
            }
        }
        with self.assertRaises(ValueError):
            assert_checkpoint_is_leakage_safe(checkpoint, [sample])

        checkpoint["data_provenance"]["benchmark_identity_threshold"] = float("nan")
        with self.assertRaises(ValueError):
            assert_checkpoint_is_leakage_safe(checkpoint, [sample])


class IOTests(unittest.TestCase):
    def test_cached_pdb_loads_return_independent_values(self):
        cached = (
            torch.ones((1, 37, 3)),
            torch.ones((1, 37)),
            [{"chain_id": "H", "residue_number": 1}],
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.pdb"
            path.write_text("")
            with mock.patch(
                "scripts.convert.atom37_torch._load_pdb_as_tensor_cached",
                return_value=cached,
            ):
                coords, mask, residue_info = load_pdb_as_tensor(str(path))
                coords.zero_()
                mask.zero_()
                residue_info[0]["chain_id"] = "L"
                second_coords, second_mask, second_info = load_pdb_as_tensor(str(path))

        self.assertTrue(torch.all(second_coords == 1))
        self.assertTrue(torch.all(second_mask == 1))
        self.assertEqual(second_info[0]["chain_id"], "H")


if __name__ == "__main__":
    unittest.main()
