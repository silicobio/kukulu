import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import torch

from scripts.convert.atom37_torch import load_pdb_as_tensor
from scripts.evaluate.structure_metrics import cdr_structure_metrics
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

    def test_framework_diffusion_coordinates_are_equivariant(self):
        engine = StructuralJEPAEngine(
            embed_dim=8,
            diffusion_config={"num_steps": 100, "schedule": "cosine"},
            diffusion_coordinate_frame="framework",
        )
        context = torch.zeros((1, 4, 37, 3))
        atom_mask = torch.zeros((1, 4, 37))
        for residue, origin in (
            (0, torch.tensor([0.0, 0.0, 0.0])),
            (3, torch.tensor([9.0, 3.0, 1.0])),
        ):
            context[0, residue, 0] = origin + torch.tensor([-0.5, -1.0, 0.2])
            context[0, residue, 1] = origin
            context[0, residue, 2] = origin + torch.tensor([1.5, 0.2, 0.1])
            atom_mask[0, residue, :3] = 1.0

        cdr_mask = torch.tensor([[False, True, True, False]])
        residue_mask = torch.ones((1, 4), dtype=torch.bool)
        chain_index = torch.zeros((1, 4), dtype=torch.long)
        origins, axes = engine._compute_diffusion_frame(
            context,
            atom_mask,
            cdr_mask,
            chain_index,
            residue_mask,
        )
        torch.manual_seed(17)
        local_coords = torch.randn((1, 4, 37, 3))
        world_coords = engine._coordinates_from_diffusion_frame(
            local_coords,
            origins,
            axes,
        )

        angle = 0.8
        rotation = torch.tensor(
            [
                [math.cos(angle), -math.sin(angle), 0.0],
                [math.sin(angle), math.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        translation = torch.tensor([7.0, -4.0, 2.5])
        transformed_context = context @ rotation.T + translation
        transformed_origins, transformed_axes = engine._compute_diffusion_frame(
            transformed_context,
            atom_mask,
            cdr_mask,
            chain_index,
            residue_mask,
        )
        transformed_world = engine._coordinates_from_diffusion_frame(
            local_coords,
            transformed_origins,
            transformed_axes,
        )
        expected_world = world_coords @ rotation.T + translation
        torch.testing.assert_close(
            transformed_world[:, 1:3],
            expected_world[:, 1:3],
            atol=2e-5,
            rtol=2e-5,
        )

        round_trip = engine._coordinates_to_diffusion_frame(
            world_coords,
            origins,
            axes,
        )
        torch.testing.assert_close(round_trip, local_coords, atol=2e-5, rtol=2e-5)

        auxiliary_mask = engine._auxiliary_residue_mask(
            torch.tensor([0, 99]),
            torch.ones((2, 1), dtype=torch.bool),
        )
        self.assertEqual(auxiliary_mask[:, 0].tolist(), [True, False])

        target_atom_mask = atom_mask.clone()
        target_atom_mask[:, 1:3, :3] = 1.0
        batch = {
            "target_coords": world_coords,
            "target_atom_mask": target_atom_mask,
            "target_residue_type": torch.zeros((1, 4), dtype=torch.long),
            "context_coords": context,
            "context_atom_mask": atom_mask,
            "cdr_mask": cdr_mask,
            "residue_mask": residue_mask,
            "chain_index": chain_index,
        }
        with mock.patch(
            "scripts.train.jepa.torch.randint",
            return_value=torch.tensor([99]),
        ):
            losses = engine._diffusion_training_pass(
                batch,
                torch.randn((1, 4, 8)),
            )
        self.assertTrue(torch.isfinite(losses["diffusion_loss"]))
        for name in (
            "recon_total",
            "boundary_loss",
            "backbone_loss",
            "all_atom_geometry_loss",
        ):
            self.assertEqual(losses[name].detach().item(), 0.0)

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

        benchmark = StructuralSample("bench__HC__A", "bench", "A" * 100, "C" * 100)
        near_duplicate = StructuralSample(
            "train__HC__A",
            "train",
            ("A" * 99) + "G",
            "T" * 100,
        )
        checkpoint["data_provenance"] = {
            "benchmark_identity_threshold": 1.0,
            "training_samples": [
                {
                    "sample_key": near_duplicate.sample_key,
                    "pdb_id": near_duplicate.pdb_id,
                    "h_chain_seq": near_duplicate.h_chain_seq,
                    "l_chain_seq": near_duplicate.l_chain_seq,
                }
            ],
        }
        with self.assertRaises(ValueError):
            assert_checkpoint_is_leakage_safe(checkpoint, [benchmark])


class StructuralMetricTests(unittest.TestCase):
    @staticmethod
    def _atom_line(serial, atom, residue, chain, residue_number, coordinate):
        x, y, z = coordinate
        return (
            f"ATOM  {serial:5d} {atom:>4s} {residue:>3s} {chain}"
            f"{residue_number:4d}    {x:8.3f}{y:8.3f}{z:8.3f}"
            f"{1.0:6.2f}{0.0:6.2f}          {atom[0]:>2s}\n"
        )

    def test_all_atom_rmsd_requires_identity_and_atom_coverage(self):
        reference_lines = []
        generated_lines = []
        serial = 1
        origins = {
            1: (0.0, 0.0, 0.0),
            2: (3.0, 0.0, 0.0),
            3: (6.0, 1.0, 0.0),
            4: (9.0, 0.0, 1.0),
        }
        backbone_offsets = {
            "N": (-1.0, 0.0, 0.0),
            "CA": (0.0, 0.0, 0.0),
            "C": (1.3, 0.0, 0.0),
            "O": (2.0, 0.0, 0.0),
        }
        for residue_number, origin in origins.items():
            reference_residue = "LEU" if residue_number == 2 else "ALA"
            generated_residue = "GLY" if residue_number == 2 else "ALA"
            for atom, offset in backbone_offsets.items():
                coordinate = tuple(a + b for a, b in zip(origin, offset))
                reference_lines.append(
                    self._atom_line(
                        serial,
                        atom,
                        reference_residue,
                        "H",
                        residue_number,
                        coordinate,
                    )
                )
                generated_lines.append(
                    self._atom_line(
                        serial,
                        atom,
                        generated_residue,
                        "H",
                        residue_number,
                        coordinate,
                    )
                )
                serial += 1
            if residue_number == 2:
                for atom, offset in {
                    "CB": (0.0, 1.0, 0.0),
                    "CG": (0.0, 2.0, 0.0),
                    "CD1": (1.0, 3.0, 0.0),
                    "CD2": (-1.0, 3.0, 0.0),
                }.items():
                    coordinate = tuple(a + b for a, b in zip(origin, offset))
                    reference_lines.append(
                        self._atom_line(
                            serial,
                            atom,
                            reference_residue,
                            "H",
                            residue_number,
                            coordinate,
                        )
                    )
                    serial += 1

        reference_pdb = "".join(reference_lines) + "END\n"
        generated_pdb = "".join(generated_lines) + "END\n"
        with TemporaryDirectory() as directory:
            reference_path = Path(directory) / "reference.pdb"
            reference_path.write_text(reference_pdb)
            metrics = cdr_structure_metrics(
                reference_path,
                generated_pdb,
                h_chain="H",
                l_chain="L",
                cdr_bounds={"h": [(2, 2)], "l": []},
            )

        self.assertTrue(math.isnan(metrics["cdr_all_atom_rmsd"]))
        self.assertEqual(metrics["cdr_all_atom_coverage"], 0.5)
        self.assertEqual(metrics["cdr_identity_match_fraction"], 0.0)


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
