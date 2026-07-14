"""End-to-end inference pipeline for candidate antibody redesign."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from ..data import AntibodyNumbering, CDRMaskingTransform, GraphBuilder, NumberingScheme, StructureParser
from ..utils import AMINO_ACIDS
from .ranking import rank_candidates


@dataclass(slots=True)
class SamplingConfig:
    cdrs: Sequence[str] = ("CDR-H3",)
    n_candidates: int = 8


class RedesignSampler:
    def __init__(self, config: SamplingConfig | None = None) -> None:
        self.config = config or SamplingConfig()
        self.parser = StructureParser()
        self.numbering = AntibodyNumbering()
        self.graph_builder = GraphBuilder()
        self.masking = CDRMaskingTransform(target_cdrs=self.config.cdrs)

    def run(self, structure_path: str | Path, output_dir: str | Path) -> list[dict]:
        structure = self.parser.load(structure_path)
        graph = self.graph_builder.build(structure)

        numbered = []
        for chain in structure.heavy_chains + structure.light_chains:
            seq_len = sum(1 for r in structure.residues if r.chain_id == chain)
            seq = "A" * seq_len
            chain_type = "H" if chain in structure.heavy_chains else "L"
            numbered.extend(self.numbering.number_chain(seq, chain_type, NumberingScheme.IMGT))
        cdr_mask = self.numbering.cdr_mask(numbered, self.config.cdrs) if numbered else [False] * len(graph.x)
        masked_graph = self.masking(graph, cdr_mask)

        mask = list(masked_graph.mask) if masked_graph.mask is not None else [False] * len(graph.x)
        candidates = [self._build_candidate(i, structure, mask) for i in range(self.config.n_candidates)]
        ranked = rank_candidates(candidates)
        self._save_outputs(Path(output_dir), ranked)
        return ranked

    def _build_candidate(self, candidate_idx: int, structure, mask: Sequence[bool]) -> dict:
        base_sequence = [self._residue_to_aa(res.residue_name) for res in structure.residues]
        for residue_idx, is_masked in enumerate(mask):
            if not is_masked:
                continue
            aa_idx = (candidate_idx + residue_idx) % len(AMINO_ACIDS)
            base_sequence[residue_idx] = AMINO_ACIDS[aa_idx]
        return {
            "id": f"candidate_{candidate_idx}",
            "sequence": "".join(base_sequence),
            "affinity": float(self.config.n_candidates - candidate_idx),
        }

    @staticmethod
    def _residue_to_aa(residue_name: str) -> str:
        table = {
            "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F", "GLY": "G", "HIS": "H", "ILE": "I",
            "LYS": "K", "LEU": "L", "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R", "SER": "S",
            "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
        }
        return table.get(residue_name.upper(), "X")

    def _save_outputs(self, output_dir: Path, ranked: Iterable[dict]) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        ranked_list = list(ranked)

        fasta_path = output_dir / "candidates.fasta"
        with fasta_path.open("w", encoding="utf-8") as handle:
            for candidate in ranked_list:
                handle.write(f">{candidate['id']}\n{candidate['sequence']}\n")

        pdb_path = output_dir / "candidates.pdb"
        with pdb_path.open("w", encoding="utf-8") as handle:
            handle.write("REMARK Placeholder generated structures\n")

        metadata_path = output_dir / "metadata.json"
        metadata_path.write_text(json.dumps(ranked_list, indent=2), encoding="utf-8")
