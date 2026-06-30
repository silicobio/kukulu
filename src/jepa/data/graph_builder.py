"""Residue-level graph construction for antibody-antigen complexes."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Any, Dict, List, Sequence, Tuple

from .pdb_parser import ComplexStructure
from ..utils import AA_TO_INDEX, CHAIN_TYPE_TO_INDEX


@dataclass(slots=True)
class GraphData:
    x: List[List[float]]
    pos: List[Tuple[float, float, float]]
    edge_index: List[Tuple[int, int]]
    edge_attr: List[List[float]]
    chain_type: List[str]
    metadata: Dict[str, Any]
    mask: List[bool] | None = None
    visible_mask: List[bool] | None = None
    target_x: List[List[float]] | None = None
    target_pos: List[Tuple[float, float, float]] | None = None


class GraphBuilder:
    def __init__(self, k_neighbors: int = 16, radius: float = 10.0, interface_cutoff: float = 8.0) -> None:
        self.k_neighbors = k_neighbors
        self.radius = radius
        self.interface_cutoff = interface_cutoff

    def build(self, structure: ComplexStructure) -> GraphData:
        residues = structure.residues
        pos = [self._residue_center(res.atoms) for res in residues]
        chain_type = [self._chain_type(res.chain_id, structure) for res in residues]
        x = [self._node_features(residue_name=res.residue_name, role=role, index=i, n=len(residues)) for i, (res, role) in enumerate(zip(residues, chain_type))]
        edge_index, edge_attr = self._build_edges(pos, chain_type)

        return GraphData(
            x=x,
            pos=pos,
            edge_index=edge_index,
            edge_attr=edge_attr,
            chain_type=chain_type,
            metadata={"k_neighbors": self.k_neighbors, "radius": self.radius},
        )

    def _residue_center(self, atoms: Sequence[Any]) -> Tuple[float, float, float]:
        if not atoms:
            return (0.0, 0.0, 0.0)
        xs, ys, zs = zip(*(atom.coord for atom in atoms))
        n = float(len(atoms))
        return (sum(xs) / n, sum(ys) / n, sum(zs) / n)

    def _chain_type(self, chain_id: str, structure: ComplexStructure) -> str:
        if chain_id in structure.heavy_chains:
            return "heavy"
        if chain_id in structure.light_chains:
            return "light"
        if chain_id in structure.antigen_chains:
            return "antigen"
        return "unknown"

    def _node_features(self, residue_name: str, role: str, index: int, n: int) -> List[float]:
        aa_idx = AA_TO_INDEX.get(self._residue_to_aa(residue_name), 0)
        chain_idx = CHAIN_TYPE_TO_INDEX.get(role, 0)
        solvent_accessibility = 0.0
        rel_pos = index / max(1, n - 1)
        torsions = [0.0, 0.0, 0.0]
        return [float(aa_idx), float(chain_idx), solvent_accessibility, rel_pos, *torsions]

    def _build_edges(self, pos: Sequence[Tuple[float, float, float]], chain_types: Sequence[str]) -> tuple[List[Tuple[int, int]], List[List[float]]]:
        edge_index: List[Tuple[int, int]] = []
        edge_attr: List[List[float]] = []
        for i, origin in enumerate(pos):
            dists = []
            for j, target in enumerate(pos):
                if i == j:
                    continue
                dist = self._distance(origin, target)
                if dist <= self.radius:
                    dists.append((dist, j))
            dists.sort(key=lambda item: item[0])
            for dist, j in dists[: self.k_neighbors]:
                interface = 1.0 if chain_types[i] != chain_types[j] and dist <= self.interface_cutoff else 0.0
                direction = [target - source for source, target in zip(origin, pos[j])]
                edge_index.append((i, j))
                edge_attr.append([dist, *direction, interface])
        return edge_index, edge_attr

    @staticmethod
    def _distance(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
        return sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

    @staticmethod
    def _residue_to_aa(residue_name: str) -> str:
        table = {
            "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F", "GLY": "G", "HIS": "H", "ILE": "I",
            "LYS": "K", "LEU": "L", "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R", "SER": "S",
            "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
        }
        return table.get(residue_name.upper(), "X")
