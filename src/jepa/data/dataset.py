"""Dataset wrappers for antibody-antigen complexes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

from .graph_builder import GraphBuilder, GraphData
from .pdb_parser import ComplexStructure


@dataclass(slots=True)
class ComplexDataset:
    structures: List[ComplexStructure]
    graph_builder: GraphBuilder

    def __len__(self) -> int:
        return len(self.structures)

    def __getitem__(self, index: int) -> GraphData:
        return self.graph_builder.build(self.structures[index])


def from_structures(structures: Iterable[ComplexStructure], graph_builder: GraphBuilder | None = None) -> ComplexDataset:
    return ComplexDataset(list(structures), graph_builder or GraphBuilder())
