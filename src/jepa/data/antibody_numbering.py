"""Antibody numbering and CDR mask utilities."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, List, Sequence


class NumberingScheme(str, Enum):
    IMGT = "imgt"
    CHOTHIA = "chothia"


@dataclass(slots=True)
class NumberedResidue:
    index: int
    scheme_position: str
    chain_type: str
    region: str


class AntibodyNumbering:
    """Numbers residues and tags framework/CDR regions."""

    _RANGES = {
        NumberingScheme.IMGT: {
            "H": ((27, 38, "CDR-H1"), (56, 65, "CDR-H2"), (105, 117, "CDR-H3")),
            "L": ((27, 38, "CDR-L1"), (56, 65, "CDR-L2"), (105, 117, "CDR-L3")),
        },
        NumberingScheme.CHOTHIA: {
            "H": ((26, 32, "CDR-H1"), (52, 56, "CDR-H2"), (95, 102, "CDR-H3")),
            "L": ((24, 34, "CDR-L1"), (50, 56, "CDR-L2"), (89, 97, "CDR-L3")),
        },
    }

    def number_chain(
        self,
        sequence: str,
        chain_type: str,
        scheme: NumberingScheme = NumberingScheme.IMGT,
    ) -> List[NumberedResidue]:
        chain_code = chain_type.upper()[0]
        labels = self._labels_with_anarci(sequence, chain_code, scheme)
        if not labels:
            labels = [str(i + 1) for i in range(len(sequence))]

        residues: List[NumberedResidue] = []
        ranges = self._RANGES[scheme][chain_code]
        for idx, label in enumerate(labels, start=1):
            region = "framework"
            for start, end, cdr_name in ranges:
                if start <= idx <= end:
                    region = cdr_name
                    break
            residues.append(NumberedResidue(index=idx - 1, scheme_position=label, chain_type=chain_code, region=region))
        return residues

    def cdr_mask(self, numbered: Sequence[NumberedResidue], cdr_names: Iterable[str]) -> List[bool]:
        targets = set(cdr_names)
        return [res.region in targets for res in numbered]

    def _labels_with_anarci(self, sequence: str, chain_code: str, scheme: NumberingScheme) -> List[str]:
        try:
            from anarci import anarci  # type: ignore
        except Exception:
            return []

        result = anarci([("query", sequence)], scheme=scheme.value)
        if not result or not result[1] or not result[1][0]:
            return []
        numbering = result[1][0][0]
        labels: List[str] = []
        for (num, ins), aa in numbering:
            if aa == "-":
                continue
            labels.append(f"{num}{ins.strip()}")
        return labels
