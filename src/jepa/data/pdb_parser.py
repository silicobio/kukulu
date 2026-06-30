"""PDB/mmCIF parsing utilities with structured dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional


@dataclass(slots=True)
class AtomRecord:
    name: str
    element: str
    coord: tuple[float, float, float]


@dataclass(slots=True)
class ResidueRecord:
    chain_id: str
    residue_name: str
    residue_id: int
    insertion_code: str = ""
    atoms: List[AtomRecord] = field(default_factory=list)


@dataclass(slots=True)
class ComplexStructure:
    residues: List[ResidueRecord]
    heavy_chains: List[str]
    light_chains: List[str]
    antigen_chains: List[str]


class StructureParser:
    """Loads PDB/mmCIF and infers antibody/antigen chain sets."""
    HEAVY_CHAIN_MIN_LENGTH = 120
    HEAVY_CHAIN_MAX_LENGTH = 140
    LIGHT_CHAIN_MIN_LENGTH = 95
    LIGHT_CHAIN_MAX_LENGTH = 120

    def load(self, path: str | Path) -> ComplexStructure:
        file_path = Path(path)
        suffix = file_path.suffix.lower()
        if suffix in {".cif", ".mmcif"}:
            residues = self._load_with_gemmi(file_path)
        else:
            residues = self._load_pdb(file_path)
        heavy, light, antigen = self._infer_chain_roles(residues)
        return ComplexStructure(
            residues=residues,
            heavy_chains=heavy,
            light_chains=light,
            antigen_chains=antigen,
        )

    def _load_with_gemmi(self, path: Path) -> List[ResidueRecord]:
        try:
            import gemmi  # type: ignore
        except Exception:  # pragma: no cover
            return self._load_pdb(path)

        doc = gemmi.cif.read_file(str(path))
        block = doc.sole_block()
        chain_col = block.find_values("_atom_site.auth_asym_id")
        resname_col = block.find_values("_atom_site.auth_comp_id")
        resid_col = block.find_values("_atom_site.auth_seq_id")
        atom_col = block.find_values("_atom_site.auth_atom_id")
        x_col = block.find_values("_atom_site.Cartn_x")
        y_col = block.find_values("_atom_site.Cartn_y")
        z_col = block.find_values("_atom_site.Cartn_z")
        elem_col = block.find_values("_atom_site.type_symbol")

        residues: Dict[tuple[str, int, str], ResidueRecord] = {}
        for row in zip(chain_col, resname_col, resid_col, atom_col, x_col, y_col, z_col, elem_col):
            chain_id, resname, resid, atom_name, x, y, z, elem = row
            key = (str(chain_id), int(float(resid)), str(resname))
            if key not in residues:
                residues[key] = ResidueRecord(chain_id=key[0], residue_name=key[2], residue_id=key[1])
            residues[key].atoms.append(
                AtomRecord(
                    name=str(atom_name),
                    element=str(elem),
                    coord=(float(x), float(y), float(z)),
                )
            )
        return list(residues.values())

    def _load_pdb(self, path: Path) -> List[ResidueRecord]:
        try:
            from Bio.PDB import PDBParser  # type: ignore

            parser = PDBParser(QUIET=True)
            structure = parser.get_structure("complex", str(path))
            residues: List[ResidueRecord] = []
            for model in structure:
                for chain in model:
                    for residue in chain:
                        if residue.id[0] != " ":
                            continue
                        rec = ResidueRecord(
                            chain_id=str(chain.id),
                            residue_name=str(residue.resname).strip(),
                            residue_id=int(residue.id[1]),
                            insertion_code=str(residue.id[2]).strip(),
                        )
                        for atom in residue:
                            rec.atoms.append(
                                AtomRecord(
                                    name=str(atom.name).strip(),
                                    element=str(getattr(atom, "element", atom.name[:1])).strip(),
                                    coord=(float(atom.coord[0]), float(atom.coord[1]), float(atom.coord[2])),
                                )
                            )
                        residues.append(rec)
                break
            if residues:
                return residues
        except Exception:
            pass

        return self._fallback_pdb_parse(path)

    def _fallback_pdb_parse(self, path: Path) -> List[ResidueRecord]:
        residues: Dict[tuple[str, int, str, str], ResidueRecord] = {}
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.startswith(("ATOM", "HETATM")):
                    continue
                chain_id = line[21].strip() or "?"
                resname = line[17:20].strip()
                resid = int(line[22:26].strip())
                icode = line[26].strip()
                key = (chain_id, resid, resname, icode)
                if key not in residues:
                    residues[key] = ResidueRecord(
                        chain_id=chain_id,
                        residue_name=resname,
                        residue_id=resid,
                        insertion_code=icode,
                    )
                atom_name = line[12:16].strip()
                element = (line[76:78].strip() or atom_name[:1]).strip()
                x = float(line[30:38].strip())
                y = float(line[38:46].strip())
                z = float(line[46:54].strip())
                residues[key].atoms.append(AtomRecord(name=atom_name, element=element, coord=(x, y, z)))
        return list(residues.values())

    def _infer_chain_roles(self, residues: Iterable[ResidueRecord]) -> tuple[List[str], List[str], List[str]]:
        chain_lengths: Dict[str, int] = {}
        for residue in residues:
            chain_lengths[residue.chain_id] = chain_lengths.get(residue.chain_id, 0) + 1

        heavy: List[str] = []
        light: List[str] = []
        antigen: List[str] = []
        for chain_id, length in sorted(chain_lengths.items()):
            upper = chain_id.upper()
            heavy_score = int(upper.startswith("H")) + int(self.HEAVY_CHAIN_MIN_LENGTH <= length <= self.HEAVY_CHAIN_MAX_LENGTH)
            light_score = int(upper.startswith("L")) + int(self.LIGHT_CHAIN_MIN_LENGTH <= length <= self.LIGHT_CHAIN_MAX_LENGTH)
            if heavy_score == 0 and light_score == 0:
                antigen.append(chain_id)
            elif heavy_score >= light_score:
                heavy.append(chain_id)
            else:
                light.append(chain_id)

        known = set(heavy + light)
        antigen = [chain for chain in chain_lengths if chain not in known]
        return heavy, light, antigen
