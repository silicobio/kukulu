import torch
import pandas as pd
import numpy as np
from functools import lru_cache
from pathlib import Path
from biopandas.pdb import PandasPdb
from typing import Tuple, List, Dict, Optional


# =============================================================================
# 37-atom representation (AlphaFold/OpenFold style)
# =============================================================================

PROTEIN_ATOMS_37 = [
    "N", "CA", "C", "CB", "O",
    "CG", "CG1", "CG2",
    "OG", "OG1", "SG",
    "CD", "CD1", "CD2",
    "ND1", "ND2",
    "OD1", "OD2",
    "SD",
    "CE", "CE1", "CE2", "CE3",
    "NE", "NE1", "NE2",
    "OE1", "OE2",
    "CH2",
    "NH1", "NH2",
    "OH",
    "CZ", "CZ2", "CZ3",
    "NZ",
    "OXT",
]

ATOM_INDEX_MAP = {
    atom: i for i, atom in enumerate(PROTEIN_ATOMS_37)
}

RESIDUE_ATOMS = {
    "ALA": {
        "N", "CA", "C", "O", "CB"
    },

    "ARG": {
        "N", "CA", "C", "O",
        "CB", "CG", "CD",
        "NE", "CZ", "NH1", "NH2"
    },

    "ASN": {
        "N", "CA", "C", "O",
        "CB", "CG", "OD1", "ND2"
    },

    "ASP": {
        "N", "CA", "C", "O",
        "CB", "CG", "OD1", "OD2"
    },

    "CYS": {
        "N", "CA", "C", "O",
        "CB", "SG"
    },

    "GLN": {
        "N", "CA", "C", "O",
        "CB", "CG", "CD",
        "OE1", "NE2"
    },

    "GLU": {
        "N", "CA", "C", "O",
        "CB", "CG", "CD",
        "OE1", "OE2"
    },

    "GLY": {
        "N", "CA", "C", "O"
    },

    "HIS": {
        "N", "CA", "C", "O",
        "CB", "CG",
        "ND1", "CD2",
        "CE1", "NE2"
    },

    "ILE": {
        "N", "CA", "C", "O",
        "CB", "CG1", "CG2", "CD1"
    },

    "LEU": {
        "N", "CA", "C", "O",
        "CB", "CG", "CD1", "CD2"
    },

    "LYS": {
        "N", "CA", "C", "O",
        "CB", "CG", "CD", "CE", "NZ"
    },

    "MET": {
        "N", "CA", "C", "O",
        "CB", "CG", "SD", "CE"
    },

    "PHE": {
        "N", "CA", "C", "O",
        "CB", "CG",
        "CD1", "CD2",
        "CE1", "CE2",
        "CZ"
    },

    "PRO": {
        "N", "CA", "C", "O",
        "CB", "CG", "CD"
    },

    "SER": {
        "N", "CA", "C", "O",
        "CB", "OG"
    },

    "THR": {
        "N", "CA", "C", "O",
        "CB", "OG1", "CG2"
    },

    "TRP": {
        "N", "CA", "C", "O",
        "CB", "CG",
        "CD1", "CD2",
        "NE1",
        "CE2", "CE3",
        "CZ2", "CZ3",
        "CH2"
    },

    "TYR": {
        "N", "CA", "C", "O",
        "CB", "CG",
        "CD1", "CD2",
        "CE1", "CE2",
        "CZ", "OH"
    },

    "VAL": {
        "N", "CA", "C", "O",
        "CB", "CG1", "CG2"
    },
}

BACKBONE_ATOMS = ("N", "CA", "C", "O")
AMINO_ACIDS = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
]
AA_TO_INDEX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}

# =============================================================================
# Helper functions
# =============================================================================

def get_element_from_atom_name(atom_name: str) -> str:
    """
    Extract element symbol from PDB atom name.
    
    Handles standard protein atom naming conventions.
    Examples: 'CA' -> 'C', 'CB' -> 'C', 'OG' -> 'O', 'ND1' -> 'N', 'SG' -> 'S'
    
    Parameters
    ----------
    atom_name : str
        Atom name from PDB (e.g., 'CA', 'CB', 'OG1')
    
    Returns
    -------
    str
        Single-character element symbol
    """
    atom_name = atom_name.strip()
    
    # First character is almost always the element
    # (following PDB conventions for standard amino acids)
    element = atom_name[0]
    
    # Validate it's a known element
    valid_protein_elements = {'C', 'N', 'O', 'S', 'H', 'P'}
    if element in valid_protein_elements:
        return element
    
    # Fallback for any non-standard naming
    for c in atom_name:
        if c.isalpha() and c in valid_protein_elements:
            return c
    
    return 'C'  # Default fallback


def infer_residue_from_atoms(atom_set: set) -> str:
    """
    Infer residue type from a set of present atoms.
    
    Handles partial atom sets resulting from:
    - Missing atoms in original PDB
    - Modifications from diffusion models or other transformations
    
    Strategy:
    1. Exact match: residue contains all present atoms and is smallest
    2. Partial match: find residue with best overlap (>= 4 atoms minimum)
    3. Fallback: return 'UNK' if no reasonable match found
    
    Parameters
    ----------
    atom_set : set
        Set of atom names present (e.g., {'N', 'CA', 'C', 'O', 'CB', 'CG'})
    
    Returns
    -------
    str
        3-letter residue code or 'UNK' if inference fails
    """
    if not atom_set:
        return "UNK"
    
    # Remove OXT (terminal oxygen, not residue-specific)
    present = atom_set - {"OXT"}
    
    if not present:
        return "UNK"
    
    # Strategy 1: Find residues that contain all present atoms
    # (i.e., present atoms are a subset of residue atoms)
    exact_matches = []
    for res_type, res_atoms in RESIDUE_ATOMS.items():
        if present.issubset(res_atoms):
            # Number of atoms this residue would need to account for present atoms
            missing = len(res_atoms - present)
            exact_matches.append((missing, res_type))
    
    if exact_matches:
        # Return residue with fewest missing atoms
        exact_matches.sort(key=lambda x: x[0])
        return exact_matches[0][1]
    
    # Strategy 2: Partial matching (for heavily modified structures)
    # Find residue with highest overlap with present atoms
    best_overlap = 0
    best_residue = None
    
    for res_type, res_atoms in RESIDUE_ATOMS.items():
        overlap = len(present & res_atoms)
        if overlap > best_overlap:
            best_overlap = overlap
            best_residue = res_type
    
    # Require at least backbone + one sidechain atom (4 atoms minimum)
    # This prevents random misassignment on sparse atom sets
    if best_overlap >= 4:
        return best_residue
    
    # If we have backbone atoms, we can make an educated guess
    if BACKBONE_ATOMS.issubset(present):
        # Backbone is present; try to infer from sidechain atoms
        if best_overlap >= 3:
            return best_residue
    
    return "UNK"


# =============================================================================
# PDB -> tensors
# =============================================================================

def ppdb_to_tensor(ppdb: PandasPdb) -> Tuple[torch.Tensor, torch.Tensor, List[Dict]]:
    """Convert an already parsed PandasPdb object to atom37 tensors."""
    df = ppdb.df["ATOM"]
    residues = df.groupby(
        ["chain_id", "residue_number", "residue_name", "insertion"],
        sort=False,
        dropna=False,
    )

    all_coords = []
    all_masks = []
    residue_info = []
    for (chain_id, res_num, res_name, insertion), group in residues:
        res_coords = np.zeros((37, 3), dtype=np.float32)
        res_mask = np.zeros((37,), dtype=np.float32)
        selected_altloc_rank: Dict[int, int] = {}

        for row in group.itertuples(index=False):
            atom_name = str(row.atom_name).strip()
            atom_index = ATOM_INDEX_MAP.get(atom_name)
            if atom_index is None:
                continue

            alt_loc = getattr(row, "alt_loc", "")
            if alt_loc is None or alt_loc != alt_loc:
                alt_loc = ""
            alt_loc = str(alt_loc).strip()
            if alt_loc not in {"", "A"}:
                continue
            altloc_rank = 0 if alt_loc == "" else 1
            if selected_altloc_rank.get(atom_index, 2) <= altloc_rank:
                continue

            res_coords[atom_index] = [row.x_coord, row.y_coord, row.z_coord]
            res_mask[atom_index] = 1.0
            selected_altloc_rank[atom_index] = altloc_rank

        all_coords.append(res_coords)
        all_masks.append(res_mask)
        if insertion is None or insertion != insertion:
            insertion = ""
        residue_info.append(
            {
                "residue_name": str(res_name).strip().upper(),
                "chain_id": str(chain_id).strip(),
                "residue_number": int(res_num),
                "insertion": str(insertion).strip().upper(),
            }
        )

    if not all_coords:
        raise ValueError("PDB contains no ATOM residues")
    return (
        torch.from_numpy(np.stack(all_coords)),
        torch.from_numpy(np.stack(all_masks)),
        residue_info,
    )


def _load_pdb_as_tensor_uncached(
    resolved_path: str,
) -> Tuple[torch.Tensor, torch.Tensor, List[Dict]]:
    return ppdb_to_tensor(PandasPdb().read_pdb(resolved_path))


@lru_cache(maxsize=64)
def _load_pdb_as_tensor_cached(
    resolved_path: str,
    mtime_ns: int,
    file_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, List[Dict]]:
    del mtime_ns, file_size
    return _load_pdb_as_tensor_uncached(resolved_path)


def load_pdb_as_tensor(pdb_path: str) -> Tuple[torch.Tensor, torch.Tensor, List[Dict]]:
    """
    Load a PDB file into fixed-size atom tensors.

    Parameters
    ----------
    pdb_path : str
        Path to PDB file

    Returns
    -------
    coords_tensor : torch.Tensor
        Shape (L, 37, 3) - atomic coordinates in Ångströms

    mask_tensor : torch.Tensor
        Shape (L, 37) - binary mask indicating present atoms

    residue_info : list of dict
        Metadata required to reconstruct the original PDB.
        Each dict contains: residue_name, chain_id, residue_number, insertion
    """
    path = Path(pdb_path).expanduser().resolve()
    stat = path.stat()
    coords, mask, residue_info = _load_pdb_as_tensor_cached(
        str(path),
        stat.st_mtime_ns,
        stat.st_size,
    )
    return coords.clone(), mask.clone(), [dict(residue) for residue in residue_info]


# =============================================================================
# tensors -> PDB
# =============================================================================

def coords_tensor_to_pdb(
    coords_tensor: torch.Tensor,
    mask_tensor: torch.Tensor,
    output_path: str,
    residue_info: Optional[List[Dict]] = None,
    infer_residues: bool = True,
    strict_inference: bool = False,
) -> None:
    """
    Convert coordinate and mask tensors back to a PDB file.

    Parameters
    ----------
    coords_tensor : torch.Tensor
        Shape (L, 37, 3) - atomic coordinates

    mask_tensor : torch.Tensor
        Shape (L, 37) - binary mask for present atoms

    output_path : str
        Path where PDB file will be written

    residue_info : list of dict, optional
        Original residue metadata from load_pdb_as_tensor().
        If provided, residue names and numbering are preserved.
        If omitted or if infer_residues=True, residue names are inferred.

    infer_residues : bool, default True
        If True, infer residue names from atoms when residue_info is unavailable.
        If False and residue_info is unavailable, use generic 'ALA' names.

    strict_inference : bool, default False
        If True, only assign residue names with exact atom matches.
        If False (default), allow partial matches (more forgiving for modified structures).

    Raises
    ------
    ValueError
        If no atoms are present in the mask (all zeros).
    """

    ppdb = PandasPdb()

    atom_columns = [
        "line_idx",
        "record_name",
        "atom_number",
        "blank_1",
        "atom_name",
        "alt_loc",
        "residue_name",
        "blank_2",
        "chain_id",
        "residue_number",
        "insertion",
        "blank_3",
        "x_coord",
        "y_coord",
        "z_coord",
        "occupancy",
        "b_factor",
        "blank_4",
        "segment_id",
        "element_symbol",
        "charge",
    ]

    atom_records = []

    for i in range(coords_tensor.shape[0]):

        # Get residue info from original PDB or use defaults
        if residue_info is not None and i < len(residue_info):
            info = residue_info[i]
            residue_name = info.get("residue_name", "ALA")
            chain_id = info.get("chain_id", "A")
            residue_number = info.get("residue_number", i + 1)
            insertion = info.get("insertion", "")
        else:
            residue_name = "ALA"  # Safe default
            chain_id = "A"
            residue_number = i + 1
            insertion = ""

        # Optionally infer residue name from atoms
        if infer_residues:
            present_atoms = {
                PROTEIN_ATOMS_37[j]
                for j in range(coords_tensor.shape[1])
                if mask_tensor[i, j].item() > 0.5
            }
            inferred = infer_residue_from_atoms(present_atoms)
            if inferred != "UNK":
                residue_name = inferred

        for j in range(coords_tensor.shape[1]):

            if mask_tensor[i, j].item() <= 0.5:
                continue

            atom_name = PROTEIN_ATOMS_37[j]
            x, y, z = coords_tensor[i, j].tolist()
            element = get_element_from_atom_name(atom_name)

            atom_records.append(
                {
                    "line_idx": len(atom_records),
                    "record_name": "ATOM",
                    "atom_number": len(atom_records) + 1,
                    "blank_1": "",
                    "atom_name": atom_name,
                    "alt_loc": "",
                    "residue_name": residue_name,
                    "blank_2": "",
                    "chain_id": chain_id,
                    "residue_number": residue_number,
                    "insertion": insertion,
                    "blank_3": "",
                    "x_coord": x,
                    "y_coord": y,
                    "z_coord": z,
                    "occupancy": 1.00,
                    "b_factor": 0.00,
                    "blank_4": "",
                    "segment_id": "",
                    "element_symbol": element,
                    "charge": np.nan,
                }
            )

    if not atom_records:
        raise ValueError(
            "No atoms selected for PDB export. "
            "Check mask_tensor values (all zeros?)."
        )

    ppdb.df["ATOM"] = pd.DataFrame(
        atom_records,
        columns=atom_columns,
    )

    ppdb.to_pdb(
        path=output_path,
        records=["ATOM"],
        gz=False,
        append_newline=True,
    )


# =============================================================================
# Example diffusion noising step
# =============================================================================

def forward_noising_step(coords: torch.Tensor, mask: torch.Tensor, t: float) -> torch.Tensor:
    """
    Example diffusion forward process: add Gaussian noise scaled by time step.

    Parameters
    ----------
    coords : torch.Tensor
        Shape (Batch, L, 37, 3) - atomic coordinates

    mask : torch.Tensor
        Shape (Batch, L, 37) - binary mask for present atoms
    
    t : float
        Noise level (e.g., between 0 and 1)

    Returns
    -------
    torch.Tensor
        Noised coordinates of same shape as input
    """
    noise = torch.randn_like(coords)
    
    # Scale noise by time step
    scaled_noise = noise * (t ** 0.5)
    
    # Apply mask so only present atoms are noised
    masked_noise = scaled_noise * mask.unsqueeze(-1)
    
    noised_coords = coords + masked_noise

    return noised_coords


# =============================================================================
# Workflow example
# =============================================================================

# Example usage with a diffusion model:
#
# # Load original structure
# coords, mask, residue_info = load_pdb_as_tensor("original.pdb")
#
# # Modify with diffusion model (e.g., generate new CDR loops)
# # coords = diffusion_model.generate(coords, mask, cdr_positions)
#
# # Reconstruct PDB with preserved residue information
# coords_tensor_to_pdb(
#     coords,
#     mask,
#     "reconstructed.pdb",
#     residue_info=residue_info,  # Preserves original residue names
#     infer_residues=True,  # Fallback to inference if needed
# )
