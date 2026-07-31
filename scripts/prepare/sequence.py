import re
from typing import Any

from biopandas.pdb import PandasPdb
from abnumber import Chain



AA_3TO1 = {
    'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E',
    'GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F',
    'PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V',
    'MSE':'M'  # selenomethionine, common in crystal structures
}


ResidueId = tuple[int, str]


def normalize_insertion_code(value: Any) -> str:
    """Return a normalized PDB insertion code."""
    if value is None or value != value:
        return ""
    return str(value).strip().upper()


def parse_resnum(value: str | int | ResidueId) -> ResidueId:
    """Parse a PDB residue identifier while preserving its insertion code."""
    if isinstance(value, tuple):
        return int(value[0]), normalize_insertion_code(value[1])
    if isinstance(value, int):
        return value, ""

    match = re.fullmatch(r"\s*(-?\d+)\s*([A-Za-z]?)\s*", str(value))
    if match is None:
        raise ValueError(f"Invalid PDB residue identifier: {value!r}")
    return int(match.group(1)), normalize_insertion_code(match.group(2))


def residue_id_sort_key(residue_id: ResidueId) -> tuple[int, int, str]:
    number, insertion = parse_resnum(residue_id)
    return number, int(bool(insertion)), insertion


def residue_id_in_range(
    residue_id: ResidueId,
    start: ResidueId,
    end: ResidueId,
) -> bool:
    key = residue_id_sort_key(residue_id)
    return residue_id_sort_key(start) <= key <= residue_id_sort_key(end)


def get_chain_sequence_with_resnums(ppdb, chain_id, fill_gaps=False):
    """One (resnum, aa) pair per residue, in PDB order, using CA atoms only.
    Returns resnum as (residue_number, insertion_code) to handle insertion codes safely."""
    atom_df = ppdb.df['ATOM']
    chain_df = atom_df[(atom_df['chain_id'] == chain_id) & (atom_df['atom_name'] == 'CA')]
    chain_df = chain_df.sort_values(['residue_number', 'insertion'])

    residues = [
        (
            (int(row['residue_number']), normalize_insertion_code(row['insertion'])),
            AA_3TO1.get(str(row['residue_name']).strip().upper(), 'X'),
        )
        for _, row in chain_df.iterrows()
    ]

    if fill_gaps:
        if not residues:
            return []
        filled_residues = []
        for i in range(len(residues) - 1):
            filled_residues.append(residues[i])
            current_resnum, current_icode = residues[i][0]
            next_resnum, next_icode = residues[i + 1][0]

            ## Fill gaps in residue numbers
            for missing_resnum in range(current_resnum + 1, next_resnum):
                filled_residues.append(((missing_resnum, ''), 'X'))

        filled_residues.append(residues[-1])  # Add the last residue
        residues = filled_residues

    return residues


def find_fv_and_cdrs_from_ppdb(ppdb, h_chain_id, l_chain_id):
    """Map AbNumber Fv/CDR annotations back to insertion-aware PDB IDs."""
    results = {}

    for role, chain_id in [('h', h_chain_id), ('l', l_chain_id)]:
        residues = get_chain_sequence_with_resnums(ppdb, chain_id)
        if not residues:
            raise ValueError(f"No CA residues found for chain {chain_id}")

        resnums = [r[0] for r in residues]
        full_seq = ''.join(r[1] for r in residues)

        ## Run AbNumber to annotate the sequence and find Fv/CDR regions
        chain = Chain(full_seq, scheme='chothia')
        if role == "h" and not chain.is_heavy_chain():
            raise ValueError(f"Chain {chain_id} was not recognized as a heavy chain")
        if role == "l" and not chain.is_light_chain():
            raise ValueError(f"Chain {chain_id} was not recognized as a light chain")

        fv_seq = chain.seq  # ungapped Fv region ANARCI recognized
        matches = [
            index
            for index in range(len(full_seq) - len(fv_seq) + 1)
            if full_seq.startswith(fv_seq, index)
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one Fv sequence match in chain {chain_id}, found {len(matches)}"
            )
        fv_start_idx = matches[0]
        fv_end_idx = fv_start_idx + len(fv_seq) - 1

        results[f'fv_{role}_start'] = resnums[fv_start_idx]
        results[f'fv_{role}_end'] = resnums[fv_end_idx]

        numbered_positions = list(chain)
        if len(numbered_positions) != len(fv_seq):
            raise ValueError(
                f"AbNumber returned {len(numbered_positions)} positions for "
                f"{len(fv_seq)} Fv residues in chain {chain_id}"
            )

        for cdr_number in (1, 2, 3):
            region = f"CDR{cdr_number}"
            region_indices = [
                index
                for index, (position, _) in enumerate(numbered_positions)
                if position.get_region() == region
            ]
            if not region_indices:
                raise ValueError(f"{region} was not found in chain {chain_id}")
            if region_indices != list(range(region_indices[0], region_indices[-1] + 1)):
                raise ValueError(f"{region} is not contiguous in chain {chain_id}")

            cdr_start_idx = fv_start_idx + region_indices[0]
            cdr_end_idx = fv_start_idx + region_indices[-1]

            label = f'cdr{role}{cdr_number}'  # cdrh1, cdrh2, cdrh3, cdrl1...
            results[f'{label}_start'] = resnums[cdr_start_idx]
            results[f'{label}_end'] = resnums[cdr_end_idx]

    return results


def find_fv_and_cdrs(pdb_path, h_chain_id, l_chain_id):
    ppdb = PandasPdb().read_pdb(pdb_path)
    return find_fv_and_cdrs_from_ppdb(ppdb, h_chain_id, l_chain_id)


def format_resnum(resnum_tuple):
    """(96, '') -> '96'   |   (111, 'A') -> '111A'"""
    num, icode = parse_resnum(resnum_tuple)
    return f"{num}{icode}".strip()

