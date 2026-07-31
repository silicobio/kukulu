from pdbfixer import PDBFixer
from io import StringIO
import requests
from pathlib import Path
from pdbfixer import PDBFixer
from openmm.app import PDBFile
from biopandas.pdb import PandasPdb

try:
    from scripts.prepare.sequence import (
        normalize_insertion_code,
        parse_resnum,
        residue_id_in_range,
    )
except ImportError:  # pragma: no cover - execution-context fallback
    from prepare.sequence import (
        normalize_insertion_code,
        parse_resnum,
        residue_id_in_range,
    )



def find_unneeded_chains(pdb_path, h_chain_id, l_chain_id, antigen_ids):
    """
    Identify chains in the raw PDB that are NOT part of the antibody
    (h/l chains) or the antigen chains we care about.

    Returns: list of chain IDs to strip out downstream.
    """
    ppdb = PandasPdb().read_pdb(pdb_path)

    ## ATOM = standard residues, HETATM = ligands/waters/etc (handle separately later)
    atom_chains = set(ppdb.df['ATOM']['chain_id'].unique())

    ## antigen_ids comes in as pipe-delimited, e.g. "A|B"
    needed_antigen_chains = set(str(antigen_ids).split('|'))

    keep_chains = {h_chain_id, l_chain_id} | needed_antigen_chains

    non_antigen_chain_ids = sorted(atom_chains - keep_chains)

    return non_antigen_chain_ids



def fix_chain(pdb_path, chain_to_fix):
    """
    PDBFixer function to clean up a single chain in a PDB file
    """
    fixer = PDBFixer(filename=str(pdb_path))

    orig_chain_ids = [chain.id for chain in fixer.topology.chains()]
    chains_to_remove = [chain for chain in orig_chain_ids if chain != chain_to_fix]

    # if non_antigen_chain_ids:
    #     fixer.removeChains(chainIds=non_antigen_chain_ids)
    if chains_to_remove:
        fixer.removeChains(chainIds=chains_to_remove)

    fixer.findMissingResidues()

    # Drop missing-residue entries at chain termini — PDBFixer has no
    # structural anchor on one side for these, so it builds them as
    # unconstrained straight-line "antennas" instead of realistic loops.
    chains = list(fixer.topology.chains())
    keys_to_remove = []
    for key in fixer.missingResidues.keys():
        chain_index, insert_index = key
        chain_length = len(list(chains[chain_index].residues()))
        if insert_index == 0 or insert_index == chain_length:
            keys_to_remove.append(key)
    for key in keys_to_remove:
        del fixer.missingResidues[key]

    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    # fixer.addMissingHydrogens(7.0)

    ## Fix chain ID back to original
    fixer.topology._chains[0].id = chain_to_fix

    buffer = StringIO()
    PDBFile.writeFile(fixer.topology, fixer.positions, buffer, keepIds=True)
    buffer.seek(0)
    return buffer

def fix_structure(pdb_path, chains_to_fix):
    ## Loop through each chain to fix and combine into a single PDB buffer
    ## Keeps only the chains of interest (h, l, antigen) and removes water/ions/etc.
    fixed_buffers = []
    for chain_to_fix in chains_to_fix:
        fixed_chain_buffer = fix_chain(pdb_path, chain_to_fix)
        fixed_buffers.append(fixed_chain_buffer)
    return combine_pdbs(fixed_buffers)

def combine_pdbs(pdb_buffers):
    """
    Combine multiple PDB buffers into a single PDB buffer.
    """
    combined_buffer = StringIO()
    for pdb_buffer in pdb_buffers:
        combined_buffer.write(pdb_buffer.getvalue())
    ## Remove REMARK, CRYST, and END lines from the combined PDB buffer
    combined_lines = combined_buffer.getvalue().splitlines()
    filtered_lines = [line for line in combined_lines if not (line.startswith("REMARK") or line.startswith("CRYST1") or line.startswith("END"))]
    combined_buffer = StringIO("\n".join(filtered_lines))
    return combined_buffer


def remove_secondary_positions(pdb_buffer):
    """
    Remove secondary positions (altlocs) from a PDB buffer.
    Keeps only the first position (altloc 'A' or blank).
    """
    out = StringIO()

    for line in pdb_buffer:
        if line.startswith(("ATOM", "HETATM")):
            altloc = line[16]
            if altloc not in (" ", "A"):
                continue
            line = line[:16] + " " + line[17:]

        out.write(line)

    out.seek(0)
    return out


def trim_to_fv(structure, h_chain_id, l_chain_id, fv_h_start, fv_h_end, fv_l_start, fv_l_end):
    """Read the fixed structure from StringIO, keep only Fv-range residues on H/L chains,
    leave antigen chains untouched. Returns a PandasPdb object."""
    if isinstance(structure, PandasPdb):
        ppdb = structure
    else:
        structure.seek(0)
        ppdb = PandasPdb().read_pdb_from_list(structure.readlines())

    fv_h_start = parse_resnum(fv_h_start)
    fv_h_end = parse_resnum(fv_h_end)
    fv_l_start = parse_resnum(fv_l_start)
    fv_l_end = parse_resnum(fv_l_end)
    atom_df = ppdb.df['ATOM']
    to_drop = []
    ## Loop over rows to find unwanted ATOMS
    for index, row in atom_df.iterrows():
        residue_id = (
            int(row['residue_number']),
            normalize_insertion_code(row['insertion']),
        )
        if row['chain_id'] == h_chain_id:
            if not residue_id_in_range(residue_id, fv_h_start, fv_h_end):
                to_drop.append(index)
        if row['chain_id'] == l_chain_id:
            if not residue_id_in_range(residue_id, fv_l_start, fv_l_end):
                to_drop.append(index)

    ## Drop all gathered indices at once
    atom_df = atom_df.drop(index=to_drop)
    return atom_df



def get_cdr_residue_keys(ppdb, h_chain_id, l_chain_id, cdr_bounds):
    """Return insertion-aware residue keys selected by the CDR bounds."""
    normalized_bounds = {
        role: [(parse_resnum(start), parse_resnum(end)) for start, end in ranges]
        for role, ranges in cdr_bounds.items()
    }

    keys = set()
    residues = ppdb.df['ATOM'].drop_duplicates(
        ["chain_id", "residue_number", "insertion"]
    )
    for _, row in residues.iterrows():
        if row['chain_id'] == h_chain_id:
            ranges = normalized_bounds['h']
        elif row['chain_id'] == l_chain_id:
            ranges = normalized_bounds['l']
        else:
            continue
        residue_id = (
            int(row['residue_number']),
            normalize_insertion_code(row['insertion']),
        )
        if any(residue_id_in_range(residue_id, start, end) for start, end in ranges):
            keys.add((str(row['chain_id']), residue_id[0], residue_id[1]))
    return keys


def mask_cdrs(ppdb, h_chain_id, l_chain_id, cdr_bounds):
    """
    Remove CDR-loop residues from an already Fv-trimmed structure.
    cdr_bounds: dict like {'h': [(start,end), (start,end), (start,end)], 'l': [...]}
    Returns a NEW PandasPdb object (doesn't mutate the prepared one).
    """
    masked = PandasPdb()
    for key, value in ppdb.df.items():
        masked.df[key] = value.copy()

    atom_df = masked.df['ATOM']
    cdr_keys = get_cdr_residue_keys(
        masked,
        h_chain_id=h_chain_id,
        l_chain_id=l_chain_id,
        cdr_bounds=cdr_bounds,
    )

    row_keys = atom_df.apply(
        lambda row: (
            str(row['chain_id']),
            int(row['residue_number']),
            normalize_insertion_code(row['insertion']),
        ),
        axis=1,
    )
    masked.df['ATOM'] = atom_df[~row_keys.isin(cdr_keys)].reset_index(drop=True)
    return masked