from pdbfixer import PDBFixer
from io import StringIO
import requests
from pathlib import Path
from pdbfixer import PDBFixer
from openmm.app import PDBFile
from biopandas.pdb import PandasPdb


## Function to Download PDB File from Protein Data Bank
def download_pdb(pdb_id, out_dir = "../data/pdbs/original"):
    out_path = f"{out_dir}/{pdb_id}.pdb"
    if Path(out_path).exists():
        return out_path

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    response = requests.get(url)
    response.raise_for_status()

    with open(out_path, "w") as f:
        f.write(response.text)

    return out_path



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



def fix_structure(pdb_path, orig_chain_ids, non_antigen_chain_ids):
    fixer = PDBFixer(filename=pdb_path)

    if non_antigen_chain_ids:
        fixer.removeChains(chainIds=non_antigen_chain_ids)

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

    ## Fix chains ID back to originals
    for idx in range(0, len(fixer.topology._chains)):
        fixer.topology._chains[idx].id = orig_chain_ids[idx]

    buffer = StringIO()
    PDBFile.writeFile(fixer.topology, fixer.positions, buffer, keepIds=True)
    buffer.seek(0)
    return buffer
    


def trim_to_fv(buffer, h_chain_id, l_chain_id, fv_h_start, fv_h_end, fv_l_start, fv_l_end):
    """Read the fixed structure from StringIO, keep only Fv-range residues on H/L chains,
    leave antigen chains untouched. Returns a PandasPdb object."""
    buffer.seek(0)
    ppdb = PandasPdb().read_pdb_from_list(buffer.readlines())
    atom_df = ppdb.df['ATOM']
    to_drop = []
    ## Loop over rows to find unwanted ATOMS
    for index, row in atom_df.iterrows():
        if row['chain_id'] == h_chain_id:
            if not fv_h_start <= row['residue_number'] <= fv_h_end:
                to_drop.append(index)
        if row['chain_id'] == l_chain_id:
            if not fv_l_start <= row['residue_number'] <= fv_l_end:
                to_drop.append(index)

    ## Drop all gathered indices at once
    atom_df = atom_df.drop(index=to_drop)
    return atom_df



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

    def is_cdr(row):
        if row['chain_id'] == h_chain_id:
            ranges = cdr_bounds['h']
        elif row['chain_id'] == l_chain_id:
            ranges = cdr_bounds['l']
        else:
            return False
        return any(start <= row['residue_number'] <= end for start, end in ranges)

    masked.df['ATOM'] = atom_df[~atom_df.apply(is_cdr, axis=1)].reset_index(drop=True)
    return masked