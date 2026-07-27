## Function to download PDB files from Protein Data Bank (PDB) using Biopython
import os
from Bio.PDB import PDBList
from pathlib import Path

def download_pdb(pdb_id, pdb_dir):
    """
    Download a PDB file from the Protein Data Bank (PDB) using Biopython.

    Parameters
    ----------
    pdb_id : str
        The PDB ID of the structure to download (e.g., '1A2B').
    pdb_dir : Path
        The directory (as a Path object) where the downloaded PDB file will be saved.

    Returns
    -------
    str
        The path to the downloaded PDB file.
    """
    pdbl = PDBList()
    pdb_file_path = pdbl.retrieve_pdb_file(pdb_id, pdir=pdb_dir, file_format='pdb')
    
    ## Rename the file to have the PDB ID as the filename
    new_pdb_file_path = pdb_dir / f"{pdb_id}.pdb"
    os.rename(pdb_file_path, new_pdb_file_path)

    return new_pdb_file_path