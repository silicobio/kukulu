
from biopandas.pdb import PandasPdb
from abnumber import Chain



AA_3TO1 = {
    'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E',
    'GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F',
    'PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V',
    'MSE':'M'  # selenomethionine, common in crystal structures
}

def get_chain_sequence_with_resnums(ppdb, chain_id, fill_gaps=False):
    """One (resnum, aa) pair per residue, in PDB order, using CA atoms only.
    Returns resnum as (residue_number, insertion_code) to handle insertion codes safely."""
    atom_df = ppdb.df['ATOM']
    chain_df = atom_df[(atom_df['chain_id'] == chain_id) & (atom_df['atom_name'] == 'CA')]
    chain_df = chain_df.sort_values(['residue_number', 'insertion'])

    residues = [
        ((row['residue_number'], row['insertion']), AA_3TO1.get(row['residue_name'], 'X'))
        for _, row in chain_df.iterrows()
    ]

    if fill_gaps:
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


def find_fv_and_cdrs(pdb_path, h_chain_id, l_chain_id):
    ppdb = PandasPdb().read_pdb(pdb_path)
    results = {}

    for role, chain_id in [('h', h_chain_id), ('l', l_chain_id)]:
        residues = get_chain_sequence_with_resnums(ppdb, chain_id)
        resnums = [r[0] for r in residues]
        full_seq = ''.join(r[1] for r in residues)

        ## Run AbNumber to annotate the sequence and find Fv/CDR regions
        chain = Chain(full_seq, scheme='chothia')
        fv_seq = chain.seq  # ungapped Fv region ANARCI recognized

        fv_start_idx = full_seq.find(fv_seq)
        if fv_start_idx == -1:
            raise ValueError(f"Could not locate Fv sequence in chain {chain_id}")
        fv_end_idx = fv_start_idx + len(fv_seq) - 1

        results[f'fv_{role}_start'] = resnums[fv_start_idx]
        results[f'fv_{role}_end'] = resnums[fv_end_idx]

        for cdr in ['cdr1', 'cdr2', 'cdr3']:
            cdr_seq = getattr(chain, f'{cdr}_seq')
            cdr_offset = fv_seq.find(cdr_seq)
            cdr_start_idx = fv_start_idx + cdr_offset
            cdr_end_idx = cdr_start_idx + len(cdr_seq) - 1

            label = f'cdr{role}{cdr[-1]}'  # cdrh1, cdrh2, cdrh3, cdrl1...
            results[f'{label}_start'] = resnums[cdr_start_idx]
            results[f'{label}_end'] = resnums[cdr_end_idx]

    return results

def format_resnum(resnum_tuple):
    """(96, '') -> '96'   |   (111, 'A') -> '111A'"""
    num, icode = resnum_tuple
    return f"{num}{icode}".strip()


