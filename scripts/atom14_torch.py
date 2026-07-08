import torch
import pandas as pd
import numpy as np
from biopandas.pdb import PandasPdb

## Standardized 14-atom ordering for all amino acid residues
## Virtual atoms will occupy slots that a specific residue doesn't naturally possess
BOLTZ_14_ATOMS = [
    'N', 'CA', 'C', 'O', 'CB', 'CG', 'CG1', 'CG2', 
    'CD', 'CD1', 'CD2', 'CE', 'NZ', 'OXT'
]
ATOM_INDEX_MAP = {name: i for i, name in enumerate(BOLTZ_14_ATOMS)}

def load_pdb_boltzgen_style(pdb_path):
    """
    ## Example usage:
    coords, mask = load_pdb_boltzgen_style("your_protein.pdb")
    """
    ## 1. Load the file
    ppdb = PandasPdb().read_pdb(pdb_path)
    df = ppdb.df['ATOM']
    
    ## Group the dataframe by individual residues
    residues = df.groupby(['chain_id', 'residue_number', 'residue_name'])
    
    all_coords = []
    all_masks = []
    
    for (_, _, res_name), group in residues:
        ## Initialize an empty array for 14 atoms (x, y, z) and a boolean mask
        res_coords = np.zeros((14, 3), dtype=np.float32)
        res_mask = np.zeros((14,), dtype=np.float32)
        
        ## Fill the slots based on the standardized dictionary index
        for _, row in group.iterrows():
            atom_name = row['atom_name'].strip()
            if atom_name in ATOM_INDEX_MAP:
                idx = ATOM_INDEX_MAP[atom_name]
                res_coords[idx] = [row['x_coord'], row['y_coord'], row['z_coord']]
                res_mask[idx] = 1.0 # 1.0 = Real Atom, 0.0 = Virtual Padding
                
        all_coords.append(res_coords)
        all_masks.append(res_mask)
        
    ## Convert lists to PyTorch tensors
    coords_tensor = torch.tensor(np.array(all_coords), dtype=torch.float32) ## Shape: (L, 14, 3)
    mask_tensor = torch.tensor(np.array(all_masks), dtype=torch.float32)    ## Shape: (L, 14)
    
    return coords_tensor, mask_tensor



## Function to convert coordinates tensor to a PDB with biopandas
def coords_tensor_to_pdb(coords_tensor, mask_tensor, output_path):
    """
    Converts a coordinates tensor and mask tensor to a PDB file.

    Args:
        coords_tensor (torch.Tensor): The coordinates tensor of shape (N, 14, 3).
        mask_tensor (torch.Tensor): The mask tensor of shape (N, 14).
        output_path (str): The path to save the output PDB file.
    """
    ppdb = PandasPdb()
    atom_columns = [
        'line_idx', 'record_name', 'atom_number', 'blank_1', 'atom_name', 'alt_loc',
        'residue_name', 'blank_2', 'chain_id', 'residue_number', 'insertion', 'blank_3',
        'x_coord', 'y_coord', 'z_coord', 'occupancy', 'b_factor', 'blank_4',
        'segment_id', 'element_symbol', 'charge'
    ]
    atom_records = []

    for i in range(coords_tensor.shape[0]):
        for j in range(coords_tensor.shape[1]):
            if mask_tensor[i, j].item() > 0.5:  ## Only include real atoms
                atom_name = BOLTZ_14_ATOMS[j]
                x, y, z = coords_tensor[i, j].tolist()
                atom_records.append({
                    'line_idx': len(atom_records),
                    'record_name': 'ATOM',
                    'atom_number': len(atom_records) + 1,
                    'blank_1': '',
                    'atom_name': atom_name,
                    'alt_loc': '',
                    'residue_name': 'RES',  ## Placeholder residue name
                    'blank_2': '',
                    'chain_id': 'A',        ## Placeholder chain ID
                    'residue_number': i + 1, ## Sequential residue number
                    'insertion': '',
                    'blank_3': '',
                    'x_coord': x,
                    'y_coord': y,
                    'z_coord': z,
                    'occupancy': 1.00,
                    'b_factor': 0.00,
                    'blank_4': '',
                    'segment_id': '',
                    'element_symbol': atom_name[0],  ## First letter of atom name as element
                    'charge': np.nan,
                })

    if not atom_records:
        raise ValueError("No atoms selected for PDB export. Check mask_tensor values.")

    ppdb.df['ATOM'] = pd.DataFrame(atom_records, columns=atom_columns)
    ppdb.to_pdb(path=output_path, records=['ATOM'], gz=False, append_newline=True)




## Conceptualization of the BoltzGen forward noising step
def forward_noising_step(coords, mask, t):
    """
    coords: Tensor of shape (Batch, L, 14, 3)
    mask: Tensor of shape (Batch, L, 14) indicating real atoms
    """
    noise = torch.randn_like(coords)
    
    ## Broadcast noise scale over the timeline coefficients (alpha_t)
    ## Only inject noise into the positions of real atoms (mask == 1)
    ## Virtual padding atoms stay zeroed out so they don't break the loss functions
    masked_noise = noise * mask.unsqueeze(-1)
    
    ## Apply standard diffusion coordinate perturbation
    ## noisy_coords = sqrt(alpha_cum[t]) * coords + sqrt(1 - alpha_cum[t]) * masked_noise
    return masked_noise

