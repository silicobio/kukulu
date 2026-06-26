import torch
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

## Example usage:
## coords, mask = load_pdb_boltzgen_style("your_protein.pdb")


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

