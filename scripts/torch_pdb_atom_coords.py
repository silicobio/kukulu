import torch
import torch.nn as nn
from biopandas.pdb import PandasPdb

## 1. Dictionary mapping element/atom letters to integer IDs
ATOM_MAP = {'C': 0, 'N': 1, 'O': 2, 'S': 3, 'H': 4}
UNKNOWN_ID = 5

## 2. Read the PDB File
ppdb = PandasPdb().read_pdb('your_protein.pdb')
atom_df = ppdb.df['ATOM']

## 3. Extract Continuous Coordinates -> Shape: (num_atoms, 3)
coords = atom_df[['x_coord', 'y_coord', 'z_coord']].values
coords_tensor = torch.tensor(coords, dtype=torch.float32)

## 4. Extract Categorical Element Letters and Map to Integers
## (PDB standard populates the 'element_symbol' column)
elements = atom_df['element_symbol'].str.strip().str.upper()
element_ids = [ATOM_MAP.get(elem, UNKNOWN_ID) for elem in elements]
element_tensor = torch.tensor(element_ids, dtype=torch.long) # Shape: (num_atoms,)

print("Coordinates Shape:", coords_tensor.shape)
print("Element IDs Shape:", element_tensor.shape)

## Turn the discrete atom letters into continuous vector embeddings
atom_embedding_layer = nn.Embedding(num_embeddings=6, embedding_dim=64)
atom_features = atom_embedding_layer(element_tensor) # Shape: (num_atoms, 64)
