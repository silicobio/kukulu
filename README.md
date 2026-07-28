# kūkulu - Diffusion-Based Reconstruction of Antibody CDR Loops using a Structure-Aware Joint Embedding Predictive Architecture

<!-- <footer>"kūkulu" means "construction" in native Hawaiian.</footer> -->

<h3 align="right">Silico Biosciences</h3>


## Usage
<!-- 
```sh
kukulu generate \
    --file complex.pdb \
    --h_chain H \
    --l_chain L \
    --antigen_chains A|B \
    --mode cdrs_only \
    --n_seqs 5 \
    --temp 0.7
``` -->

```py
from kukulu import generate
import json

result = generate(
    checkpoint_path="checkpoint.pt",
    pdb_path="1ABC.pdb",
    h_chain="H",
    l_chain="L",
    antigen_chains="A|B",
    device="cuda"
)

print(json.dumps(result, indent=4))

```
