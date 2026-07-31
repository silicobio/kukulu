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

## Benchmarking

`scripts/evaluate/generate_benchmark_structures.py` generates CDR designs for every `.pdb` file
in `paper/benchmarks/pdb/`, scores each one with HADDOCK3, and writes the results into a new
workbook copied from `paper/benchmarks/antibody_benchmarks.xlsx` (the template sheet itself is
never modified). Chain IDs (H/L/antigen) are looked up automatically from the `Reference PDBs`
sheet by matching the pdb filename against its `pdb_id`.

```sh
python scripts/evaluate/generate_benchmark_structures.py \
    --checkpoint .model/kukulu_20260728_001.pt \
    --pdb_dir paper/benchmarks/pdb \
    --template_xlsx paper/benchmarks/antibody_benchmarks.xlsx \
    --output_xlsx paper/benchmarks/antibody_benchmark_complete.xlsx \
    --n 5 \
    --device cpu
```

Requires `hmmscan` (HMMER, used by the legacy ANARCI numbering backend) and `haddock3-score` on
`PATH` in addition to the Python dependencies.

`paper/benchmarks/report.qmd` renders a Quarto dashboard (score distributions per target, a
sortable results table) from `antibody_benchmark_complete.xlsx`. Re-render it after generating
new benchmark data:

```sh
cd paper/benchmarks
QUARTO_PYTHON=../../.venv/bin/python quarto render report.qmd
```
