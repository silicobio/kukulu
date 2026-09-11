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

## Training

To use the same prepared and masked PDB structures as in the examples, first download the dataset:
```bash
hf download silicobio/kukulu_prepared_antibody-antigen_structures --repo-type=dataset --local-dir data/pdbs
```

Otherwise, the logic to download and prepare the structures is in `scripts/00_download_structures.ipynb` and `scripts/01_prepare_structures.ipynb`, respectively. `scripts/01_prepare_structures.ipynb` repairs each complex before assigning Fv/CDR
boundaries and preserves PDB insertion codes when trimming and masking loops.


To train, use the logic in `scripts/02_train_jepa_model.ipynb`, which performs the following steps:

- excludes benchmark PDBs and antibody-chain homologs at 95% identity;
- groups duplicate PDB and exact heavy/light sequences across train/validation;
- trains the local-frame, distance-aware encoder with framework-frame cosine diffusion; and
- stores split provenance and sidechain templates in every checkpoint.

Keep `paper/benchmarks/antibody_benchmarks.xlsx` fixed while training so checkpoint provenance describes the benchmark holdout that was actually used. The cached trainning split is in `data/cache/leakage_safe_split_manifest.json`.

## Benchmarking

`scripts/evaluate/generate_benchmark_structures.py` generates CDR designs for every `.pdb` file
in `paper/benchmarks/pdb/`, scores each one with HADDOCK3, and writes the results into a new
workbook copied from `paper/benchmarks/antibody_benchmarks.xlsx` (the template sheet itself is
never modified). Chain IDs (H/L/antigen) are looked up automatically from the `Reference PDBs`
sheet by matching the pdb filename against its `pdb_id`. Before generation, the script rejects
checkpoints whose recorded training PDBs or antibody sequences overlap the requested benchmark.
It reports framework-aligned CDR CA/backbone RMSDs, peptide-bond error, clashes, and all-atom
RMSD only when CDR identities match and reference atom coverage is complete, in addition to
HADDOCK scores.

```sh
python scripts/evaluate/generate_benchmark_structures.py \
    --checkpoint .model/kukulu_20260728_001.pt \
    --pdb_dir paper/benchmarks/pdb \
    --template_xlsx paper/benchmarks/antibody_benchmarks.xlsx \
    --output_xlsx paper/benchmarks/antibody_benchmark_complete.xlsx \
    --n 5 \
    --device cpu
```

Legacy checkpoints without split provenance are rejected by default. Use
`--allow_unverified_checkpoint` only when intentionally reproducing historical, non-comparable
results.

Requires `hmmscan` (HMMER, used by the legacy ANARCI numbering backend) and `haddock3-score` on
`PATH` in addition to the Python dependencies.

`paper/benchmarks/report.qmd` renders a Quarto dashboard (score distributions per target, a
sortable results table) from `antibody_benchmark_complete.xlsx`. Re-render it after generating
new benchmark data:

```sh
cd paper/benchmarks
QUARTO_PYTHON=../../.venv/bin/python quarto render report.qmd
```
