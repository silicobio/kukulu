from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict

if __package__ in (None, ""):
    REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
else:
    REPO_ROOT = Path(__file__).resolve().parents[2]

import openpyxl

from scripts.infer.generate import generate, load_checkpoint
from scripts.evaluate.structure_metrics import cdr_structure_metrics
from scripts.train.split import (
    assert_checkpoint_is_leakage_safe,
    canonical_pdb_id,
    load_benchmark_references,
)

GENERATED_SHEET = "Generated PDBs"
REFERENCE_SHEET = "Reference PDBs"
GENERATED_HEADER = [
    "pdb_id", "generated_id", "h_chain_seq", "l_chain_seq",
    "score", "vdw", "elec", "desolv", "bsa", "total",
    "framework_ca_rmsd", "cdr_ca_rmsd", "cdr_backbone_rmsd",
    "cdr_all_atom_rmsd", "cdr_all_atom_coverage",
    "cdr_identity_match_fraction", "cdr_peptide_bond_rmse", "cdr_clash_count",
]


def _load_reference_chains(wb: "openpyxl.Workbook") -> Dict[str, Dict[str, str]]:
    """pdb_id -> {h_chain, l_chain, antigen_chains}, read from the Reference PDBs sheet."""
    ws = wb[REFERENCE_SHEET]
    header = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    idx = {name: i for i, name in enumerate(header)}

    chains_by_id: Dict[str, Dict[str, str]] = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        pdb_id = row[idx["pdb_id"]]
        if pdb_id is None:
            continue
        chains_by_id[str(pdb_id)] = {
            "h_chain": row[idx["h_chain"]],
            "l_chain": row[idx["l_chain"]],
            "antigen_chains": row[idx["antigen_chains"]],
        }
    return chains_by_id


def _resolve_chains(sample_id: str, chains_by_id: Dict[str, Dict[str, str]]) -> Dict[str, str]:
    if sample_id in chains_by_id:
        return chains_by_id[sample_id]
    # PDB files in paper/benchmarks/pdb are named "pdb<id>.pdb" (e.g. pdb5jxe.pdb)
    # while the Reference PDBs sheet keys on the bare id (e.g. "5jxe").
    stripped = sample_id[3:] if sample_id.lower().startswith("pdb") else sample_id
    if stripped in chains_by_id:
        return chains_by_id[stripped]
    raise KeyError(
        f"No chain metadata found in '{REFERENCE_SHEET}' for '{sample_id}' (also tried '{stripped}')."
    )


def run(
    checkpoint_path: Path,
    pdb_dir: Path,
    template_xlsx: Path,
    output_xlsx: Path,
    n_per_pdb: int,
    device: str,
    relax_max_iterations: int,
    allow_unverified_checkpoint: bool = False,
) -> None:
    wb = openpyxl.load_workbook(template_xlsx)
    chains_by_id = _load_reference_chains(wb)

    ws = wb[GENERATED_SHEET]
    if ws.max_row > 1:
        ws.delete_rows(2, ws.max_row - 1)
    for col, name in enumerate(GENERATED_HEADER, start=1):
        ws.cell(row=1, column=col, value=name)

    pdb_files = sorted(pdb_dir.glob("*.pdb"))
    if not pdb_files:
        raise FileNotFoundError(f"No .pdb files found in {pdb_dir}")

    references = {
        reference.pdb_id: reference
        for reference in load_benchmark_references(template_xlsx)
    }
    benchmark_samples = []
    for pdb_path in pdb_files:
        pdb_id = canonical_pdb_id(pdb_path.stem)
        if pdb_id not in references:
            raise KeyError(f"No benchmark reference sequence found for {pdb_path.name}")
        benchmark_samples.append(references[pdb_id])

    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    if checkpoint.get("data_provenance") is None and allow_unverified_checkpoint:
        logging.warning("Benchmark provenance check bypassed for a legacy checkpoint")
    else:
        assert_checkpoint_is_leakage_safe(checkpoint, benchmark_samples)

    next_row = 2
    for pdb_path in pdb_files:
        sample_id = pdb_path.stem
        try:
            chains = _resolve_chains(sample_id, chains_by_id)
        except KeyError as exc:
            logging.warning("Skipping %s: %s", pdb_path.name, exc)
            continue

        for generated_id in range(1, n_per_pdb + 1):
            logging.info("[%s] generating structure %d/%d", sample_id, generated_id, n_per_pdb)
            metadata = generate(
                checkpoint_path=checkpoint_path,
                pdb_path=pdb_path,
                device=device,
                h_chain=str(chains["h_chain"]),
                l_chain=str(chains["l_chain"]),
                antigen_chains=str(chains["antigen_chains"]),
                relax_max_iterations=relax_max_iterations,
            )

            if metadata.get("errors"):
                logging.warning("[%s #%d] errors: %s", sample_id, generated_id, metadata["errors"])

            scores = metadata.get("haddock_scores") or {}
            structure_scores = {}
            generated_pdb = metadata.get("generated_pdb")
            if generated_pdb:
                try:
                    cdr_bounds = {
                        "h": [
                            (
                                metadata[f"cdrh{index}_start"],
                                metadata[f"cdrh{index}_end"],
                            )
                            for index in (1, 2, 3)
                        ],
                        "l": [
                            (
                                metadata[f"cdrl{index}_start"],
                                metadata[f"cdrl{index}_end"],
                            )
                            for index in (1, 2, 3)
                        ],
                    }
                    structure_scores = cdr_structure_metrics(
                        reference_pdb_path=pdb_path,
                        generated_pdb=generated_pdb,
                        h_chain=str(chains["h_chain"]),
                        l_chain=str(chains["l_chain"]),
                        cdr_bounds=cdr_bounds,
                    )
                except Exception as exc:
                    logging.warning(
                        "[%s #%d] structural metrics failed: %s",
                        sample_id,
                        generated_id,
                        exc,
                    )

            row = [
                sample_id,
                generated_id,
                metadata.get("generated_h_seq"),
                metadata.get("generated_l_seq"),
                scores.get("score"),
                scores.get("vdw"),
                scores.get("elec"),
                scores.get("desolv"),
                scores.get("bsa"),
                scores.get("total"),
                structure_scores.get("framework_ca_rmsd"),
                structure_scores.get("cdr_ca_rmsd"),
                structure_scores.get("cdr_backbone_rmsd"),
                structure_scores.get("cdr_all_atom_rmsd"),
                structure_scores.get("cdr_all_atom_coverage"),
                structure_scores.get("cdr_identity_match_fraction"),
                structure_scores.get("cdr_peptide_bond_rmse"),
                structure_scores.get("cdr_clash_count"),
            ]
            for col, value in enumerate(row, start=1):
                ws.cell(row=next_row, column=col, value=value)
            next_row += 1

            # Save incrementally so partial progress survives a crash on a later structure.
            wb.save(output_xlsx)

    logging.info("Wrote %s", output_xlsx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate N CDR designs per benchmark PDB and score them into a new benchmarks workbook."
    )
    parser.add_argument("--checkpoint", type=Path, default=REPO_ROOT / ".model" / "kukulu_20260728_001.pt")
    parser.add_argument("--pdb_dir", type=Path, default=REPO_ROOT / "paper" / "benchmarks" / "pdb")
    parser.add_argument("--template_xlsx", type=Path, default=REPO_ROOT / "paper" / "benchmarks" / "antibody_benchmarks.xlsx")
    parser.add_argument("--output_xlsx", type=Path, default=REPO_ROOT / "paper" / "benchmarks" / "antibody_benchmark_complete.xlsx")
    parser.add_argument("--n", type=int, default=5, help="Number of structures to generate per pdb file.")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--relax_max_iterations", type=int, default=200)
    parser.add_argument(
        "--allow_unverified_checkpoint",
        action="store_true",
        help="Allow legacy checkpoints without leakage-safe training provenance.",
    )
    parser.add_argument("--log_level", type=str, default="INFO")

    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s")

    run(
        checkpoint_path=args.checkpoint,
        pdb_dir=args.pdb_dir,
        template_xlsx=args.template_xlsx,
        output_xlsx=args.output_xlsx,
        n_per_pdb=args.n,
        device=args.device,
        relax_max_iterations=args.relax_max_iterations,
        allow_unverified_checkpoint=args.allow_unverified_checkpoint,
    )
