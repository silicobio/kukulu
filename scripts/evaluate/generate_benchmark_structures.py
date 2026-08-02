from __future__ import annotations

import argparse
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Tuple

if __package__ in (None, ""):
    REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
else:
    REPO_ROOT = Path(__file__).resolve().parents[2]

import openpyxl
import torch

from scripts.infer.generate import generate

GENERATED_SHEET = "Generated PDBs"
REFERENCE_SHEET = "Reference PDBs"
GENERATED_HEADER = [
    "pdb_id", "generated_id", "h_chain_seq", "l_chain_seq",
    "score", "vdw", "elec", "desolv", "bsa", "total",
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


def _init_worker(log_level: str) -> None:
    # numpy/torch/OpenMM's BLAS backends each default to spreading work across every
    # visible core. With N worker processes doing that simultaneously, the machine gets
    # massively oversubscribed (measured ~70 threads/process at defaults). Pin everything
    # to one thread per worker so the process count itself provides the parallelism.
    for var in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENMM_CPU_THREADS",
    ):
        os.environ[var] = "1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    logging.basicConfig(level=log_level, format="%(asctime)s %(levelname)s %(message)s")


def _generate_one(
    checkpoint_path: Path,
    pdb_path: Path,
    device: str,
    chains: Dict[str, str],
    generated_id: int,
    n_per_pdb: int,
    relax_max_iterations: int,
) -> Tuple:
    sample_id = pdb_path.stem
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
    return (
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
    )


def run(
    checkpoint_path: Path,
    pdb_dir: Path,
    template_xlsx: Path,
    output_xlsx: Path,
    n_per_pdb: int,
    device: str,
    relax_max_iterations: int,
    n_workers: int,
    save_every: int,
    log_level: str,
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

    tasks = []
    for pdb_path in pdb_files:
        sample_id = pdb_path.stem
        try:
            chains = _resolve_chains(sample_id, chains_by_id)
        except KeyError as exc:
            logging.warning("Skipping %s: %s", pdb_path.name, exc)
            continue

        for generated_id in range(1, n_per_pdb + 1):
            tasks.append((checkpoint_path, pdb_path, device, chains, generated_id, n_per_pdb, relax_max_iterations))

    next_row = 2
    completed = 0
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(log_level,)) as executor:
        futures = [executor.submit(_generate_one, *task) for task in tasks]
        for future in as_completed(futures):
            row = future.result()
            for col, value in enumerate(row, start=1):
                ws.cell(row=next_row, column=col, value=value)
            next_row += 1
            completed += 1
            logging.info("Completed %d/%d", completed, len(tasks))

            if completed % save_every == 0:
                wb.save(output_xlsx)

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
    parser.add_argument("--relax_max_iterations", type=int, default=0, help="Max AMBER minimization iterations (default: 0, which runs until convergence).")
    parser.add_argument("--log_level", type=str, default="INFO")
    parser.add_argument(
        "--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4),
        help="Parallel worker processes. Relax/HADDOCK scoring are CPU-bound and independent per sample.",
    )
    parser.add_argument("--save_every", type=int, default=10, help="Save the workbook every N completed samples.")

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
        n_workers=args.workers,
        save_every=args.save_every,
        log_level=args.log_level,
    )
