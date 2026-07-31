from __future__ import annotations

import logging
import os
import tempfile
import importlib
import inspect
import sys
import traceback
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Allow direct execution (`python scripts/infer/generate.py ...`) by
# ensuring the repository root is on sys.path for `scripts.*` imports.
if __package__ in (None, ""):
    repo_root = Path(__file__).resolve().parents[2]
    scripts_root = repo_root / "scripts"
    repo_root_str = str(repo_root)
    scripts_root_str = str(scripts_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    if scripts_root_str not in sys.path:
        sys.path.insert(0, scripts_root_str)

import torch
from biopandas.pdb import PandasPdb

from scripts.convert.atom37_torch import (
    AA_TO_INDEX,
    ATOM_INDEX_MAP,
    coords_tensor_to_pdb,
    ppdb_to_tensor,
)
from scripts.prepare.sequence import (
    AA_3TO1,
    find_fv_and_cdrs_from_ppdb,
    format_resnum,
    get_chain_sequence_with_resnums,
)
from scripts.prepare.structure import fix_structure, get_cdr_residue_keys, mask_cdrs, trim_to_fv
from scripts.train.jepa import BackboneLoopEngine, StructuralJEPAEngine, align_prepped_and_masked
from scripts.evaluate.haddock import haddock3_score


def load_checkpoint(path: str | Path, map_location):
    """Load tensor-only checkpoints without permitting arbitrary pickle globals."""
    version = tuple(int(part) for part in torch.__version__.split("+", 1)[0].split(".")[:2])
    if version < (2, 6):
        raise RuntimeError("PyTorch 2.6 or newer is required for safe checkpoint loading")
    return torch.load(str(path), map_location=map_location, weights_only=True)


@lru_cache(maxsize=4)
def _load_engine_cached(
    checkpoint_path: str,
    checkpoint_mtime_ns: int,
    device_name: str,
):
    del checkpoint_mtime_ns
    device = torch.device(device_name)
    ckpt = load_checkpoint(checkpoint_path, map_location=device)
    model_config = dict(ckpt.get("model_config") or {})

    context_state = ckpt.get("context_encoder", {})
    encoder_weight = context_state.get("spatial_proj.0.weight")
    inferred_input_width = int(encoder_weight.shape[1]) if encoder_weight is not None else None
    embedding_weight = context_state.get("spatial_proj.2.weight")
    if embedding_weight is not None:
        model_config.setdefault("embed_dim", int(embedding_weight.shape[0]))

    full_atom_encoder = inferred_input_width in {111, 148}
    legacy_encoder = inferred_input_width in {12, 111}
    if legacy_encoder:
        model_config.setdefault("spatial_representation", "legacy_cartesian")
        model_config.setdefault("diffusion_coordinate_frame", "global")
        if full_atom_encoder:
            legacy_diffusion = {
                "num_steps": 200,
                "schedule": "linear",
                "beta_start": 1e-4,
                "beta_end": 5e-2,
            }
        else:
            legacy_diffusion = {
                "num_steps": 100,
                "schedule": "linear",
                "beta_start": 1e-4,
                "beta_end": 2e-2,
            }
        configured_diffusion = model_config.get("diffusion_config")
        if isinstance(configured_diffusion, dict):
            configured_diffusion = dict(configured_diffusion)
            configured_diffusion.setdefault("schedule", "linear")
            model_config["diffusion_config"] = configured_diffusion
        else:
            model_config.setdefault("diffusion_config", legacy_diffusion)

    if full_atom_encoder:
        engine = StructuralJEPAEngine(**model_config).to(device)
    else:
        engine = BackboneLoopEngine(**model_config).to(device)

    engine.context_encoder.load_state_dict(ckpt["context_encoder"])
    engine.predictor.load_state_dict(ckpt["predictor"])
    engine.diffusion_head.load_state_dict(ckpt["diffusion_head"])
    engine.target_encoder.load_state_dict(ckpt["target_encoder"])
    template_mean = ckpt.get("global_sidechain_template_mean")
    template_count = ckpt.get("global_sidechain_template_count")
    if template_mean is not None and template_count is not None:
        engine.load_global_sidechain_templates(template_mean, template_count)
    return engine


def _load_engine(checkpoint_path: str | Path, device: torch.device):
    path = Path(checkpoint_path).expanduser().resolve()
    return _load_engine_cached(str(path), path.stat().st_mtime_ns, str(device))


def _ppdb_to_tensors(ppdb: PandasPdb) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, Any]]]:
    """Convert a PandasPdb ATOM table to atom37 tensors in residue order."""
    return ppdb_to_tensor(ppdb)


def _build_batch_from_ppdbs(
    prepared_ppdb: PandasPdb,
    masked_ppdb: PandasPdb,
    sample_name: str,
    device: torch.device,
    expected_cdr_keys: set[Tuple[str, int, str]] | None = None,
) -> Dict[str, Any]:
    target_coords, target_atom_mask, target_info = _ppdb_to_tensors(prepared_ppdb)
    masked_coords, masked_atom_mask, masked_info = _ppdb_to_tensors(masked_ppdb)

    context_coords, context_atom_mask, cdr_mask, residue_info = align_prepped_and_masked(
        target_coords,
        target_atom_mask,
        target_info,
        masked_coords,
        masked_atom_mask,
        masked_info,
        expected_cdr_keys=expected_cdr_keys,
    )

    residue_len = int(context_coords.shape[0])

    target_residue_type = torch.full((residue_len,), -100, dtype=torch.long)
    for i, info in enumerate(residue_info):
        residue_name = str(info.get("residue_name", "UNK")).strip().upper()
        if residue_name in AA_TO_INDEX:
            target_residue_type[i] = AA_TO_INDEX[residue_name]

    chain_index = torch.zeros((residue_len,), dtype=torch.long)
    chain_to_index: Dict[str, int] = {}
    for i, info in enumerate(residue_info):
        chain_id = str(info["chain_id"])
        if chain_id not in chain_to_index:
            chain_to_index[chain_id] = len(chain_to_index)
        chain_index[i] = chain_to_index[chain_id]

    return {
        "sample_name": [sample_name],
        "target_coords": target_coords.unsqueeze(0).to(device),
        "context_coords": context_coords.unsqueeze(0).to(device),
        "target_atom_mask": target_atom_mask.unsqueeze(0).to(device),
        "context_atom_mask": context_atom_mask.unsqueeze(0).to(device),
        "cdr_mask": cdr_mask.unsqueeze(0).to(device),
        "residue_mask": torch.ones((1, residue_len), dtype=torch.bool, device=device),
        "target_residue_type": target_residue_type.unsqueeze(0).to(device),
        "chain_index": chain_index.unsqueeze(0).to(device),
        "residue_lengths": [residue_len],
        "residue_info": [residue_info],
    }


def _coords_to_pdb_string(
    coords_tensor: torch.Tensor,
    mask_tensor: torch.Tensor,
    residue_info: List[Dict[str, Any]],
) -> str:
    """Convert atom37 tensors to a PDB string using existing export utility."""
    with tempfile.NamedTemporaryFile(suffix=".pdb", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        coords_tensor_to_pdb(
            coords_tensor=coords_tensor,
            mask_tensor=mask_tensor,
            output_path=tmp_path,
            residue_info=residue_info,
            infer_residues=False,
        )
        return Path(tmp_path).read_text()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _fix_pdb_string_with_structure_logic(pdb_string: str, chains_to_keep: List[str]) -> str:
    """Apply the same chain-fixing logic used on input PDBs to a PDB string."""
    with tempfile.NamedTemporaryFile(suffix=".pdb", delete=False, mode="w") as tmp:
        tmp_path = tmp.name
        tmp.write(pdb_string)

    try:
        fixed_buffer = fix_structure(Path(tmp_path), chains_to_keep)
        fixed_buffer.seek(0)
        return fixed_buffer.read()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _relax_pdb_string(pdb_string: str, max_iterations: int) -> str:
    """Run AMBER sidechain relaxation using whichever import path is available."""
    module = None
    for module_name in ("scripts.postprocess.relax", "postprocess.relax"):
        try:
            module = importlib.import_module(module_name)
            break
        except ImportError:
            continue

    if module is None:
        raise ImportError("Could not import relax module from scripts.postprocess.relax or postprocess.relax")

    relax_fn = getattr(module, "relax_sidechains_amber")
    return relax_fn(pdb_string, max_iterations=max_iterations)


def _call_generate_loops(
    engine,
    batch: Dict[str, Any],
    atom_presence_threshold: float,
    sample_residues: bool,
    residue_temperature: float,
    rebuild_sidechains: bool,
    use_global_templates: bool,
):
    """Call engine.generate_loops with only the kwargs supported by that engine."""
    candidate_kwargs = {
        "atom_presence_threshold": atom_presence_threshold,
        "sample_residues": sample_residues,
        "residue_temperature": residue_temperature,
        "rebuild_sidechains": rebuild_sidechains,
        "use_global_templates": use_global_templates,
    }
    accepted = set(inspect.signature(engine.generate_loops).parameters.keys())
    supported_kwargs = {k: v for k, v in candidate_kwargs.items() if k in accepted}
    return engine.generate_loops(batch, **supported_kwargs)


@lru_cache(maxsize=16)
def _prepare_generation_inputs_cached(
    pdb_path: str,
    pdb_mtime_ns: int,
    pdb_size: int,
    h_chain: str,
    l_chain: str,
    antigen_chain_ids: Tuple[str, ...],
):
    """Prepare immutable model inputs once per source structure and chain set."""
    del pdb_mtime_ns, pdb_size
    fixed_pdb_buffer = fix_structure(
        Path(pdb_path),
        [h_chain, l_chain, *antigen_chain_ids],
    )
    fixed_pdb_buffer.seek(0)
    fixed_ppdb = PandasPdb().read_pdb_from_list(fixed_pdb_buffer.readlines())

    fv_cdr_info = find_fv_and_cdrs_from_ppdb(fixed_ppdb, h_chain, l_chain)
    cdr_bounds = {
        "h": [
            (
                fv_cdr_info[f"cdrh{index}_start"],
                fv_cdr_info[f"cdrh{index}_end"],
            )
            for index in (1, 2, 3)
        ],
        "l": [
            (
                fv_cdr_info[f"cdrl{index}_start"],
                fv_cdr_info[f"cdrl{index}_end"],
            )
            for index in (1, 2, 3)
        ],
    }
    prepared_atom_df = trim_to_fv(
        fixed_ppdb,
        h_chain,
        l_chain,
        fv_cdr_info["fv_h_start"],
        fv_cdr_info["fv_h_end"],
        fv_cdr_info["fv_l_start"],
        fv_cdr_info["fv_l_end"],
    )
    prepared_ppdb = PandasPdb()
    prepared_ppdb.df["ATOM"] = prepared_atom_df
    masked_ppdb = mask_cdrs(prepared_ppdb, h_chain, l_chain, cdr_bounds)
    expected_cdr_keys = frozenset(
        get_cdr_residue_keys(
            prepared_ppdb,
            h_chain_id=h_chain,
            l_chain_id=l_chain,
            cdr_bounds=cdr_bounds,
        )
    )

    prepared_h_seq = get_chain_sequence_with_resnums(
        prepared_ppdb,
        h_chain,
        fill_gaps=True,
    )
    prepared_l_seq = get_chain_sequence_with_resnums(
        prepared_ppdb,
        l_chain,
        fill_gaps=True,
    )
    masked_h_seq = get_chain_sequence_with_resnums(
        masked_ppdb,
        h_chain,
        fill_gaps=True,
    )
    masked_l_seq = get_chain_sequence_with_resnums(
        masked_ppdb,
        l_chain,
        fill_gaps=True,
    )
    prep_metadata = {
        **{
            key: format_resnum(value)
            for key, value in fv_cdr_info.items()
        },
        "input_h_seq": "".join(aa for _, aa in prepared_h_seq),
        "input_l_seq": "".join(aa for _, aa in prepared_l_seq),
        "masked_h_seq": "".join(aa for _, aa in masked_h_seq),
        "masked_l_seq": "".join(aa for _, aa in masked_l_seq),
    }
    return prepared_ppdb, masked_ppdb, expected_cdr_keys, prep_metadata


def generate(
    checkpoint_path: str | Path,
    pdb_path: str | Path,
    device: str = "cuda",
    h_chain: str = "H",
    l_chain: str = "L",
    antigen_chains: str = "A",
    atom_presence_threshold: float = 0.5,
    sample_residues: bool = True,
    residue_temperature: float = 1.0,
    rebuild_sidechains: bool = True,
    use_global_templates: bool = True,
    relax_max_iterations: int = 0,
) -> Dict[str, Any]:
    """Generate CDR loops from one input complex and return a PDB string.

    This runs preprocessing and masking in memory and does not require
    masked/prepared PDB file paths.
    """
    resolved_device = torch.device(device if device == "cpu" or torch.cuda.is_available() else "cpu")

    pdb_path = Path(pdb_path).expanduser().resolve()
    sample_name = pdb_path.stem

    metadata: Dict[str, Any] = {
        "pdb_id": sample_name,
        "h_chain": h_chain,
        "l_chain": l_chain,
        "antigen_chains": antigen_chains.split("|"),
        "errors": [],
    }

    try:
        engine = _load_engine(checkpoint_path=checkpoint_path, device=resolved_device)
        pdb_stat = pdb_path.stat()
        (
            prepared_ppdb,
            masked_ppdb,
            expected_cdr_keys,
            prep_metadata,
        ) = _prepare_generation_inputs_cached(
            str(pdb_path),
            pdb_stat.st_mtime_ns,
            pdb_stat.st_size,
            h_chain,
            l_chain,
            tuple(antigen_chains.split("|")),
        )
        metadata.update(prep_metadata)

    except Exception as exc:
        metadata["errors"].append(str(exc))
        logging.warning("\tStructure prep error: %s", exc)
        return metadata

    try:
        logging.info(f"\tGenerating CDR loops")
        batch = _build_batch_from_ppdbs(
            prepared_ppdb=prepared_ppdb,
            masked_ppdb=masked_ppdb,
            sample_name=sample_name,
            device=resolved_device,
            expected_cdr_keys=expected_cdr_keys,
        )

        generated = _call_generate_loops(
            engine=engine,
            batch=batch,
            atom_presence_threshold=atom_presence_threshold,
            sample_residues=sample_residues,
            residue_temperature=residue_temperature,
            rebuild_sidechains=rebuild_sidechains,
            use_global_templates=use_global_templates,
        )

        length = int(batch["residue_lengths"][0])
        cdr_mask = batch["cdr_mask"][0, :length].detach().cpu().bool()
        residue_info = batch["residue_info"][0]
        pred_residue_names = generated["pred_residue_names"][0]

        updated_residue_info: List[Dict[str, Any]] = []
        for idx in range(length):
            residue_meta = dict(residue_info[idx])
            if cdr_mask[idx]:
                residue_meta["residue_name"] = pred_residue_names[idx]
            updated_residue_info.append(residue_meta)

        logging.info(f"\tGenerating full PDB string from generated coordinates")
        generated_pdb = _coords_to_pdb_string(
            coords_tensor=generated["generated_coords"][0, :length].cpu(),
            mask_tensor=generated["generated_atom_mask"][0, :length].cpu(),
            residue_info=updated_residue_info,
        )

        ## Save full sequences with new CDRs and count of generated residues in CDRs
        # metadata["generated_pdb"] = generated_pdb
        generated_h_seq = "".join(
            AA_3TO1.get(str(res.get("residue_name", "UNK")).upper(), "X")
            for res in updated_residue_info
            if str(res.get("chain_id", "")) == h_chain
        )
        generated_l_seq = "".join(
            AA_3TO1.get(str(res.get("residue_name", "UNK")).upper(), "X")
            for res in updated_residue_info
            if str(res.get("chain_id", "")) == l_chain
        )

        metadata["generated_h_seq"] = generated_h_seq
        metadata["generated_l_seq"] = generated_l_seq
        metadata["generated_cdr_residue_count"] = int(cdr_mask.sum().item())

        chains_to_keep = [h_chain, l_chain] + antigen_chains.split("|")
        logging.info(f"\tFixing generated PDB with same structure logic as input")
        fixed_generated_pdb = _fix_pdb_string_with_structure_logic(generated_pdb, chains_to_keep)
        # metadata["fixed_generated_pdb"] = fixed_generated_pdb

        logging.info(f"\tRelaxing generated PDB with AMBER")
        try:
            relaxed_generated_pdb = _relax_pdb_string(
                fixed_generated_pdb,
                max_iterations=relax_max_iterations,
            )
            metadata["generated_pdb"] = relaxed_generated_pdb
            metadata["relaxation_applied"] = True
        except Exception as relax_exc:
            # Keep generation successful even when minimization/protonation fails.
            metadata["generated_pdb"] = fixed_generated_pdb
            metadata["relaxation_applied"] = False
            metadata["relaxation_error"] = str(relax_exc)
            logging.warning("\tRelaxation failed; returning unrelaxed generated structure: %s", relax_exc)

    except Exception as exc:
        metadata["errors"].append(str(exc))
        logging.warning("\tGeneration error: %s", exc)
        logging.warning("\tGeneration traceback:\n%s", traceback.format_exc())

    try:
        logging.info(f"\tEvaluating generated structure with HADDOCK3 scoring function")
        haddock_scores = haddock3_score(metadata["generated_pdb"])
        metadata["haddock_scores"] = haddock_scores
    except Exception as exc:
        metadata["errors"].append(str(exc))
        logging.warning("\tHADDOCK3 scoring error: %s", exc)
        logging.warning("\tHADDOCK3 traceback:\n%s", traceback.format_exc())

    return metadata


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate CDR loops from a PDB file using a trained model.")
    parser.add_argument("checkpoint_path", nargs="?", default=None, help="Path to the trained model checkpoint.")
    parser.add_argument("pdb_path", nargs="?", default=None, help="Path to the input PDB file.")
    parser.add_argument("--checkpoint", dest="checkpoint", type=str, default=None, help="Path to the trained model checkpoint.")
    parser.add_argument("--pdb_path", dest="pdb_path_flag", type=str, default=None, help="Path to the input PDB file.")
    parser.add_argument("--device", type=str, default="cuda", help="Device to run the model on (default: cuda).")
    parser.add_argument("--h_chain", type=str, default="H", help="Heavy chain identifier (default: H).")
    parser.add_argument("--l_chain", type=str, default="L", help="Light chain identifier (default: L).")
    parser.add_argument("--antigen_chains", type=str, default="A", help="Antigen chain identifiers (default: A).")
    parser.add_argument("--atom_presence_threshold", type=float, default=0.5, help="Threshold for atom presence (default: 0.5).")
    parser.add_argument("--sample_residues", action="store_true", help="Whether to sample residues during generation.")
    parser.add_argument("--residue_temperature", type=float, default=1.0, help="Temperature for residue sampling (default: 1.0).")
    parser.add_argument("--rebuild_sidechains", action="store_true", help="Whether to rebuild sidechains after generation.")
    parser.add_argument("--use_global_templates", action="store_true", help="Whether to use global templates for sidechain rebuilding.")
    parser.add_argument("--relax_max_iterations", type=int, default=0, help="Maximum iterations for AMBER relaxation (default: 0, which is until convergence).")

    args = parser.parse_args()

    checkpoint_path = args.checkpoint or args.checkpoint_path
    pdb_path = args.pdb_path_flag or args.pdb_path
    if not checkpoint_path or not pdb_path:
        parser.error("Provide checkpoint and pdb path via positional args or --checkpoint/--pdb_path flags.")

    result = generate(
        checkpoint_path=checkpoint_path,
        pdb_path=pdb_path,
        device=args.device,
        h_chain=args.h_chain,
        l_chain=args.l_chain,
        antigen_chains=args.antigen_chains,
        atom_presence_threshold=args.atom_presence_threshold,
        sample_residues=args.sample_residues,
        residue_temperature=args.residue_temperature,
        rebuild_sidechains=args.rebuild_sidechains,
        use_global_templates=args.use_global_templates,
        relax_max_iterations=args.relax_max_iterations,
    )

    print(result)