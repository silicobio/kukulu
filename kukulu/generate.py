from __future__ import annotations

from pathlib import Path
from typing import Any, Dict


def generate(
    checkpoint_path: str | Path,
    pdb_path: str | Path,
    device: str = "cuda",
    h_chain: str = "H",
    l_chain: str = "L",
    antigen_chains: str = "A",
    atom_presence_threshold: float = 0.5,
    sample_residues: bool = True,
    residue_temperature: float = 0.8,
    rebuild_sidechains: bool = True,
    use_global_templates: bool = True,
    relax_max_iterations: int = 0,
) -> Dict[str, Any]:
    """Import-friendly wrapper around the inference pipeline."""
    from scripts.infer.generate import generate as _generate

    return _generate(
        checkpoint_path=checkpoint_path,
        pdb_path=pdb_path,
        device=device,
        h_chain=h_chain,
        l_chain=l_chain,
        antigen_chains=antigen_chains,
        atom_presence_threshold=atom_presence_threshold,
        sample_residues=sample_residues,
        residue_temperature=residue_temperature,
        rebuild_sidechains=rebuild_sidechains,
        use_global_templates=use_global_templates,
        relax_max_iterations=relax_max_iterations,
    )
