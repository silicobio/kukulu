from __future__ import annotations

import logging
from io import StringIO
import re


def _prepare_with_pdbfixer(pdb_string: str, ph: float, forcefield=None):
	"""Attempt to repair a structure so AMBER templates can be applied."""
	from pdbfixer import PDBFixer

	fixer = PDBFixer(pdbfile=StringIO(pdb_string))
	fixer.findMissingResidues()
	fixer.missingResidues = {}
	fixer.findNonstandardResidues()
	fixer.replaceNonstandardResidues()
	fixer.removeHeterogens(keepWater=False)
	fixer.findMissingAtoms()
	fixer.addMissingAtoms()
	if forcefield is None:
		fixer.addMissingHydrogens(ph)
	else:
		fixer.addMissingHydrogens(ph, forcefield=forcefield)
	return fixer.topology, fixer.positions


def _has_sg_sg_bond(topology, residue):
	for atom1, atom2 in topology.bonds():
		if atom1.residue == residue and atom1.name == "SG" and atom2.name == "SG":
			return True
		if atom2.residue == residue and atom2.name == "SG" and atom1.name == "SG":
			return True
	return False


def _is_cys_cyx_external_bond_error(message: str) -> bool:
	return (
		"No template found for residue" in message
		and "(CYS)" in message
		and "match CYX" in message
		and "externally bonded atoms" in message
	)


def _create_system_resolving_cys(forcefield, topology, no_cutoff, h_bonds):
	"""Create an OpenMM system and resolve ambiguous CYS templates on demand."""
	residue_templates = {}
	residues = list(topology.residues())

	for _ in range(30):
		try:
			return forcefield.createSystem(
				topology,
				nonbondedMethod=no_cutoff,
				constraints=h_bonds,
				ignoreExternalBonds=True,
				residueTemplates=residue_templates,
			)
		except Exception as exc:
			msg = str(exc)
			multiple_match = re.search(
				r"Multiple non-identical matching templates found for residue (\d+) \(CYS\): ([A-Z0-9, ]+)\.",
				msg,
			)
			template_mismatch_match = re.search(
				r"No template found for residue (\d+) \(CYS\)\.\s+The atoms and bonds in the residue match ([A-Z0-9]+), but the set of externally bonded atoms has \d+ [A-Za-z]+ atom too many\.",
				msg,
			)

			if multiple_match:
				res_index = int(multiple_match.group(1))
				options = [opt.strip() for opt in multiple_match.group(2).split(",")]
				residue = residues[res_index]

				if _has_sg_sg_bond(topology, residue) and "CYX" in options:
					chosen = "CYX"
				elif "CYS" in options:
					chosen = "CYS"
				else:
					chosen = options[0]
			elif template_mismatch_match:
				res_index = int(template_mismatch_match.group(1))
				residue = residues[res_index]
				matched_template = template_mismatch_match.group(2)

				# Prefer the standard CYS template unless OpenMM forces a different one.
				if matched_template == "CYX":
					chosen = "CYS"
				else:
					chosen = matched_template
			else:
				raise

			if residue_templates.get(residue) == chosen:
				raise

			residue_templates[residue] = chosen

	raise RuntimeError("Failed to resolve ambiguous CYS templates for AMBER system creation")


def relax_sidechains_amber(
	pdb_string: str,
	*,
	max_iterations: int = 0,
	backbone_restraint_k: float = 1000.0,
	add_hydrogens: bool = True,
	ph: float = 7.0,
) -> str:
	"""Relax protein sidechains with OpenMM using an AMBER force field.

	This performs energy minimization while applying harmonic positional
	restraints to backbone atoms (N, CA, C, O), which lets sidechains relax
	without large backbone movement.

	Args:
		pdb_string: Input PDB contents.
		max_iterations: Max minimization iterations. ``0`` means until
			convergence.
		backbone_restraint_k: Restraint strength in kJ/mol/nm^2 for backbone
			atoms.
		add_hydrogens: If True, attempt to protonate before minimization.
			A PDBFixer-based fallback is used for incomplete structures.
		ph: pH used when adding hydrogens.

	Returns:
		Relaxed structure as a PDB string.
	"""
	if not isinstance(pdb_string, str) or not pdb_string.strip():
		raise ValueError("pdb_string must be a non-empty string")

	try:
		from openmm import CustomExternalForce, LangevinIntegrator, Platform, unit
		from openmm.app import ForceField, HBonds, Modeller, NoCutoff, PDBFile, Simulation
	except Exception as exc:
		raise ImportError(
			"OpenMM is required for AMBER relaxation. Install openmm in your environment."
		) from exc

	pdb = PDBFile(StringIO(pdb_string))

	# Use AMBER all-atom parameters.
	forcefield = ForceField("amber14-all.xml")
	modeller = Modeller(pdb.topology, pdb.positions)

	if add_hydrogens:
		try:
			modeller.addHydrogens(forcefield, pH=ph)
		except Exception as add_h_exc:
			try:
				modeller.addHydrogens(pH=ph)
			except Exception:
				# Forcefield-free hydrogenation still gives OpenMM a chance to add
				# the obvious residues without template matching on CYS/CYX.
				try:
					repaired_topology, repaired_positions = _prepare_with_pdbfixer(
						pdb_string, ph, None
					)
					modeller = Modeller(repaired_topology, repaired_positions)
				except Exception:
					raise add_h_exc

	system = _create_system_resolving_cys(forcefield, modeller.topology, NoCutoff, HBonds)

	restraint = CustomExternalForce("0.5*k*((x-x0)^2 + (y-y0)^2 + (z-z0)^2)")
	restraint.addGlobalParameter(
		"k", backbone_restraint_k * unit.kilojoule_per_mole / (unit.nanometer**2)
	)
	restraint.addPerParticleParameter("x0")
	restraint.addPerParticleParameter("y0")
	restraint.addPerParticleParameter("z0")

	backbone_atoms = {"N", "CA", "C", "O"}
	for atom, pos in zip(modeller.topology.atoms(), modeller.positions):
		if atom.name in backbone_atoms:
			xyz = pos.value_in_unit(unit.nanometer)
			restraint.addParticle(atom.index, [xyz.x, xyz.y, xyz.z])

	system.addForce(restraint)

	integrator = LangevinIntegrator(
		300.0 * unit.kelvin,
		1.0 / unit.picosecond,
		0.002 * unit.picoseconds,
	)

	try:
		platform = Platform.getPlatformByName("CPU")
	except Exception:
		platform = Platform.getPlatformByName("Reference")

	simulation = Simulation(modeller.topology, system, integrator, platform)
	simulation.context.setPositions(modeller.positions)
	simulation.minimizeEnergy(maxIterations=max_iterations)

	state = simulation.context.getState(getPositions=True)
	output = StringIO()
	PDBFile.writeFile(
		modeller.topology,
		state.getPositions(),
		output,
		keepIds=True,
	)
	return output.getvalue()

