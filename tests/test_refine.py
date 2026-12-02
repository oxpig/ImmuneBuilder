import numpy as np
import pdbfixer
import pytest
from openmm import unit

# Run each test with OpenMM's default platform and with an explicit
# thread count, which selects the CPU platform via a separate code path.
N_THREADS = pytest.mark.parametrize("n_threads", [-1, 1], ids=["default", "threads"])


def load(pdb_file):
    fixer = pdbfixer.PDBFixer(str(pdb_file))
    fixer.findMissingResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    return fixer.topology, fixer.positions


@N_THREADS
def test_minimize_energy(refine, peptide_pdb, n_threads):
    topology, positions = load(peptide_pdb)

    simulation = refine.minimize_energy(topology, positions, n_threads=n_threads)

    positions = simulation.context.getState(getPositions=True).getPositions()
    assert refine.bond_check(simulation.topology, positions)


@N_THREADS
def test_strained_sidechain_bonds_fixer(refine, peptide_pdb, n_threads, monkeypatch, tmp_path):
    # The fixer writes a temporary file to the working directory.
    monkeypatch.chdir(tmp_path)

    topology, positions = load(peptide_pdb)
    simulation = refine.minimize_energy(topology, positions, n_threads=n_threads)
    topology = simulation.topology
    positions = simulation.context.getState(getPositions=True).getPositions()
    assert refine.strained_sidechain_bonds_check(topology, positions) == []

    # Stretch the CB-CG bond of the tryptophan by 1 Å.
    trp = next(r for r in topology.residues() if r.name == "TRP")
    cg = next(a for a in trp.atoms() if a.name == "CG")
    coordinates = np.array(positions.value_in_unit(unit.angstroms))
    coordinates[cg.index] += [1.0, 0.0, 0.0]
    positions = unit.Quantity(coordinates, unit.angstroms)

    strained = refine.strained_sidechain_bonds_check(topology, positions)
    assert trp in strained

    topology, positions = refine.strained_sidechain_bonds_fixer(
        strained, topology, positions, n_threads=n_threads
    )

    assert refine.strained_sidechain_bonds_check(topology, positions) == []
    assert not list(tmp_path.iterdir())


@N_THREADS
def test_refine(refine, peptide_pdb, n_threads, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    output_file = tmp_path / "refined.pdb"

    success = refine.refine(str(peptide_pdb), str(output_file), n_threads=n_threads)

    assert success
    topology, positions = load(output_file)
    assert refine.bond_check(topology, positions)
    assert refine.cis_check(topology, positions)


def test_refine_antibody(refine, antibody_pdb, monkeypatch, tmp_path):
    # An unrefined ABodyBuilder2 prediction, which needs more than one
    # round of minimisation.  An order of magnitude slower than the
    # peptide tests, so only run it with the default platform.
    monkeypatch.chdir(tmp_path)
    output_file = tmp_path / "refined.pdb"

    success = refine.refine(str(antibody_pdb), str(output_file))

    assert success
    topology, positions = load(output_file)
    assert refine.bond_check(topology, positions)
    assert refine.cis_check(topology, positions)
    assert refine.stereo_check(topology, positions)
    assert refine.clash_check(topology, positions)
