"""Per-term force split on a five-particle synthetic system (Reference platform)."""
from pathlib import Path
import sys
import unittest

import numpy as np
import openmm
from openmm import unit
from openmm.app import Topology, element

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import term_forces  # noqa: E402

# Chain 0-1-2-3 plus 4 bonded to 1, so atom 1 is a branch point for an improper.
BONDS = ((0, 1), (1, 2), (2, 3), (1, 4))
POSITIONS = np.array([[0.00, 0.00, 0.00], [0.15, 0.02, 0.00], [0.21, 0.15, 0.03],
                      [0.36, 0.17, -0.02], [0.18, -0.12, 0.05]])


def synthetic():
    topology = Topology()
    residue = topology.addResidue('UNK', topology.addChain())
    atoms = [topology.addAtom(f'C{i}', element.carbon, residue) for i in range(5)]
    for a, b in BONDS:
        topology.addBond(atoms[a], atoms[b])
    system = openmm.System()
    for _ in atoms:
        system.addParticle(12.0)
    bonds = openmm.HarmonicBondForce()
    for a, b in BONDS:
        bonds.addBond(a, b, 0.153, 2.5e5)
    angles = openmm.HarmonicAngleForce()
    angles.addAngle(0, 1, 2, 1.91, 400.0)
    torsions = openmm.PeriodicTorsionForce()
    torsions.addTorsion(0, 1, 2, 3, 3, 0.0, 1.5)      # proper: bonded chain
    torsions.addTorsion(0, 4, 1, 2, 2, np.pi, 10.0)   # improper: 0-4 not bonded
    nonbonded = openmm.NonbondedForce()
    nonbonded.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    charges = (0.3, -0.2, 0.1, -0.4, 0.2)
    for q in charges:
        nonbonded.addParticle(q, 0.3, 0.5)
    nonbonded.createExceptionsFromBonds(BONDS, 1/1.2, 0.5)
    solvent = openmm.GBSAOBCForce()
    for q in charges:
        solvent.addParticle(q, 0.17, 0.72)
    for force in (bonds, angles, torsions, nonbonded, solvent):
        system.addForce(force)
    return system, topology


def total(system, positions):
    context = openmm.Context(system, openmm.VerletIntegrator(0.001),
                             openmm.Platform.getPlatformByName('Reference'))
    context.setPositions(positions * unit.nanometer)
    state = context.getState(forces=True, energy=True)
    return (state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer),
            state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))


class TermForceSplitTest(unittest.TestCase):
    def setUp(self):
        self.system, self.topology = synthetic()
        self.split, self.terms, self.counts = term_forces.split_system(self.system, self.topology, 'OBC')
        self.mobile = np.ones(5, dtype=bool)
        self.sampler = term_forces.TermForceSampler(self.split, self.terms, 'Reference', {}, self.mobile)

    def test_seven_terms_and_torsion_classification(self):
        self.assertEqual(self.terms, ['Bond', 'Angle', 'Proper torsion', 'Improper torsion',
                                      'Lennard-Jones', 'Coulomb', 'OBC solvation'])
        self.assertEqual(self.counts, dict(proper=1, improper=1))

    def test_terms_sum_to_total_force_and_energy(self):
        evaluation = self.sampler.evaluate(POSITIONS)
        forces, energy = total(self.system, POSITIONS)
        check = term_forces.split_discrepancy(evaluation, forces, self.mobile)
        self.assertLess(check['relative_rms'], 1e-10)
        self.assertAlmostEqual(sum(e for _, e in evaluation.values()), energy, places=8)
        for name in self.terms:  # every term contributes at this geometry
            self.assertGreater(term_forces.rms(evaluation[name][0], self.mobile), 0, name)

    def test_lennard_jones_and_coulomb_split_nonbonded(self):
        evaluation = self.sampler.evaluate(POSITIONS)
        only_nonbonded = openmm.System()
        for _ in range(5):
            only_nonbonded.addParticle(12.0)
        only_nonbonded.addForce(openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(
            [f for f in self.system.getForces() if isinstance(f, openmm.NonbondedForce)][0])))
        forces, energy = total(only_nonbonded, POSITIONS)
        summed = evaluation['Lennard-Jones'][0] + evaluation['Coulomb'][0]
        np.testing.assert_allclose(summed, forces, rtol=1e-10, atol=1e-8)
        self.assertAlmostEqual(evaluation['Lennard-Jones'][1] + evaluation['Coulomb'][1], energy, places=8)

    @unittest.skipUnless(term_forces.plotting_available(), 'matplotlib not installed')
    def test_plot_is_png(self):
        self.sampler.sample(0, POSITIONS)
        self.sampler.sample(10, POSITIONS + 0.001)
        png = term_forces.plot(self.sampler.samples, self.terms, [[0, 100.0], [10, 50.0]], 10.0, 'test.pdb', 10)
        self.assertTrue(png.startswith(b'\x89PNG'))


if __name__ == '__main__':
    unittest.main()
