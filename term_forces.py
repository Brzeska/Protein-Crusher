#!/usr/bin/env python3
"""Per-term force diagnostics for the full-atom relaxation.

The minimization itself uses the unsplit ff14SB/GBn2 system. This module builds
a separate diagnostic copy in which each energy term has its own force group:

  Bond, Angle          HarmonicBondForce, HarmonicAngleForce
  Proper torsion       PeriodicTorsion terms whose four atoms form a bonded chain
  Improper torsion     all other PeriodicTorsion terms
  Lennard-Jones        NonbondedForce with charges zeroed (scaled 1-4 LJ included)
  Coulomb              NonbondedForce with epsilons zeroed (scaled 1-4 Coulomb included)
  GBn2 solvation       the implicit-solvent force: polar GB term plus the ACE
                       nonpolar surface-area term (OpenMM's gbn2.xml default)

At sampled minimizer iterations the copy is evaluated at the minimizer's exact
positions, one group at a time, in its own Context, so the minimization path is
unchanged. A term's force size is the RMS over all force components of the
mobile atoms, the same measure as the minimization tolerance. At a minimum only
the summed force goes to zero; individual terms can stay large and cancel.

Re-plot a finished run from its report:
    python term_forces.py relaxed.json [--output plot.png]
"""
import argparse
import io
import json
from pathlib import Path

import numpy as np
import openmm
from openmm import unit
import preparation_checks as checks

IMPLICIT_LABELS = {'gbn2': 'GBn2', 'gbn': 'GBn', 'obc2': 'OBC2', 'obc1': 'OBC1', 'hct': 'HCT'}
BASE_TERMS = ('Bond', 'Angle', 'Proper torsion', 'Improper torsion', 'Lennard-Jones', 'Coulomb')
X_AXIS = 'L-BFGS iterations completed (OpenMM reporter iteration index + 1; 0 = input structure)'
FORCE_MEASURE = 'RMS over force components of mobile atoms, kJ/mol/nm (same measure as the tolerance)'

# Categorical slots in fixed order (validated for adjacent-pair CVD separation); chart ink.
COLORS = ('#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647')
INK, INK_SECONDARY, GRID = '#191919', '#666666', '#e7e7e7'


def plotting_available():
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return False
    return True


def _clone(force):
    return openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(force))


def split_system(system, topology, implicit_label='Implicit solvent'):
    """Copy `system` with one force group per energy term.

    Returns (copy, terms, torsion_counts); terms[g] names force group g.
    """
    checks.require(system.getNumConstraints() == 0, 'Term split expects no constraints')
    split = openmm.System()
    for i in range(system.getNumParticles()):
        checks.require(not system.isVirtualSite(i), 'Term split does not support virtual sites')
        split.addParticle(system.getParticleMass(i))
    split.setDefaultPeriodicBoxVectors(*system.getDefaultPeriodicBoxVectors())
    bonded = {frozenset((a.index, b.index)) for a, b in topology.bonds()}
    solvation = f'{implicit_label} solvation'
    parts = {}
    counts = dict(proper=0, improper=0)

    def add(name, force):
        parts.setdefault(name, []).append(force)

    for force in system.getForces():
        if isinstance(force, openmm.HarmonicBondForce):
            add('Bond', _clone(force))
        elif isinstance(force, openmm.HarmonicAngleForce):
            add('Angle', _clone(force))
        elif isinstance(force, openmm.PeriodicTorsionForce):
            proper, improper = openmm.PeriodicTorsionForce(), openmm.PeriodicTorsionForce()
            for part in (proper, improper):
                part.setUsesPeriodicBoundaryConditions(force.usesPeriodicBoundaryConditions())
            for i in range(force.getNumTorsions()):
                a, b, c, d, periodicity, phase, k = force.getTorsionParameters(i)
                chain = all(frozenset(pair) in bonded for pair in ((a, b), (b, c), (c, d)))
                (proper if chain else improper).addTorsion(a, b, c, d, periodicity, phase, k)
                counts['proper' if chain else 'improper'] += 1
            add('Proper torsion', proper)
            add('Improper torsion', improper)
        elif isinstance(force, openmm.NonbondedForce):
            checks.require(force.getNumParticleParameterOffsets() == 0 and
                           force.getNumExceptionParameterOffsets() == 0,
                           'Term split does not support nonbonded parameter offsets')
            lj, coulomb = _clone(force), _clone(force)
            no_charge, no_epsilon = 0.0 * unit.elementary_charge, 0.0 * unit.kilojoule_per_mole
            for i in range(force.getNumParticles()):
                charge, sigma, epsilon = force.getParticleParameters(i)
                lj.setParticleParameters(i, no_charge, sigma, epsilon)
                coulomb.setParticleParameters(i, charge, sigma, no_epsilon)
            for i in range(force.getNumExceptions()):
                a, b, charge_product, sigma, epsilon = force.getExceptionParameters(i)
                lj.setExceptionParameters(i, a, b, 0.0 * unit.elementary_charge**2, sigma, epsilon)
                coulomb.setExceptionParameters(i, a, b, charge_product, sigma, no_epsilon)
            add('Lennard-Jones', lj)
            add('Coulomb', coulomb)
        elif isinstance(force, (openmm.CustomGBForce, openmm.GBSAOBCForce)):
            add(solvation, _clone(force))
        elif isinstance(force, openmm.CMMotionRemover):
            continue  # applies no force
        else:
            add(type(force).__name__, _clone(force))

    order = [n for n in (*BASE_TERMS, solvation) if n in parts]
    terms = order + [n for n in parts if n not in order]
    checks.require(len(terms) <= 32, 'More energy terms than OpenMM force groups')
    for group, name in enumerate(terms):
        for force in parts[name]:
            force.setForceGroup(group)
            split.addForce(force)
    return split, terms, counts


def rms(forces, mobile):
    return float(np.sqrt(np.mean(np.asarray(forces)[mobile]**2)))


class TermForceSampler:
    """Evaluates every term of a split system, in its own Context."""

    def __init__(self, split, terms, platform_name, properties, mobile):
        platform = openmm.Platform.getPlatformByName(platform_name)
        allowed = set(platform.getPropertyNames()) & {'Precision', 'DeviceIndex', 'Threads',
                                                      'DeterministicForces'}
        self.properties = {k: v for k, v in properties.items() if k in allowed}
        self.integrator = openmm.VerletIntegrator(0.001 * unit.picoseconds)
        self.context = openmm.Context(split, self.integrator, platform, self.properties)
        self.terms, self.mobile = list(terms), np.asarray(mobile, dtype=bool)
        self.samples = []

    def evaluate(self, positions_nm):
        """Return {term: (forces in kJ/mol/nm, energy in kJ/mol)} at the given positions."""
        self.context.setPositions(np.asarray(positions_nm) * unit.nanometer)
        result = {}
        for group, name in enumerate(self.terms):
            state = self.context.getState(forces=True, energy=True, groups={group})
            forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
            result[name] = (np.asarray(forces), state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        return result

    def sample(self, iteration, positions_nm):
        """Evaluate, record one sample at `iteration` (iterations completed), return the evaluation."""
        result = self.evaluate(positions_nm)
        self.samples.append(dict(
            iteration=int(iteration),
            rms_force_kj_mol_nm={n: rms(f, self.mobile) for n, (f, _) in result.items()},
            energy_kj_mol={n: float(e) for n, (_, e) in result.items()}))
        return result


def split_discrepancy(evaluation, total_forces, mobile):
    """RMS of (sum of term forces - total force), absolute and relative to the total's RMS."""
    summed = sum(f for f, _ in evaluation.values())
    absolute = rms(summed - np.asarray(total_forces), mobile)
    reference = rms(total_forces, mobile)
    return dict(absolute_rms_kj_mol_nm=absolute,
                relative_rms=absolute / reference if reference > 0 else float('nan'))


def _spread(values, gap):
    """Shift sorted label positions apart by at least `gap`, keeping their mean."""
    order = np.argsort(values)
    placed = np.array(values, dtype=float)[order]
    for _ in range(200):
        moved = False
        for i in range(1, len(placed)):
            overlap = gap - (placed[i] - placed[i-1])
            if overlap > 1e-12:
                placed[i-1] -= overlap / 2
                placed[i] += overlap / 2
                moved = True
        if not moved:
            break
    out = np.empty_like(placed)
    out[order] = placed
    return out


def plot(samples, terms, total_trace, tolerance, title, every):
    """Return PNG bytes: RMS force of each term and of the total against iterations."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 5.6), dpi=150)
    fig.subplots_adjust(left=0.1, right=0.8, top=0.86, bottom=0.25)
    x = np.array([s['iteration'] for s in samples], dtype=float)
    ends = []
    for slot, name in enumerate(terms):
        y = np.array([s['rms_force_kj_mol_nm'][name] for s in samples], dtype=float)
        y[~(y > 0)] = np.nan  # log axis: a term with no force at a sample has no point
        color = COLORS[slot % len(COLORS)]
        label = name if np.isfinite(y).any() else f'{name} (zero)'
        ax.plot(x, y, color=color, linewidth=2, label=label, solid_capstyle='round')
        finite = np.flatnonzero(np.isfinite(y))
        if finite.size:
            ends.append((name, color, x[finite[-1]], y[finite[-1]]))
    if total_trace:
        tx, ty = np.array(total_trace, dtype=float).T
        ty[~(ty > 0)] = np.nan
        ax.plot(tx, ty, color=INK, linewidth=1.5, linestyle=(0, (5, 3)), label='Total (net force)')
    ax.axhline(tolerance, color=INK_SECONDARY, linewidth=1, linestyle=':',
               label=f'Tolerance ({tolerance:g})')
    ax.set_yscale('log')
    ax.set_xlim(left=0)
    ax.set_xlabel('L-BFGS iterations completed', color=INK_SECONDARY, fontsize=9)
    ax.set_ylabel(r'RMS force (kJ mol$^{-1}$ nm$^{-1}$)', color=INK_SECONDARY, fontsize=9)
    ax.grid(True, axis='y', which='major', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(INK_SECONDARY)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    fig.text(0.1, 0.94, f'Per-term forces during full-atom minimization: {title}',
             fontsize=11, color=INK, ha='left')
    fig.text(0.1, 0.905, f'RMS over force components of mobile atoms; terms sampled every '
             f'{every} iterations', fontsize=8.5, color=INK_SECONDARY, ha='left')

    # Direct labels at line ends, spread apart on the log axis; a leader ties each to its line.
    if ends:
        low, high = np.log10(ax.get_ylim())
        logs = _spread([np.log10(e[3]) for e in ends], 0.05 * (high - low))
        right = ax.get_xlim()[1]
        for (name, color, xe, ye), ly in zip(ends, logs):
            ax.annotate(name, xy=(xe, ye), xytext=(right, 10**ly), textcoords='data',
                        xycoords='data', annotation_clip=False, fontsize=8, color=INK,
                        va='center', ha='left',
                        arrowprops=dict(arrowstyle='-', color=color, linewidth=0.8,
                                        shrinkA=0, shrinkB=2))
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower left', bbox_to_anchor=(0.1, 0.015), ncol=4,
               frameon=False, fontsize=8, labelcolor=INK, handlelength=2.4)
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', facecolor='white')
    plt.close(fig)
    return buffer.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('report', type=Path, help='JSON report written by relax_full_structure_generic.py')
    p.add_argument('--output', type=Path, help='Default: REPORT_STEM_term_forces.png')
    args = p.parse_args()
    report = json.loads(args.report.read_text())
    data = report.get('term_forces')
    checks.require(bool(data) and data.get('samples'), 'Report has no per-term force samples')
    output = (args.output or args.report.with_name(args.report.stem + '_term_forces.png')).resolve()
    png = plot(data['samples'], data['terms'], data.get('total_trace', []),
               float(report['settings']['tolerance']), Path(report['output']).name, data['every'])
    checks.write_outputs({output: png})
    print(f'Saved {output}')


if __name__ == '__main__':
    main()
