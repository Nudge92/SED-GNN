"""Ligand descriptors and fingerprints (AGENTS.md section 6.1).

All of these are *computed* quantities, not measurements. The feature registry
records them with ``modality='ligand'`` and ``measured=False``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

LIGAND_DESCRIPTOR_NAMES: tuple[str, ...] = (
    "lig_n_heavy_atoms",
    "lig_mw",
    "lig_logp",
    "lig_tpsa",
    "lig_hbd",
    "lig_hba",
    "lig_rotatable_bonds",
    "lig_ring_count",
    "lig_aromatic_ring_count",
    "lig_formal_charge",
    "lig_fraction_csp3",
    "lig_n_rings_aliphatic",
)

ECFP4_BITS = 2048


def _generator(n_bits: int = ECFP4_BITS):
    # ECFP4 == Morgan radius 2
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)


def ligand_descriptors(mol: Chem.Mol) -> dict[str, float]:
    m = Chem.RemoveHs(mol)
    return {
        "lig_n_heavy_atoms": float(m.GetNumHeavyAtoms()),
        "lig_mw": float(Descriptors.MolWt(m)),
        "lig_logp": float(Crippen.MolLogP(m)),
        "lig_tpsa": float(rdMolDescriptors.CalcTPSA(m)),
        "lig_hbd": float(Lipinski.NumHDonors(m)),
        "lig_hba": float(Lipinski.NumHAcceptors(m)),
        "lig_rotatable_bonds": float(Lipinski.NumRotatableBonds(m)),
        "lig_ring_count": float(rdMolDescriptors.CalcNumRings(m)),
        "lig_aromatic_ring_count": float(rdMolDescriptors.CalcNumAromaticRings(m)),
        "lig_formal_charge": float(Chem.GetFormalCharge(m)),
        "lig_fraction_csp3": float(rdMolDescriptors.CalcFractionCSP3(m)),
        "lig_n_rings_aliphatic": float(rdMolDescriptors.CalcNumAliphaticRings(m)),
    }


def ecfp4(mol: Chem.Mol, n_bits: int = ECFP4_BITS) -> np.ndarray:
    m = Chem.RemoveHs(mol)
    fp = _generator(n_bits).GetFingerprint(m)
    arr = np.zeros(n_bits, dtype=np.uint8)
    for bit in fp.GetOnBits():
        arr[bit] = 1
    return arr


def mol_from_smiles(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"SMILES failed to parse: {smiles!r}")
    return mol


def ligand_feature_row(smiles: str, n_bits: int = ECFP4_BITS) -> tuple[dict[str, float], np.ndarray]:
    mol = mol_from_smiles(smiles)
    return ligand_descriptors(mol), ecfp4(mol, n_bits)


def automorphism_maps(mol: Chem.Mol, cap: int = 128) -> list[tuple[int, ...]]:
    """Heavy-atom self-matches, used for symmetry-aware ligand RMSD.

    Returns at most ``cap`` mappings. Capping is logged by the caller: a capped
    search gives an upper bound on RMSD, never a wrong-but-unmarked value.
    """
    m = Chem.RemoveHs(mol)
    matches = m.GetSubstructMatches(m, uniquify=False, useChirality=True, maxMatches=cap)
    if not matches:
        return [tuple(range(m.GetNumAtoms()))]
    return [tuple(x) for x in matches]
