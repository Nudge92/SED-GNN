"""Synthetic fixture generator.

Everything this module writes is artificial. It exists to exercise the code
paths that real MD and real MM-PBSA output would exercise: multiple replicas,
periodic wrapping, per-frame energies for some systems and replica-level means
only for others, missing modalities, censored affinities, and protein families
that make a cold-protein split meaningful.

Hard rules (AGENTS.md sections 0 and 9):

* every row carries ``is_synthetic = True``;
* fixtures live under ``data/fixtures/<name>/`` and never under ``data/raw``
  or ``data/processed``;
* a ``SYNTHETIC_DATA_DO_NOT_USE_AS_EVIDENCE.txt`` marker is written beside them;
* the label-generating formula is recorded in ``generator.json`` so that any
  model score on fixtures is understood as a plumbing check, not a result.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

from ..common.hashing import sequence_hash, sha256_array, topology_hash
from ..common.io import ensure_dir, safe_name, write_json, write_npz, write_parquet, write_text
from . import schema

SYNTHETIC_SOURCE = "synthetic_fixture"
SYNTHETIC_VERSION = "v1"
MARKER_FILENAME = "SYNTHETIC_DATA_DO_NOT_USE_AS_EVIDENCE.txt"

# Ligands chosen so that some share a Bemis-Murcko scaffold (benzene ring) and
# some do not, which gives the cold-ligand split something to separate.
LIGAND_SMILES: tuple[str, ...] = (
    "c1ccccc1C(=O)NC",
    "c1ccccc1C(=O)NCC",
    "c1ccccc1S(=O)(=O)N",
    "C1CCNCC1",
    "C1CCOC1C(=O)O",
    "CC(=O)Nc1ccc(O)cc1",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "c1ccc2[nH]ccc2c1",
    "OCC1OC(O)C(O)C1O",
    "CN1CCN(CC1)c1ccccc1",
    "CCOc1ccc(cc1)C(=O)N",
    "Clc1ccc(cc1)C(=O)NO",
    "CC1=CC(=O)Oc2ccccc21",
    "NC(=O)c1cccnc1",
    "COc1ccc2nc(N)sc2c1",
    "C1CC2CCC1C2C(=O)O",
    "OC(=O)CCc1ccccc1",
    "CN(C)CCOC(=O)c1ccccc1",
    "Fc1ccc(cc1)C1CCNCC1",
    "O=C1NCCc2ccccc21",
    "CC(N)Cc1ccc(O)cc1",
    "c1ccc(cc1)c1nnc(o1)N",
    "OCC(O)COc1ccccc1",
    "CCN1CCN(CC1)C(=O)c1ccco1",
)

# Three "families"; members differ by point mutations so that a 30% identity
# clustering groups within a family and separates across families.
PROTEIN_FAMILIES: dict[str, str] = {
    "FAMA": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS",
    "FAMB": "GSHMQVWKDVLTGEENYIKPRCALSTFWGHDQNVEAMKLYRTGPVSDWLFNACKIEHRQTPLMVGYASDEIK",
    "FAMC": "PLVTIKIGGQLKEALLDTGADDTVLEEMNLPGRWKPKMIGGIGGFIKVRQYDQIPVEICGHKAIGTVLVGPT",
}

AA3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN",
    "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS",
    "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP",
    "Y": "TYR", "V": "VAL",
}
# Crude but explicit: which residues can donate / accept through the sidechain
# pseudo-atom. Synthetic, and labelled as such.
SIDECHAIN_DONOR = set("RKNQHWSTY")
SIDECHAIN_ACCEPTOR = set("DENQHSTY")


@dataclass
class FixtureSpec:
    n_systems: int = 12
    n_replicas: int = 2
    n_frames: int = 12
    n_pocket_residues: int = 10
    dt_ps: float = 10.0
    box_angstrom: float = 40.0
    seed: int = 20261129
    #: fraction of systems with no trajectory at all (static-only)
    frac_no_md: float = 0.25
    #: fraction of MD systems whose energies are replica means only
    frac_energy_mean_only: float = 0.25
    #: fraction of MD systems with no energies at all
    frac_no_energy: float = 0.17
    #: fraction of measurements that are censored (relation '>')
    frac_censored: float = 0.1
    #: wrap coordinates into the periodic box for this fraction of frames
    frac_wrapped_frames: float = 0.3


LABEL_FORMULA = {
    "description": (
        "Synthetic pKd label. Deterministic smooth function of ligand size, "
        "static contact count, dynamic contact occupancy and mean total energy, "
        "plus Gaussian noise. Chosen only so that a working pipeline can show a "
        "non-degenerate fit; the coefficients carry no physical meaning."
    ),
    "terms": {
        "intercept": 4.0,
        "per_heavy_atom": 0.09,
        "per_static_contact": 0.012,
        "per_dynamic_occupancy_mean": 1.6,
        "per_total_energy_mean": -0.045,
        "noise_sigma": 0.25,
    },
}


def _ligand_mol(smiles: str, rng: np.random.Generator) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"fixture SMILES failed to parse: {smiles}")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(rng.integers(1, 2**31 - 1))
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise RuntimeError(f"fixture embedding failed for {smiles}")
    AllChem.MMFFOptimizeMolecule(mol, maxIters=400)
    return mol


def _pocket_atoms(
    ligand_xyz: np.ndarray,
    sequence: str,
    n_res: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Build a shell of pseudo-residues around the ligand.

    Returns element symbols, coordinates, residue indices/names, atom names and
    donor/acceptor flags. Geometry is not physical; it only has to produce a
    range of contact counts and H-bond geometries.
    """
    centroid = ligand_xyz.mean(axis=0)
    start = int(rng.integers(0, max(1, len(sequence) - n_res)))
    res_letters = sequence[start : start + n_res]

    elements: list[str] = []
    names: list[str] = []
    coords: list[np.ndarray] = []
    res_idx: list[int] = []
    res_names: list[str] = []
    donor: list[bool] = []
    acceptor: list[bool] = []
    backbone: list[bool] = []

    for i, letter in enumerate(res_letters):
        radius = float(rng.uniform(4.2, 9.5))
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        ca = centroid + radius * direction

        def offset(scale: float) -> np.ndarray:
            v = rng.normal(size=3)
            return ca + scale * v / np.linalg.norm(v)

        atoms = [
            ("N", "N", offset(1.46), letter != "P", False, True),
            ("CA", "C", ca, False, False, True),
            ("C", "C", offset(1.52), False, False, True),
            ("O", "O", offset(2.40), False, True, True),
        ]
        if letter != "P":
            # backbone amide hydrogen, so the D-H-A angle criterion is exercised
            n_pos = atoms[0][2]
            hv = (n_pos - ca)
            hv = hv / np.linalg.norm(hv)
            atoms.append(("H", "H", n_pos + 1.01 * hv, False, False, True))
        if letter != "G":
            atoms.append(
                (
                    "CB",
                    "C",
                    offset(1.53),
                    letter in SIDECHAIN_DONOR,
                    letter in SIDECHAIN_ACCEPTOR,
                    False,
                )
            )
        for name, elem, xyz, is_don, is_acc, is_bb in atoms:
            names.append(name)
            elements.append(elem)
            coords.append(np.asarray(xyz, dtype=float))
            res_idx.append(i)
            res_names.append(AA3[letter])
            donor.append(bool(is_don))
            acceptor.append(bool(is_acc))
            backbone.append(bool(is_bb))

    return {
        "elements": np.array(elements, dtype="<U2"),
        "atom_names": np.array(names, dtype="<U4"),
        "coords": np.vstack(coords),
        "residue_index": np.array(res_idx, dtype=np.int32),
        "residue_name": np.array(res_names, dtype="<U3"),
        "is_donor": np.array(donor, dtype=bool),
        "is_acceptor": np.array(acceptor, dtype=bool),
        "is_backbone": np.array(backbone, dtype=bool),
        "sequence": res_letters,
    }


def _ligand_arrays(mol: Chem.Mol) -> dict[str, Any]:
    conf = mol.GetConformer()
    xyz = np.array(conf.GetPositions(), dtype=float)
    elements = np.array([a.GetSymbol() for a in mol.GetAtoms()], dtype="<U2")
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    bond_orders = [float(b.GetBondTypeAsDouble()) for b in mol.GetBonds()]
    aromatic = np.array([a.GetIsAromatic() for a in mol.GetAtoms()], dtype=bool)
    formal_charge = np.array([a.GetFormalCharge() for a in mol.GetAtoms()], dtype=np.int32)
    # Gasteiger charges are a computed quantity; the fixture records the method
    # explicitly so feature code can refuse to use unverified charges.
    AllChem.ComputeGasteigerCharges(mol)
    charges = np.array(
        [float(a.GetDoubleProp("_GasteigerCharge")) for a in mol.GetAtoms()], dtype=float
    )
    charges = np.nan_to_num(charges, nan=0.0, posinf=0.0, neginf=0.0)
    donor, acceptor = [], []
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        n_h = atom.GetTotalNumHs(includeNeighbors=True)
        donor.append(sym in ("N", "O") and n_h > 0)
        acceptor.append(sym in ("N", "O", "F"))
    return {
        "elements": elements,
        "coords": xyz,
        "bond_index": np.array(bonds, dtype=np.int32).reshape(-1, 2),
        "bond_order": np.array(bond_orders, dtype=float),
        "is_aromatic": aromatic,
        "formal_charge": formal_charge,
        "partial_charge": charges,
        "is_donor": np.array(donor, dtype=bool),
        "is_acceptor": np.array(acceptor, dtype=bool),
    }


def _write_pdb(path: Path, pocket: dict[str, Any]) -> None:
    lines = ["REMARK   SYNTHETIC FIXTURE - NOT AN EXPERIMENTAL STRUCTURE"]
    serial = 1
    for i in range(len(pocket["elements"])):
        x, y, z = pocket["coords"][i]
        lines.append(
            "ATOM  {serial:5d} {name:<4s}{res:>3s} A{resid:4d}    "
            "{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2s}".format(
                serial=serial,
                name=str(pocket["atom_names"][i])[:4],
                res=str(pocket["residue_name"][i]),
                resid=int(pocket["residue_index"][i]) + 1,
                x=x,
                y=y,
                z=z,
                elem=str(pocket["elements"][i]),
            )
        )
        serial += 1
    lines.append("END")
    write_text("\n".join(lines) + "\n", path)


def _wrap(coords: np.ndarray, box: float) -> np.ndarray:
    """Wrap into [0, box) exactly as an MD engine writing a wrapped frame does."""
    return np.mod(coords, box)


def generate_fixture(out_dir: str | Path, spec: FixtureSpec | None = None) -> dict[str, Any]:
    """Write a complete synthetic dataset and return a summary dict."""
    spec = spec or FixtureSpec()
    out = ensure_dir(out_dir)
    ensure_dir(out / "structures")
    ensure_dir(out / "topology")
    ensure_dir(out / "traj")
    rng = np.random.default_rng(spec.seed)

    systems: list[dict[str, Any]] = []
    affinity: list[dict[str, Any]] = []
    trajectories: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    energies: list[dict[str, Any]] = []

    family_names = list(PROTEIN_FAMILIES)
    n_no_md = int(round(spec.frac_no_md * spec.n_systems))
    md_flags = np.array([False] * n_no_md + [True] * (spec.n_systems - n_no_md))
    rng.shuffle(md_flags)

    md_indices = [i for i, f in enumerate(md_flags) if f]
    n_mean_only = int(round(spec.frac_energy_mean_only * len(md_indices)))
    n_no_energy = int(round(spec.frac_no_energy * len(md_indices)))
    energy_mode = (
        ["mean_only"] * n_mean_only
        + ["none"] * n_no_energy
        + ["frame"] * (len(md_indices) - n_mean_only - n_no_energy)
    )
    energy_mode = [energy_mode[k] for k in rng.permutation(len(energy_mode))]
    energy_mode_by_index = dict(zip(md_indices, energy_mode))

    for i in range(spec.n_systems):
        family = family_names[i % len(family_names)]
        full_seq = PROTEIN_FAMILIES[family]
        # point mutations within the family so members are similar but not equal
        seq_list = list(full_seq)
        for _ in range(int(rng.integers(0, 6))):
            pos = int(rng.integers(0, len(seq_list)))
            seq_list[pos] = list(AA3)[int(rng.integers(0, 20))]
        family_seq = "".join(seq_list)

        smiles = LIGAND_SMILES[i % len(LIGAND_SMILES)]
        mol = _ligand_mol(smiles, rng)
        lig = _ligand_arrays(mol)
        pocket = _pocket_atoms(lig["coords"], family_seq, spec.n_pocket_residues, rng)

        system_id = f"SYN{i:03d}_{family}"
        canonical_smiles = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)
        inchikey = Chem.MolToInchiKey(Chem.RemoveHs(mol))

        prot_path = out / "structures" / f"{system_id}_protein.pdb"
        lig_path = out / "structures" / f"{system_id}_ligand.sdf"
        _write_pdb(prot_path, pocket)
        writer = Chem.SDWriter(str(lig_path))
        writer.write(mol)
        writer.close()

        topo_path = out / "topology" / f"{system_id}.npz"
        n_prot = len(pocket["elements"])
        n_lig = len(lig["elements"])
        all_elements = np.concatenate([pocket["elements"], lig["elements"]])
        all_bonds = [
            (int(a) + n_prot, int(b) + n_prot) for a, b in lig["bond_index"]
        ]
        # pseudo-bonds within each residue so protein covalent edges exist
        for r in np.unique(pocket["residue_index"]):
            idx = np.where(pocket["residue_index"] == r)[0]
            for a, b in zip(idx[:-1], idx[1:]):
                all_bonds.append((int(a), int(b)))
        topo_sha = topology_hash(all_elements.tolist(), all_bonds)

        write_npz(
            topo_path,
            protein_elements=pocket["elements"],
            protein_atom_names=pocket["atom_names"],
            protein_residue_index=pocket["residue_index"],
            protein_residue_name=pocket["residue_name"],
            protein_is_donor=pocket["is_donor"],
            protein_is_acceptor=pocket["is_acceptor"],
            protein_is_backbone=pocket["is_backbone"],
            protein_coords=pocket["coords"],
            ligand_elements=lig["elements"],
            ligand_coords=lig["coords"],
            ligand_bond_index=lig["bond_index"],
            ligand_bond_order=lig["bond_order"],
            ligand_is_aromatic=lig["is_aromatic"],
            ligand_formal_charge=lig["formal_charge"],
            ligand_partial_charge=lig["partial_charge"],
            ligand_is_donor=lig["is_donor"],
            ligand_is_acceptor=lig["is_acceptor"],
            all_bond_index=np.array(all_bonds, dtype=np.int32).reshape(-1, 2),
            n_protein_atoms=np.array([n_prot], dtype=np.int32),
            n_ligand_atoms=np.array([n_lig], dtype=np.int32),
        )

        heavy = int(Chem.RemoveHs(mol).GetNumAtoms())
        static_contacts = _count_contacts(pocket["coords"], lig["coords"], 4.5)

        systems.append(
            {
                "system_id": system_id,
                "source": SYNTHETIC_SOURCE,
                "source_version": SYNTHETIC_VERSION,
                "pdb_id": None,
                "assembly_id": "1",
                "protein_chains": "A",
                "protein_seq_sha256": sequence_hash(pocket["sequence"]),
                "protein_n_residues": spec.n_pocket_residues,
                "ligand_comp_id": f"L{i:02d}",
                "ligand_instance": "A:1",
                "ligand_smiles": canonical_smiles,
                "ligand_inchikey": inchikey,
                "ligand_n_heavy_atoms": heavy,
                "topology_sha256": topo_sha,
                "structure_protein_path": str(prot_path.relative_to(out)),
                "structure_pocket_path": str(prot_path.relative_to(out)),
                "structure_ligand_path": str(lig_path.relative_to(out)),
                "release_year": None,
                "resolution_angstrom": None,
                "provenance": "sedgnn.data.synthetic.generate_fixture",
                "quality_flags": "synthetic;protein_is_pocket_only;charges=gasteiger_verified_method",
                "is_synthetic": True,
                # not part of the schema; kept in a side table below
                "_family": family,
                "_sequence": pocket["sequence"],
                "_full_sequence": family_seq,
                "_static_contacts": static_contacts,
                "_topology_path": str(topo_path.relative_to(out)),
            }
        )

        occupancy_mean = np.nan
        total_energy_mean = np.nan

        if md_flags[i]:
            mode = energy_mode_by_index[i]
            occ_list = []
            tot_list = []
            for r in range(spec.n_replicas):
                replica_id = f"R{r + 1}"
                tid = schema.traj_id(SYNTHETIC_SOURCE, system_id, replica_id)
                coords, boxes, times, wrapped = _simulate(
                    pocket["coords"], lig["coords"], spec, rng
                )
                traj_file = out / "traj" / f"{safe_name(tid)}.npz"
                write_npz(
                    traj_file,
                    coords=coords.astype(np.float32),
                    box=boxes.astype(np.float32),
                    time_ps=times.astype(np.float64),
                    wrapped=wrapped,
                    n_protein_atoms=np.array([n_prot], dtype=np.int32),
                    n_ligand_atoms=np.array([n_lig], dtype=np.int32),
                )
                trajectories.append(
                    {
                        "traj_id": tid,
                        "system_id": system_id,
                        "source": SYNTHETIC_SOURCE,
                        "source_version": SYNTHETIC_VERSION,
                        "replica_id": replica_id,
                        "n_frames": spec.n_frames,
                        "dt_ps": spec.dt_ps,
                        "stride": 1,
                        "equilibration_ps": 0.0,
                        "frame_selection": "all_generated_frames",
                        "atom_map_sha256": sha256_array(all_elements),
                        "topology_sha256": topo_sha,
                        "path": str(traj_file.relative_to(out)),
                        "is_synthetic": True,
                    }
                )
                per_frame_occ = []
                for f_idx in range(spec.n_frames):
                    uid = schema.frame_uid(SYNTHETIC_SOURCE, system_id, tid, replica_id, f_idx)
                    frames.append(
                        {
                            "frame_uid": uid,
                            "traj_id": tid,
                            "system_id": system_id,
                            "source": SYNTHETIC_SOURCE,
                            "replica_id": replica_id,
                            "frame_index": f_idx,
                            "time_ps": float(times[f_idx]),
                            "is_synthetic": True,
                        }
                    )
                    # unwrapped coordinates for the label-generating quantity
                    unwrapped = _unwrap_reference(coords[f_idx], boxes[f_idx], pocket["coords"].shape[0])
                    nc = _count_contacts(unwrapped[:n_prot], unwrapped[n_prot:], 4.5)
                    per_frame_occ.append(nc)

                occ_norm = float(np.mean(per_frame_occ)) / max(1.0, float(n_lig))
                occ_list.append(occ_norm)

                if mode != "none":
                    e_vdw = -0.30 * np.asarray(per_frame_occ, dtype=float) + rng.normal(
                        0, 0.8, spec.n_frames
                    )
                    e_elec = -0.08 * np.asarray(per_frame_occ, dtype=float) + rng.normal(
                        0, 1.5, spec.n_frames
                    )
                    g_polar = -0.55 * e_elec + rng.normal(0, 0.6, spec.n_frames)
                    g_nonpolar = -0.02 * np.asarray(per_frame_occ, dtype=float) + rng.normal(
                        0, 0.1, spec.n_frames
                    )
                    total = e_vdw + e_elec + g_polar + g_nonpolar
                    tot_list.append(float(np.mean(total)))
                    if mode == "frame":
                        for f_idx in range(spec.n_frames):
                            energies.append(
                                {
                                    "frame_uid": schema.frame_uid(
                                        SYNTHETIC_SOURCE, system_id, tid, replica_id, f_idx
                                    ),
                                    "traj_id": tid,
                                    "system_id": system_id,
                                    "source": SYNTHETIC_SOURCE,
                                    "replica_id": replica_id,
                                    "frame_index": f_idx,
                                    "level": "frame",
                                    "e_vdw": float(e_vdw[f_idx]),
                                    "e_elec": float(e_elec[f_idx]),
                                    "g_polar": float(g_polar[f_idx]),
                                    "g_nonpolar": float(g_nonpolar[f_idx]),
                                    "total_score": float(total[f_idx]),
                                    "protocol": "synthetic_frame_energies",
                                    "units_raw": "kcal/mol",
                                    "total_includes_entropy": False,
                                    "is_synthetic": True,
                                }
                            )
                    else:
                        energies.append(
                            {
                                "frame_uid": None,
                                "traj_id": tid,
                                "system_id": system_id,
                                "source": SYNTHETIC_SOURCE,
                                "replica_id": replica_id,
                                "frame_index": None,
                                "level": "replica",
                                "e_vdw": float(np.mean(e_vdw)),
                                "e_elec": float(np.mean(e_elec)),
                                "g_polar": float(np.mean(g_polar)),
                                "g_nonpolar": float(np.mean(g_nonpolar)),
                                "total_score": float(np.mean(total)),
                                "protocol": "synthetic_replica_mean_only",
                                "units_raw": "kcal/mol",
                                "total_includes_entropy": False,
                                "is_synthetic": True,
                            }
                        )
            occupancy_mean = float(np.mean(occ_list)) if occ_list else np.nan
            total_energy_mean = float(np.mean(tot_list)) if tot_list else np.nan

        terms = LABEL_FORMULA["terms"]
        value = (
            terms["intercept"]
            + terms["per_heavy_atom"] * heavy
            + terms["per_static_contact"] * static_contacts
            + terms["per_dynamic_occupancy_mean"] * (0.0 if np.isnan(occupancy_mean) else occupancy_mean)
            + terms["per_total_energy_mean"] * (0.0 if np.isnan(total_energy_mean) else total_energy_mean)
            + float(rng.normal(0, terms["noise_sigma"]))
        )
        endpoint = ("pKd", "pKi", "pIC50")[i % 3] if i % 4 == 3 else "pKd"
        censored = bool(rng.random() < spec.frac_censored)
        affinity.append(
            {
                "assay_id": f"SYNASSAY{i:04d}",
                "system_id": system_id,
                "endpoint": endpoint,
                "value": float(value),
                "unit": f"-log10(M) [{endpoint}]",
                # the fixture's value IS a p-value, so the relation is in p space
                "relation": ">" if censored else "=",
                "relation_space": "p_value",
                "raw_measurement": f"synthetic p{endpoint[1:]}{'>' if censored else '='}{value:.3f}",
                "value_molar": float(10.0 ** (-value)),
                "assay_type": "synthetic",
                "temperature_k": 298.15,
                "temperature_assumed": True,
                "ph": 7.4,
                "source": SYNTHETIC_SOURCE,
                "record_id": f"SYN-{i:04d}",
                "citation": "none (synthetic)",
                "n_replicates": 1,
                "dispersion": None,
                "is_synthetic": True,
            }
        )
        # a second measurement on some systems: must not inflate sample counts
        if i % 5 == 0:
            affinity.append(
                {
                    **affinity[-1],
                    "assay_id": f"SYNASSAY{i:04d}B",
                    "value": float(value + rng.normal(0, 0.15)),
                    "relation": "=",
                    "record_id": f"SYN-{i:04d}-B",
                }
            )

    systems_df = pd.DataFrame(systems)
    side = systems_df[
        ["system_id", "_family", "_sequence", "_full_sequence", "_static_contacts", "_topology_path"]
    ].rename(columns=lambda c: c.lstrip("_"))
    side["chain_sequences"] = [
        __import__("json").dumps({"A": s}) for s in side["sequence"].astype(str)
    ]
    systems_df = systems_df[[c for c in systems_df.columns if not c.startswith("_")]]

    tables = {
        "systems": schema.conform(systems_df, "systems"),
        "affinity": schema.conform(pd.DataFrame(affinity), "affinity"),
        "trajectories": schema.conform(
            pd.DataFrame(trajectories) if trajectories else schema.empty_table("trajectories"),
            "trajectories",
        ),
        "frames": schema.conform(
            pd.DataFrame(frames) if frames else schema.empty_table("frames"), "frames"
        ),
        "frame_energies": schema.conform(
            pd.DataFrame(energies) if energies else schema.empty_table("frame_energies"),
            "frame_energies",
        ),
    }
    schema.validate_all(tables)

    for name, df in tables.items():
        write_parquet(df, out / f"{name}.parquet")
    write_parquet(side, out / "systems_side.parquet")

    write_text(
        "This directory contains SYNTHETIC data generated by\n"
        "sedgnn.data.synthetic.generate_fixture.\n\n"
        "It is not experimental. Coordinates are not physical structures,\n"
        "energies are not MM-PBSA results, and the affinity labels come from a\n"
        "closed-form formula recorded in generator.json.\n\n"
        "Any metric computed on these rows is a plumbing check only and must\n"
        "never be reported as a scientific result (AGENTS.md sections 0, 8, 9).\n",
        out / MARKER_FILENAME,
    )
    summary = {
        "spec": spec.__dict__,
        "label_formula": LABEL_FORMULA,
        "counts": {name: int(len(df)) for name, df in tables.items()},
        "n_systems_with_md": int(md_flags.sum()),
        "energy_modes": {
            mode: int(sum(1 for v in energy_mode_by_index.values() if v == mode))
            for mode in ("frame", "mean_only", "none")
        },
        "is_synthetic": True,
    }
    write_json(summary, out / "generator.json")
    return summary


def _count_contacts(prot: np.ndarray, lig: np.ndarray, cutoff: float) -> int:
    d = np.linalg.norm(prot[:, None, :] - lig[None, :, :], axis=-1)
    return int((d <= cutoff).sum())


def _unwrap_reference(coords: np.ndarray, box: np.ndarray, n_prot: int) -> np.ndarray:
    """Minimum-image unwrap relative to the protein centroid."""
    ref = coords[:n_prot].mean(axis=0)
    delta = coords - ref
    delta -= box * np.round(delta / box)
    return ref + delta


def _simulate(
    prot0: np.ndarray, lig0: np.ndarray, spec: FixtureSpec, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fake a bound-state trajectory with per-residue flexibility and drift."""
    n_prot, n_lig = prot0.shape[0], lig0.shape[0]
    box = np.full(3, spec.box_angstrom)
    coords = np.zeros((spec.n_frames, n_prot + n_lig, 3), dtype=float)
    # heterogeneous amplitudes so RMSF has structure
    amp_prot = rng.uniform(0.05, 0.55, size=n_prot)[:, None]
    drift_axis = rng.normal(size=3)
    drift_axis /= np.linalg.norm(drift_axis)
    drift_rate = float(rng.uniform(0.0, 0.05))

    for f in range(spec.n_frames):
        prot = prot0 + amp_prot * rng.normal(size=(n_prot, 3))
        lig = (
            lig0
            + 0.25 * rng.normal(size=(n_lig, 3))
            + drift_rate * f * drift_axis
        )
        coords[f, :n_prot] = prot
        coords[f, n_prot:] = lig

    times = np.arange(spec.n_frames, dtype=float) * spec.dt_ps
    boxes = np.tile(box, (spec.n_frames, 1))
    wrapped = rng.random(spec.n_frames) < spec.frac_wrapped_frames
    for f in np.where(wrapped)[0]:
        coords[f] = _wrap(coords[f], spec.box_angstrom)
    return coords, boxes, times, wrapped
