"""Minimal, explicit PDB reading.

A hand-written parser is used instead of a library guesser so that altloc
handling, element assignment and water/cofactor policy are visible and testable
rather than implicit. Only fixed-column PDB ATOM/HETATM records are read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

WATER_RESNAMES = {"HOH", "DOD", "WAT", "TIP", "SOL"}
METAL_RESNAMES = {"ZN", "MG", "MN", "FE", "FE2", "CA", "NA", "K", "CU", "CO", "NI", "CD", "HG"}

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O",
    "HID": "H", "HIE": "H", "HIP": "H", "CYX": "C", "ASH": "D", "GLH": "E",
}

# Backbone donors/acceptors, plus the usual sidechain polar atoms.
DONOR_ATOMS = {
    ("*", "N"),
    ("ARG", "NE"), ("ARG", "NH1"), ("ARG", "NH2"),
    ("ASN", "ND2"), ("GLN", "NE2"),
    ("HIS", "ND1"), ("HIS", "NE2"),
    ("LYS", "NZ"), ("SER", "OG"), ("THR", "OG1"),
    ("TRP", "NE1"), ("TYR", "OH"), ("CYS", "SG"),
}
ACCEPTOR_ATOMS = {
    ("*", "O"), ("*", "OXT"),
    ("ASN", "OD1"), ("ASP", "OD1"), ("ASP", "OD2"),
    ("GLN", "OE1"), ("GLU", "OE1"), ("GLU", "OE2"),
    ("HIS", "ND1"), ("HIS", "NE2"),
    ("SER", "OG"), ("THR", "OG1"), ("TYR", "OH"),
    ("MET", "SD"), ("CYS", "SG"),
}
BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}


@dataclass
class PdbAtoms:
    coords: np.ndarray
    elements: np.ndarray
    atom_names: np.ndarray
    residue_names: np.ndarray
    residue_index: np.ndarray       # 0-based, contiguous per (chain, resseq, icode)
    residue_labels: list[str] = field(default_factory=list)
    chains: np.ndarray | None = None
    is_hetatm: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return int(self.coords.shape[0])

    @property
    def is_backbone(self) -> np.ndarray:
        return np.asarray([str(n).strip() in BACKBONE_ATOMS for n in self.atom_names], dtype=bool)

    @property
    def is_donor(self) -> np.ndarray:
        out = []
        for res, name in zip(self.residue_names, self.atom_names):
            nm = str(name).strip()
            out.append((("*", nm) in DONOR_ATOMS) or ((str(res).strip(), nm) in DONOR_ATOMS))
        return np.asarray(out, dtype=bool)

    @property
    def is_acceptor(self) -> np.ndarray:
        out = []
        for res, name in zip(self.residue_names, self.atom_names):
            nm = str(name).strip()
            out.append((("*", nm) in ACCEPTOR_ATOMS) or ((str(res).strip(), nm) in ACCEPTOR_ATOMS))
        return np.asarray(out, dtype=bool)


def _element_from_record(line: str, atom_name: str) -> str:
    raw = line[76:78].strip() if len(line) >= 78 else ""
    if raw:
        return raw.upper()
    # fall back to the atom name, which is unreliable for two-letter elements
    nm = atom_name.strip()
    if not nm:
        return "C"
    if nm[0].isdigit():
        nm = nm[1:]
    return nm[:1].upper()


def read_pdb_atoms(
    path: str | Path,
    *,
    keep_waters: bool = False,
    keep_hetatm: bool = True,
    altloc_policy: str = "first",
) -> PdbAtoms:
    """Read ATOM/HETATM records.

    ``altloc_policy='first'`` keeps the blank altloc plus the first lettered
    altloc seen for each atom slot, consistently across the whole file.
    """
    coords: list[list[float]] = []
    elements: list[str] = []
    names: list[str] = []
    resnames: list[str] = []
    chains: list[str] = []
    hets: list[bool] = []
    res_keys: list[tuple[str, int, str]] = []
    seen_altloc: dict[tuple[str, int, str, str], str] = {}
    notes: list[str] = []
    n_altloc_dropped = 0
    n_water_dropped = 0

    with open(path, "r", errors="replace") as fh:
        for line in fh:
            rec = line[:6]
            if rec not in ("ATOM  ", "HETATM"):
                continue
            is_het = rec == "HETATM"
            if is_het and not keep_hetatm:
                continue
            resname = line[17:20].strip().upper()
            if resname in WATER_RESNAMES and not keep_waters:
                n_water_dropped += 1
                continue
            altloc = line[16].strip()
            atom_name = line[12:16]
            chain = line[21].strip() or "A"
            try:
                resseq = int(line[22:26])
            except ValueError:
                continue
            icode = line[26].strip()
            slot = (chain, resseq, icode, atom_name.strip())
            if altloc:
                if altloc_policy == "first":
                    if slot in seen_altloc and seen_altloc[slot] != altloc:
                        n_altloc_dropped += 1
                        continue
                    seen_altloc[slot] = altloc
            try:
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            except ValueError:
                continue
            coords.append([x, y, z])
            elements.append(_element_from_record(line, atom_name))
            names.append(atom_name.strip())
            resnames.append(resname)
            chains.append(chain)
            hets.append(is_het)
            res_keys.append((chain, resseq, icode))

    if n_altloc_dropped:
        notes.append(f"altloc_dropped:{n_altloc_dropped}")
    if n_water_dropped:
        notes.append(f"waters_dropped:{n_water_dropped}")
    if not coords:
        raise ValueError(f"no ATOM/HETATM records read from {path}")

    order: dict[tuple[str, int, str], int] = {}
    res_index = []
    labels: list[str] = []
    for key in res_keys:
        if key not in order:
            order[key] = len(order)
            labels.append(f"{key[0]}:{key[1]}{key[2]}")
        res_index.append(order[key])

    return PdbAtoms(
        coords=np.asarray(coords, dtype=float),
        elements=np.asarray(elements, dtype="<U2"),
        atom_names=np.asarray(names, dtype="<U4"),
        residue_names=np.asarray(resnames, dtype="<U3"),
        residue_index=np.asarray(res_index, dtype=np.int32),
        residue_labels=labels,
        chains=np.asarray(chains, dtype="<U2"),
        is_hetatm=np.asarray(hets, dtype=bool),
        notes=notes,
    )


def sequence_from_pdb(path: str | Path) -> tuple[str, dict[str, str]]:
    """One-letter sequence per chain from CA records, plus the concatenation.

    Non-standard residues become 'X'; the count is not reported here because
    the caller logs the full sequence hash.
    """
    per_chain: dict[str, list[str]] = {}
    seen: set[tuple[str, int, str]] = set()
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            if line[:6] != "ATOM  ":
                continue
            if line[12:16].strip() != "CA":
                continue
            resname = line[17:20].strip().upper()
            chain = line[21].strip() or "A"
            try:
                resseq = int(line[22:26])
            except ValueError:
                continue
            icode = line[26].strip()
            key = (chain, resseq, icode)
            if key in seen:
                continue
            seen.add(key)
            per_chain.setdefault(chain, []).append(AA3_TO_1.get(resname, "X"))
    chains = {c: "".join(v) for c, v in sorted(per_chain.items())}
    return "".join(chains[c] for c in sorted(chains)), chains
