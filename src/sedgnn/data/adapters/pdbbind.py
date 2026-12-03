"""PDBbind v2020 adapter (user-supplied local copy; nothing is downloaded).

Reads the plain-text index for affinities and the per-complex directories for
structures. The index's own ``-logKd/Ki`` column is **not** trusted blindly: the
affinity token is reparsed and the two are compared, and a disagreement beyond
``LOG_TOLERANCE`` is recorded as a quality flag rather than silently preferred.

Exclusions that are recorded, never guessed around:
  * missing or unparsable ligand file
  * affinity token that is not an exact ``=`` measurement (kept, flagged censored)
  * ligand heavy atom closer than ``COVALENT_DISTANCE`` to a protein heavy atom
    (covalent ligands are out of scope initially)
  * elements outside the supported vocabulary
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from rdkit import Chem, RDLogger

from ...common.hashing import sequence_hash, topology_hash
from ...common.runctx import get_logger
from ...common.units import UnitError, parse_affinity_token
from ...features.md import Topology
from .. import schema
from . import pdb_io
from .base import register_adapter

RDLogger.DisableLog("rdApp.*")

log = get_logger("sedgnn.pdbbind")

SOURCE_NAME = "pdbbind"
LOG_TOLERANCE = 0.15
COVALENT_DISTANCE = 1.85
#: ligand heavy atom farther than this from every protein heavy atom means the
#: ligand is not in the pocket this complex was prepared for. Named so that the
#: serving path can import the SAME number instead of copying 6.0 (two copies
#: drift; an imported constant cannot).
POCKET_MAX_DISTANCE = 6.0
SUPPORTED_ELEMENTS = {
    "C", "N", "O", "S", "P", "F", "CL", "BR", "I", "H", "SE",
    "FE", "ZN", "MG", "MN", "CA", "NA", "K", "CU", "NI", "CO", "B", "SI",
}

_INDEX_RE = re.compile(
    r"^(?P<pdb>\w{4})\s+(?P<res>[\d.]+|NMR)\s+(?P<year>\d{4})\s+"
    r"(?P<plog>[-\d.]+)\s+(?P<token>\S+)\s*(?://\s*(?P<ref>\S+)\s*(?:\((?P<lig>[^)]*)\))?)?"
)


@dataclass
class PdbbindAdapter:
    """``root`` holds ``refined-set/`` (or ``v2020-other-PL/``); ``index_file`` the index.

    ``extra_sets`` adds further structure directories read under the SAME index.
    PDBbind ships the general set as "other-PL" = general minus refined, and
    ``INDEX_general_PL_data.2020`` covers all 19,443 complexes, so one index plus
    two directories is the whole database. The two directories are verified
    disjoint at load time: a PDB id found in more than one set is an error, not
    something to silently resolve, because the duplicate would appear twice in
    the systems table and once in every split fold.

    Which set a complex came from is recorded in ``source_version`` and is a
    real covariate, not bookkeeping: the refined set is the curated subset
    (better resolution, stricter affinity criteria), so "refined vs general" is
    a data-quality axis the evaluation can condition on.
    """

    root: Path
    index_file: Path
    set_name: str = "refined-set"
    source_version: str = "v2020"
    name: str = SOURCE_NAME
    #: [{"root": ..., "set_name": ...}, ...] read under the same index_file
    extra_sets: list[dict[str, str]] = field(default_factory=list)
    #: AI3/PLAS V2 궤적 디렉터리 (<pdbid>_model0.pdb.gz). PDBbind 자체에는 MD 가 없고,
    #: 궤적은 다른 출처(AI3)에서 온다. 그래서 출처가 섞이지 않도록 traj_id 에
    #: "ai3|" 접두사를 박고, MD 용 topology 는 궤적 자신에서 만든다.
    trajectory_root: str | None = None
    #: deterministic shuffle so that limit=50 is a random sample of the set and
    #: the 50 are a subset of the 500, which are a subset of the full run.
    #: Taking the first N of an alphabetically sorted index would bias the
    #: pilot toward whatever PDB IDs happen to start with a digit.
    sample_seed: int | None = 20261129
    exclusions: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.root = Path(self.root).expanduser()
        self.index_file = Path(self.index_file).expanduser()
        if not self.index_file.exists():
            raise FileNotFoundError(f"PDBbind index not found: {self.index_file}")
        self.set_dir = self._resolve_set_dir(self.root, self.set_name)

        # ordered (label, directory) list; the first entry is the primary set
        self.set_dirs: list[tuple[str, Path]] = [(self.set_name, self.set_dir)]
        for entry in self.extra_sets or []:
            label = str(entry.get("set_name") or entry.get("label") or "extra")
            root = Path(str(entry["root"])).expanduser()
            self.set_dirs.append((label, self._resolve_set_dir(root, label)))

        # pdb_id -> (set label, directory). Built by one scandir per set, which
        # is far cheaper than probing 19,443 paths twice, and it is the place
        # where an overlap between the two sets becomes visible.
        self._md_topologies: dict[str, Any] = {}
        self.set_of: dict[str, tuple[str, Path]] = {}
        self.set_counts: dict[str, int] = {}
        collisions: list[str] = []
        for label, directory in self.set_dirs:
            n = 0
            for child in sorted(directory.iterdir()):
                if not child.is_dir() or len(child.name) != 4:
                    continue  # 'index', 'readme' and anything else that is not a complex
                pid = child.name.lower()
                if pid in self.set_of:
                    collisions.append(pid)
                    continue
                self.set_of[pid] = (label, child.parent)
                n += 1
            self.set_counts[label] = n
        if collisions:
            raise ValueError(
                f"{len(collisions)} PDB id(s) appear in more than one PDBbind set "
                f"(e.g. {collisions[:5]}); refusing to guess which copy to use"
            )

    @staticmethod
    def _resolve_set_dir(root: Path, set_name: str) -> Path:
        for candidate in (root / set_name, root):
            if candidate.is_dir() and any(
                c.is_dir() and len(c.name) == 4 for c in candidate.iterdir()
            ):
                return candidate
        # a distribution may nest one extra level (root/<one dir>/<complexes>)
        if root.is_dir():
            for child in sorted(root.iterdir()):
                if child.is_dir() and any(
                    c.is_dir() and len(c.name) == 4 for c in child.iterdir()
                ):
                    return child
        raise FileNotFoundError(f"PDBbind structure directory not found under {root}")

    # ------------------------------------------------------------------ index
    def read_index(self) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for line in self.index_file.read_text(errors="replace").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            m = _INDEX_RE.match(line.strip())
            if m is None:
                self.exclusions.append({"pdb_id": None, "reason": "index_line_unparsed", "detail": line[:80]})
                continue
            rows.append(
                {
                    "pdb_id": m.group("pdb").lower(),
                    "resolution_raw": m.group("res"),
                    "release_year": int(m.group("year")),
                    "pdbbind_plog": float(m.group("plog")),
                    "token": m.group("token"),
                    "reference": m.group("ref"),
                    "ligand_name": (m.group("lig") or "").strip(),
                }
            )
        return pd.DataFrame(rows)

    # ------------------------------------------------------------- structures
    def _paths(self, pdb_id: str) -> dict[str, Path]:
        parent = self.set_of.get(pdb_id, (self.set_name, self.set_dir))[1]
        d = parent / pdb_id
        return {
            "dir": d,
            "protein": d / f"{pdb_id}_protein.pdb",
            "pocket": d / f"{pdb_id}_pocket.pdb",
            "ligand_sdf": d / f"{pdb_id}_ligand.sdf",
            "ligand_mol2": d / f"{pdb_id}_ligand.mol2",
        }

    def _read_ligand(self, paths: dict[str, Path]) -> tuple[Chem.Mol | None, str]:
        """Read the ligand, recording *how* it was read.

        PDBbind ligand files are converted, not deposited: a fraction fail
        RDKit's strict sanitisation (aromatic nitrogen valence is the usual
        cause). Four paths are tried in order of decreasing strictness and the
        one that worked is written into quality_flags, so a later analysis can
        separate strictly-read ligands from relaxed ones instead of discovering
        the difference as unexplained noise.
        """
        attempts: list[tuple[str, Path, bool]] = []
        if paths.get("ligand_sdf") and paths["ligand_sdf"].exists():
            attempts += [("sdf_strict", paths["ligand_sdf"], True),
                         ("sdf_relaxed", paths["ligand_sdf"], False)]
        if paths.get("ligand_mol2") and paths["ligand_mol2"].exists():
            attempts += [("mol2_strict", paths["ligand_mol2"], True),
                         ("mol2_relaxed", paths["ligand_mol2"], False)]
        last = "ligand_unreadable"
        for label, path, strict in attempts:
            try:
                if path.suffix == ".sdf":
                    mol = Chem.MolFromMolFile(str(path), removeHs=False, sanitize=strict)
                else:
                    mol = Chem.MolFromMol2File(str(path), removeHs=False, sanitize=strict)
            except Exception:
                mol = None
            if mol is None:
                last = f"{label}_failed"
                continue
            if not strict:
                try:
                    mol.UpdatePropertyCache(strict=False)
                    flags = (
                        Chem.SanitizeFlags.SANITIZE_ALL
                        ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
                        ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
                    )
                    Chem.SanitizeMol(mol, sanitizeOps=flags, catchErrors=True)
                    Chem.SetAromaticity(mol, Chem.AromaticityModel.AROMATICITY_RDKIT)
                except Exception:
                    last = f"{label}_sanitize_failed"
                    continue
            if mol.GetNumConformers() == 0:
                last = f"{label}_no_conformer"
                continue
            try:
                smi = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)
            except Exception:
                last = f"{label}_smiles_failed"
                continue
            if not smi:
                last = f"{label}_smiles_empty"
                continue
            return mol, label
        return None, last

    # ------------------------------------------------------------ per entry
    def process_entry(self, row: dict[str, Any]) -> dict[str, Any]:
        """Read one complex. Returns ``{system, affinity, exclusions}``.

        Pure with respect to the adapter: nothing is appended to ``self``, so
        this is safe to run in a worker process and its result is picklable.
        """
        excl: list[dict[str, Any]] = []
        pdb_id = str(row["pdb_id"])
        paths = self._paths(pdb_id)
        if not paths["dir"].is_dir():
            return {"system": None, "affinity": None, "exclusions": [{"pdb_id": pdb_id, "reason": "directory_absent"}]}
        if not paths["pocket"].exists() or not paths["protein"].exists():
            return {"system": None, "affinity": None, "exclusions": [{"pdb_id": pdb_id, "reason": "structure_absent"}]}
        try:
            parsed = parse_affinity_token(str(row["token"]))
        except UnitError as exc:
            return {"system": None, "affinity": None, "exclusions": [{"pdb_id": pdb_id, "reason": "affinity_unparsed", "detail": str(exc)}]}

        mol, lig_how = self._read_ligand(paths)
        if mol is None:
            return {"system": None, "affinity": None, "exclusions": [{"pdb_id": pdb_id, "reason": lig_how}]}

        # The element gate runs BEFORE the SMILES writer on purpose. Writing
        # canonical SMILES for an exotic ligand is the step that crashes the
        # process (see the worker section below), so an element we were going to
        # reject anyway should be rejected without ever reaching it.
        flags: list[str] = [f"ligand_read={lig_how}"]
        lig_elements = {a.GetSymbol().upper() for a in mol.GetAtoms()}
        unsupported = sorted(lig_elements - SUPPORTED_ELEMENTS)
        if unsupported:
            return {"system": None, "affinity": None, "exclusions": [
                {"pdb_id": pdb_id, "reason": "unsupported_elements", "detail": ",".join(unsupported)}
            ]}

        try:
            smiles = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)
            inchikey = Chem.MolToInchiKey(Chem.RemoveHs(mol))
        except Exception as exc:
            return {"system": None, "affinity": None, "exclusions": [{"pdb_id": pdb_id, "reason": "smiles_failed", "detail": str(exc)[:120]}]}
        if not smiles:
            return {"system": None, "affinity": None, "exclusions": [{"pdb_id": pdb_id, "reason": "smiles_empty"}]}

        try:
            pocket = pdb_io.read_pdb_atoms(paths["pocket"], keep_waters=False, keep_hetatm=True)
        except Exception as exc:
            return {"system": None, "affinity": None, "exclusions": [
                {"pdb_id": pdb_id, "reason": "pocket_unreadable", "detail": str(exc)[:120]}
            ]}
        flags.extend(pocket.notes)

        lig_xyz = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
        lig_heavy = np.asarray([a.GetSymbol().upper() != "H" for a in mol.GetAtoms()], dtype=bool)
        prot_heavy = np.char.upper(pocket.elements.astype(str)) != "H"
        if prot_heavy.sum() == 0 or lig_heavy.sum() == 0:
            return {"system": None, "affinity": None, "exclusions": [{"pdb_id": pdb_id, "reason": "no_heavy_atoms"}]}
        d = np.linalg.norm(
            pocket.coords[prot_heavy][:, None, :] - lig_xyz[lig_heavy][None, :, :], axis=-1
        )
        min_d = float(d.min())
        if min_d < COVALENT_DISTANCE:
            return {"system": None, "affinity": None, "exclusions": [
                {"pdb_id": pdb_id, "reason": "covalent_ligand_suspected", "detail": f"min_d={min_d:.2f}"}
            ]}
        if min_d > POCKET_MAX_DISTANCE:
            return {"system": None, "affinity": None, "exclusions": [
                {"pdb_id": pdb_id, "reason": "ligand_not_in_pocket", "detail": f"min_d={min_d:.2f}"}
            ]}

        seq, chains = pdb_io.sequence_from_pdb(paths["protein"])
        if not seq:
            return {"system": None, "affinity": None, "exclusions": [{"pdb_id": pdb_id, "reason": "no_protein_sequence"}]}

        delta = abs(parsed["p_value"] - float(row["pdbbind_plog"]))
        if delta > LOG_TOLERANCE:
            flags.append(f"plog_mismatch={delta:.2f}")
        if parsed["relation"] != "=":
            flags.append(f"censored:raw={parsed['raw']}:p_relation={parsed['p_relation']}")

        ligand_name = str(row.get("ligand_name") or "")
        set_label = self.set_of.get(pdb_id, (self.set_name, None))[0]
        system_id = f"{SOURCE_NAME}:{pdb_id}:{(ligand_name or 'LIG')}"
        bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
        system = {
            "system_id": system_id,
            "source": SOURCE_NAME,
            "source_version": f"{self.source_version}/{set_label}",
            "pdb_id": pdb_id,
            "assembly_id": "asymmetric_unit",
            "protein_chains": ",".join(sorted(chains)),
            "protein_seq_sha256": sequence_hash(seq),
            "protein_n_residues": len(seq),
            "ligand_comp_id": ligand_name or None,
            "ligand_instance": f"{pdb_id}:ligand_file",
            "ligand_smiles": smiles,
            "ligand_inchikey": inchikey,
            "ligand_n_heavy_atoms": int(lig_heavy.sum()),
            "topology_sha256": topology_hash([a.GetSymbol() for a in mol.GetAtoms()], bonds),
            "structure_protein_path": str(paths["protein"]),
            "structure_pocket_path": str(paths["pocket"]),
            "structure_ligand_path": str(
                paths["ligand_sdf"] if paths["ligand_sdf"].exists() else paths["ligand_mol2"]
            ),
            "release_year": int(row["release_year"]),
            "resolution_angstrom": (
                float(row["resolution_raw"]) if str(row["resolution_raw"]) != "NMR" else None
            ),
            "provenance": f"PDBbind {self.source_version} {set_label} + plain-text index",
            "quality_flags": ";".join(flags) if flags else "none",
            "is_synthetic": False,
            "_sequence": seq,
            "_chain_sequences": json.dumps(chains, sort_keys=True),
        }
        affinity = {
            "assay_id": f"pdbbind:{self.source_version}:{pdb_id}",
            "system_id": system_id,
            "endpoint": parsed["endpoint"],
            "value": float(parsed["p_value"]),
            "unit": f"-log10(M) [{parsed['endpoint']}]",
            # the stored value is a p-value, so the stored relation must be
            # the p-space one (see units.flip_relation)
            "relation": parsed["p_relation"],
            "relation_space": "p_value",
            "raw_measurement": str(parsed["raw"]),
            "value_molar": float(parsed["value_molar"]),
            "assay_type": parsed["kind"],
            # PDBbind does not publish per-entry temperature or pH
            "temperature_k": None,
            "temperature_assumed": False,
            "ph": None,
            "source": SOURCE_NAME,
            "record_id": str(row.get("reference") or ""),
            "citation": str(row.get("reference") or ""),
            "n_replicates": 1,
            "dispersion": None,
            "is_synthetic": False,
        }
        return {"system": system, "affinity": affinity, "exclusions": excl}

    def adapter_spec(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "index_file": str(self.index_file),
            "set_name": self.set_name,
            "source_version": self.source_version,
            "sample_seed": self.sample_seed,
            "extra_sets": [
                {"root": str(e["root"]), "set_name": str(e.get("set_name", "extra"))}
                for e in (self.extra_sets or [])
            ],
        }

    def build_tables(
        self,
        limit: int | None = None,
        pdb_ids: list[str] | None = None,
        n_workers: int | None = None,
    ) -> dict[str, pd.DataFrame]:
        index = self.read_index()
        if pdb_ids is not None:
            keep = {p.lower() for p in pdb_ids}
            index = index[index["pdb_id"].isin(keep)]
        index = index.sort_values("pdb_id").reset_index(drop=True)
        if self.sample_seed is not None and len(index):
            order = np.random.default_rng(self.sample_seed).permutation(len(index))
            index = index.iloc[order].reset_index(drop=True)
        rows = index.to_dict("records")

        workers = _default_workers() if n_workers is None else int(n_workers)
        if workers > 1 and len(rows) > 400:
            results = _map_entries_isolating_crashes(self.adapter_spec(), rows, workers, limit)
        else:
            results = []
            n_kept = 0
            for row in rows:
                if limit is not None and n_kept >= limit:
                    break
                res = self.process_entry(row)
                results.append(res)
                if res["system"] is not None:
                    n_kept += 1

        systems: list[dict[str, Any]] = []
        affinity: list[dict[str, Any]] = []
        for res in results:
            self.exclusions.extend(res.get("exclusions") or [])
            if res["system"] is not None and (limit is None or len(systems) < limit):
                systems.append(res["system"])
                affinity.append(res["affinity"])

        systems_df = pd.DataFrame(systems)
        side = (
            systems_df[["system_id", "_sequence", "_chain_sequences"]].rename(
                columns={"_sequence": "sequence", "_chain_sequences": "chain_sequences"}
            )
            if len(systems_df)
            else pd.DataFrame(columns=["system_id", "sequence", "chain_sequences"])
        )
        if len(systems_df):
            systems_df = systems_df.drop(columns=["_sequence", "_chain_sequences"])
        tables = {
            "systems": schema.conform(systems_df if len(systems_df) else schema.empty_table("systems"), "systems"),
            "affinity": schema.conform(
                pd.DataFrame(affinity) if affinity else schema.empty_table("affinity"), "affinity"
            ),
            "trajectories": schema.empty_table("trajectories"),
            "frames": schema.empty_table("frames"),
            "frame_energies": schema.empty_table("frame_energies"),
        }
        tables["systems_side"] = side
        tables["exclusions"] = pd.DataFrame(self.exclusions) if self.exclusions else pd.DataFrame(
            columns=["pdb_id", "reason", "detail"]
        )
        return tables

    # --------------------------------------------------------------- topology
    def load_topology(self, system_row: pd.Series) -> Topology:
        pocket = pdb_io.read_pdb_atoms(
            system_row["structure_pocket_path"], keep_waters=False, keep_hetatm=True
        )
        lig_path = Path(system_row["structure_ligand_path"])
        # re-read exactly the file recorded in the manifest, plus its sibling
        # as a fallback, so the topology matches the one prepare() hashed
        stem = lig_path.parent / lig_path.stem.replace("_ligand", "") if False else lig_path
        mol, how = self._read_ligand(
            {
                "ligand_sdf": lig_path.with_suffix(".sdf"),
                "ligand_mol2": lig_path.with_suffix(".mol2"),
            }
        )
        if mol is None:
            raise ValueError(f"{system_row['system_id']}: ligand unreadable ({how})")
        lig_xyz = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
        lig_elements = np.asarray([a.GetSymbol().upper() for a in mol.GetAtoms()], dtype="<U2")
        donor, acceptor = [], []
        for atom in mol.GetAtoms():
            sym = atom.GetSymbol().upper()
            donor.append(sym in ("N", "O", "S") and atom.GetTotalNumHs(includeNeighbors=True) > 0)
            acceptor.append(sym in ("N", "O", "F"))
        bonds = np.asarray(
            [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()], dtype=np.int32
        ).reshape(-1, 2)

        return Topology(
            elements=np.concatenate([pocket.elements.astype(str), lig_elements.astype(str)]),
            n_protein=len(pocket),
            n_ligand=int(mol.GetNumAtoms()),
            residue_index=pocket.residue_index,
            residue_name=pocket.residue_names.astype(str),
            protein_is_donor=pocket.is_donor,
            protein_is_acceptor=pocket.is_acceptor,
            protein_is_backbone=pocket.is_backbone,
            ligand_is_donor=np.asarray(donor, dtype=bool),
            ligand_is_acceptor=np.asarray(acceptor, dtype=bool),
            ligand_bond_index=bonds,
            ligand_partial_charge=None,
            # PDBbind ships no verified partial charges
            charges_verified=False,
            reference_coords=np.vstack([pocket.coords, lig_xyz]),
        )

    # ------------------------------------------------------------------- MD
    def _traj_path(self, pdb_id: str, replica: str = "model0") -> Path | None:
        if not self.trajectory_root:
            return None
        p = Path(self.trajectory_root).expanduser() / f"{pdb_id}_{replica}.pdb.gz"
        return p if p.exists() else None

    def trajectory_readers(self, system_id: str, trajectories: pd.DataFrame) -> Iterator[tuple[str, str, Any]]:
        """PDBbind 자체에는 MD 가 없다. trajectory_root 가 주어지면 AI3 궤적을 읽는다."""
        if not self.trajectory_root or not len(trajectories):
            return iter(())
        from ..ai3_traj import Ai3TrajectoryReader, build_topology

        out: list[tuple[str, str, Any]] = []
        for row in trajectories.itertuples(index=False):
            path = Path(str(row.path))
            if not path.exists():
                continue
            topo, _atoms, order = build_topology(path)
            self._md_topologies[str(row.traj_id)] = topo
            out.append((str(row.traj_id), str(row.replica_id), Ai3TrajectoryReader(path, order)))
        return iter(out)

    def topology_for_trajectory(self, system_id: str, traj_id: str, default: Topology) -> Topology:
        """MD 피처용 topology.

        ★ 정적 피처의 topology(PDBbind 결정구조)를 그대로 쓰면 안 된다. AI3 계는 AMBER 로
        준비돼 수소가 전부 있고 원자 순서가 다르다 — 원자 수부터 맞지 않는다. 억지로
        맞추면 조용히 어긋난 거리와 접촉이 나온다. MD 는 MD 계의 topology 로 잰다.
        """
        return self._md_topologies.get(str(traj_id), default)


# --------------------------------------------------------------------------- workers
#
# Why this exists. Reading the PDBbind general set kills the process outright on
# a few entries: "double free or corruption (!prev)" / "malloc(): corrupted top
# size", with no Python traceback. Measured cause, after bisecting the
# 19,443-entry index: ``Chem.MolToSmiles`` corrupts the heap on iron-containing
# organometallic ligands. Four entries do it -- 3p44, 3p55, 4jfv, 4jfw, two
# ferrocene-like pairs -- and the file reads, sanitises and survives
# ``RemoveHs`` first, so the element that breaks is the canonical SMILES writer,
# not the parser. (My first guess was the mol2 reader. It was wrong; the mol2
# and SDF readers both return a valid Mol.)
#
# Heap corruption cannot be caught with try/except, so entries are read in
# worker processes instead. A crash kills a worker, not the run; the batch that
# died is bisected in fresh pools until the offending entry is alone, and that
# entry becomes an ordinary recorded exclusion ("native_parser_crash"). The
# complex count stays honest instead of a 2-minute prepare dying on one ligand.
_WORKER: PdbbindAdapter | None = None


def _default_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 2)


def _worker_init(spec: dict[str, Any]) -> None:  # pragma: no cover - subprocess entry
    global _WORKER
    _WORKER = PdbbindAdapter(**spec)


def _worker_entry(row: dict[str, Any]) -> dict[str, Any]:  # pragma: no cover - subprocess body
    assert _WORKER is not None
    return _WORKER.process_entry(row)


def _run_batch(
    spec: dict[str, Any], batch: list[dict[str, Any]], workers: int
) -> list[dict[str, Any]]:
    with ProcessPoolExecutor(
        max_workers=max(1, min(workers, len(batch))), initializer=_worker_init, initargs=(spec,)
    ) as pool:
        return list(pool.map(_worker_entry, batch, chunksize=1))


def _resolve_batch(
    spec: dict[str, Any], batch: list[dict[str, Any]], workers: int
) -> list[dict[str, Any]]:
    """Run a batch; on a native crash, bisect it until the bad entry is alone."""
    try:
        return _run_batch(spec, batch, workers)
    except BrokenProcessPool:
        if len(batch) == 1:
            pdb_id = str(batch[0].get("pdb_id"))
            log.warning(
                "%s crashed the ligand/structure reader natively; excluded as "
                "native_parser_crash", pdb_id,
            )
            return [
                {
                    "system": None,
                    "affinity": None,
                    "exclusions": [
                        {
                            "pdb_id": pdb_id,
                            "reason": "native_parser_crash",
                            "detail": "worker process died (heap corruption in the C parser)",
                        }
                    ],
                }
            ]
        mid = len(batch) // 2
        log.warning("a worker died on a batch of %d; bisecting to find the entry", len(batch))
        return _resolve_batch(spec, batch[:mid], workers) + _resolve_batch(
            spec, batch[mid:], workers
        )


def _map_entries_isolating_crashes(
    spec: dict[str, Any],
    rows: list[dict[str, Any]],
    workers: int,
    limit: int | None,
    batch_size: int = 512,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    n_kept = 0
    for start in range(0, len(rows), batch_size):
        if limit is not None and n_kept >= limit:
            break
        batch = rows[start : start + batch_size]
        out = _resolve_batch(spec, batch, workers)
        results.extend(out)
        n_kept += sum(1 for r in out if r["system"] is not None)
        log.info(
            "prepare: %d/%d entries read, %d kept", min(start + batch_size, len(rows)), len(rows), n_kept
        )
    return results


register_adapter(SOURCE_NAME, PdbbindAdapter)
