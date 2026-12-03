"""Identity and similarity registry used by every split.

Two grouping axes are built here and nowhere else, so labelled and auxiliary
datasets are grouped by the same rule (AGENTS.md section 5):

protein groups
    Single-linkage clusters of protein sequences. Exact sequence hash first,
    then a 3-mer Jaccard prefilter, then a real global alignment on the
    surviving pairs. A pair joins a cluster only if sequence identity over the
    alignment is at least ``identity_threshold`` **and** the alignment covers at
    least ``coverage_threshold`` of the shorter sequence. Both numbers are
    stored, because "30% identity" without a coverage figure is not a criterion.

ligand groups
    Bemis-Murcko scaffold, with one explicit guard: an acyclic ligand has an
    empty Murcko scaffold, and keying on it would lump every acyclic ligand
    into one giant group and silently destroy the cold-ligand split. Acyclic
    ligands therefore get a per-molecule group keyed by InChIKey, and the count
    is reported.

A near-duplicate ligand audit (ECFP4 Tanimoto) is reported separately. It is a
diagnostic, not a universal threshold, and merging it into the groups is opt-in.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger  # noqa: F401
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

from .protein_clusters import ProteinClusterConfig
from .protein_clusters import build_protein_groups as _build_protein_groups


class DisjointSet:
    def __init__(self, items: Iterable[str]):
        self.parent = {i: i for i in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def groups(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = defaultdict(list)
        for item in self.parent:
            out[self.find(item)].append(item)
        return {k: sorted(v) for k, v in out.items()}


@dataclass
class Registry:
    protein_group: dict[str, str]
    ligand_group: dict[str, str]
    protein_pairs: pd.DataFrame
    ligand_pairs: pd.DataFrame
    stats: dict[str, Any] = field(default_factory=dict)

    def as_frame(self) -> pd.DataFrame:
        sids = sorted(set(self.protein_group) | set(self.ligand_group))
        return pd.DataFrame(
            {
                "system_id": sids,
                "protein_group": [self.protein_group.get(s, f"P_UNKNOWN_{s}") for s in sids],
                "ligand_group": [self.ligand_group.get(s, f"L_UNKNOWN_{s}") for s in sids],
            }
        )


def _morgan_generator(radius: int = 2, n_bits: int = 2048):
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


def build_ligand_groups(
    systems: pd.DataFrame,
    near_duplicate_tanimoto: float = 0.80,
    merge_near_duplicates: bool = False,
) -> tuple[dict[str, str], pd.DataFrame, dict[str, Any]]:
    sids = systems["system_id"].astype(str).tolist()
    smiles = dict(zip(sids, systems["ligand_smiles"].astype(str)))
    inchikeys = dict(
        zip(sids, systems.get("ligand_inchikey", pd.Series([None] * len(sids))).astype("string"))
    )
    ds = DisjointSet(sids)
    stats: dict[str, Any] = {
        "scaffold": "BemisMurcko (rdkit MurckoScaffoldSmiles)",
        "near_duplicate_tanimoto": near_duplicate_tanimoto,
        "merge_near_duplicates": merge_near_duplicates,
        "n_acyclic_singletons": 0,
        "n_scaffold_failures": 0,
        "n_near_duplicate_pairs": 0,
    }

    scaffold_key: dict[str, str] = {}
    for sid in sids:
        smi = smiles.get(sid)
        key: str
        try:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(smiles=smi, includeChirality=False)
        except Exception:
            scaf = None
            stats["n_scaffold_failures"] += 1
        if not scaf:
            # acyclic ligand (or scaffold failure): never lump these together
            ident = inchikeys.get(sid)
            ident = str(ident) if ident and str(ident) != "<NA>" else f"SMILES::{smi}"
            key = f"ACYCLIC::{ident}"
            stats["n_acyclic_singletons"] += 1
        else:
            key = f"SCAFFOLD::{scaf}"
        scaffold_key[sid] = key

    by_key: dict[str, list[str]] = defaultdict(list)
    for sid, key in scaffold_key.items():
        by_key[key].append(sid)
    for members in by_key.values():
        for other in members[1:]:
            ds.union(members[0], other)

    gen = _morgan_generator()
    fps: dict[str, Any] = {}
    for sid in sids:
        mol = Chem.MolFromSmiles(smiles.get(sid) or "")
        if mol is not None:
            fps[sid] = gen.GetFingerprint(mol)

    # Near-duplicate audit. BulkTanimotoSimilarity does the comparisons in C;
    # the pairwise Python loop it replaces took minutes at 5,000 systems
    # (12.5M calls) and dominated the whole split stage.
    rows: list[dict[str, Any]] = []
    keys = sorted(fps)
    fp_list = [fps[k] for k in keys]
    for i in range(len(keys) - 1):
        sims = np.asarray(
            DataStructs.BulkTanimotoSimilarity(fp_list[i], fp_list[i + 1 :]), dtype=float
        )
        for offset in np.where(sims >= near_duplicate_tanimoto)[0]:
            a, b = keys[i], keys[i + 1 + int(offset)]
            rows.append(
                {
                    "system_a": a,
                    "system_b": b,
                    "tanimoto": float(sims[offset]),
                    "same_scaffold_group": scaffold_key[a] == scaffold_key[b],
                    "merged": bool(merge_near_duplicates),
                }
            )
            stats["n_near_duplicate_pairs"] += 1
            if merge_near_duplicates:
                ds.union(a, b)

    groups = ds.groups()
    mapping: dict[str, str] = {}
    for rank, (root, members) in enumerate(sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))):
        gid = f"L{rank:05d}"
        for m in members:
            mapping[m] = gid
    stats["n_groups"] = len(groups)
    stats["largest_group"] = max((len(v) for v in groups.values()), default=0)
    return mapping, pd.DataFrame(rows), stats


def build_registry(
    systems: pd.DataFrame,
    sequences: dict[str, Any] | None = None,
    identity_threshold: float = 0.30,
    coverage_threshold: float = 0.50,
    near_duplicate_tanimoto: float = 0.80,
    merge_near_duplicates: bool = False,
    protein_config: ProteinClusterConfig | None = None,
    alignment_cache_path: Any = None,
) -> Registry:
    """Build both grouping axes.

    ``sequences`` maps system_id to either one sequence string or a dict of
    chain id -> sequence. Chains are preferred: PDBbind protein files are whole
    complexes, and comparing concatenations hides a shared domain.
    """
    cfg = protein_config or ProteinClusterConfig(
        identity_threshold=identity_threshold, coverage_threshold=coverage_threshold
    )
    pmap, ppairs, pstats = _build_protein_groups(
        systems, sequences, cfg, cache_path=alignment_cache_path
    )
    lmap, lpairs, lstats = build_ligand_groups(
        systems,
        near_duplicate_tanimoto=near_duplicate_tanimoto,
        merge_near_duplicates=merge_near_duplicates,
    )
    return Registry(
        protein_group=pmap,
        ligand_group=lmap,
        protein_pairs=ppairs,
        ligand_pairs=lpairs,
        stats={"protein": pstats, "ligand": lstats, "n_systems": int(len(systems))},
    )


def connected_components(
    systems: Sequence[str], protein_group: dict[str, str], ligand_group: dict[str, str]
) -> dict[str, str]:
    """Join systems that share a protein group or a ligand group.

    Used by the 'cold both' scheme: within a connected component there is no way
    to put two systems on opposite sides of the split without leaking either a
    protein or a ligand group.
    """
    ds = DisjointSet(list(systems))
    by_p: dict[str, list[str]] = defaultdict(list)
    by_l: dict[str, list[str]] = defaultdict(list)
    for s in systems:
        by_p[protein_group[s]].append(s)
        by_l[ligand_group[s]].append(s)
    for members in list(by_p.values()) + list(by_l.values()):
        for other in members[1:]:
            ds.union(members[0], other)
    groups = ds.groups()
    mapping: dict[str, str] = {}
    for rank, (_, members) in enumerate(sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))):
        for m in members:
            mapping[m] = f"C{rank:05d}"
    return mapping
