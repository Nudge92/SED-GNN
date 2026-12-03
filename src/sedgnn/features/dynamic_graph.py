"""Dynamic summary graph: MD pair statistics as edge features.

AGENTS.md section 7C allows the MVP teacher to be "a dynamic summary graph or
frame encoder + mean pooling". This module builds the first of those, and it is
the cheaper and more honest starting point:

* one graph per system instead of one per frame (5,000 systems x 32 frames
  would be 160,000 files and a per-frame encoder to go with them);
* the MD information that survives frame averaging is exactly the pair
  statistics the feature stage already computed -- occupancy, distance
  mean/std/quantiles, RBF mean, H-bond occupancy;
* every dynamic edge feature carries a mask, so an edge that exists in the
  static structure but was never a candidate pair in the MD is marked unknown
  rather than given a zero occupancy, which would assert "never in contact".

A frame encoder with pooling remains the comparison the spec asks for, and is
not implemented here. This module does not claim to replace it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..common.io import read_npz, safe_name

#: pair-table columns promoted to edge features, in a fixed order
DYNAMIC_EDGE_COLUMNS: tuple[str, ...] = (
    "dist_mean",
    "dist_std",
    "dist_q10",
    "dist_q50",
    "dist_q90",
    "hbond_occupancy",
)
OCCUPANCY_PREFIX = "occupancy_"


@dataclass
class DynamicGraph:
    node_features: np.ndarray
    node_mask: np.ndarray
    node_role: np.ndarray
    edge_index: np.ndarray
    edge_features: np.ndarray      # static edge features ++ dynamic block
    edge_mask: np.ndarray          # True where the dynamic block is observed
    edge_is_interface: np.ndarray
    edge_is_covalent: np.ndarray
    dynamic_columns: list[str]
    meta: dict[str, Any]

    def sizes(self) -> dict[str, int]:
        return {
            "n_nodes": int(self.node_features.shape[0]),
            "n_edges": int(self.edge_index.shape[1]),
            "n_edge_features": int(self.edge_features.shape[1]),
            "n_dynamic_edge_features": len(self.dynamic_columns),
        }


def _pair_key(protein_atom: np.ndarray, ligand_atom: np.ndarray) -> np.ndarray:
    """Stable integer key for an (atom, atom) pair in the ORIGINAL atom indexing."""
    return protein_atom.astype(np.int64) * 1_000_003 + ligand_atom.astype(np.int64)


def average_pair_tables(paths: Sequence[str | Path]) -> dict[str, np.ndarray] | None:
    """Average several replicas' pair tables on their shared (atom, atom) keys.

    Replicas are averaged **per pair**, equally weighted, and the number of
    replicas that saw each pair is kept. A pair seen in one replica of three is
    not the same evidence as a pair seen in all three, and the model is given
    that count instead of having it hidden inside a mean.
    """
    tables = []
    for p in paths:
        p = Path(p)
        if p.exists():
            tables.append(read_npz(p))
    if not tables:
        return None

    occupancy_cols = sorted(
        {k for t in tables for k in t if k.startswith(OCCUPANCY_PREFIX)}
    )
    value_cols = [c for c in DYNAMIC_EDGE_COLUMNS if all(c in t for t in tables)] + occupancy_cols

    sums: dict[int, dict[str, float]] = {}
    counts: dict[int, int] = {}
    meta_atoms: dict[int, tuple[int, int, int]] = {}
    for t in tables:
        keys = _pair_key(t["protein_atom_index"], t["ligand_atom_index"])
        for i, key in enumerate(keys.tolist()):
            slot = sums.setdefault(key, {c: 0.0 for c in value_cols})
            for c in value_cols:
                v = float(t[c][i]) if c in t else np.nan
                if np.isfinite(v):
                    slot[c] += v
            counts[key] = counts.get(key, 0) + 1
            meta_atoms[key] = (
                int(t["protein_atom_index"][i]),
                int(t["ligand_atom_index"][i]),
                int(t["protein_residue_index"][i]) if "protein_residue_index" in t else -1,
            )

    keys = sorted(sums)
    out: dict[str, np.ndarray] = {
        "protein_atom_index": np.array([meta_atoms[k][0] for k in keys], dtype=np.int64),
        "ligand_atom_index": np.array([meta_atoms[k][1] for k in keys], dtype=np.int64),
        "protein_residue_index": np.array([meta_atoms[k][2] for k in keys], dtype=np.int64),
        "n_replicas_seen": np.array([counts[k] for k in keys], dtype=np.float32),
    }
    for c in value_cols:
        out[c] = np.array([sums[k][c] / max(1, counts[k]) for k in keys], dtype=np.float32)
    out["_columns"] = np.array(value_cols, dtype=object)
    return out


def build_dynamic_graph(
    static_graph_path: str | Path,
    pair_table_paths: Sequence[str | Path],
    *,
    node_atom_index: np.ndarray | None = None,
) -> DynamicGraph:
    """Attach averaged MD pair statistics to a static graph's interface edges.

    The mapping from graph node to original atom index comes from the static
    graph NPZ (``node_atom_index``), which is how a pair-table row finds its
    edge. If that array is absent the dynamic block is all-unknown and the mask
    says so -- the graph is still returned, because a static-only system is a
    legitimate input, not an error.
    """
    g = read_npz(static_graph_path)
    edge_index = np.asarray(g["edge_index"], dtype=np.int64)
    static_edge = np.asarray(g["edge_features"], dtype=np.float32)
    n_edges = edge_index.shape[1]

    if node_atom_index is None:
        node_atom_index = g.get("node_atom_index")
    pair = average_pair_tables(pair_table_paths)
    columns: list[str] = list(pair["_columns"]) if pair is not None else []
    if pair is not None:
        columns = [str(c) for c in columns] + ["n_replicas_seen"]

    dyn = np.zeros((n_edges, len(columns)), dtype=np.float32)
    mask = np.zeros((n_edges, len(columns)), dtype=bool)
    meta: dict[str, Any] = {
        "n_pair_tables": len(list(pair_table_paths)),
        "dynamic_columns": columns,
        "n_edges": int(n_edges),
        "n_edges_with_md": 0,
        "node_atom_map_available": node_atom_index is not None,
    }

    if pair is not None and meta["node_atom_map_available"]:
        node_atom = np.asarray(node_atom_index, dtype=np.int64)
        role = np.asarray(g["node_role"], dtype=np.int64)
        lookup: dict[int, int] = {}
        pkeys = _pair_key(pair["protein_atom_index"], pair["ligand_atom_index"])
        for i, key in enumerate(pkeys.tolist()):
            lookup[int(key)] = i

        n_hit = 0
        for e in range(n_edges):
            a, b = int(edge_index[0, e]), int(edge_index[1, e])
            if role[a] == role[b]:
                continue  # dynamic pair statistics exist only across the interface
            prot_node, lig_node = (a, b) if role[a] == 0 else (b, a)
            key = int(_pair_key(np.array([node_atom[prot_node]]), np.array([node_atom[lig_node]]))[0])
            row = lookup.get(key)
            if row is None:
                continue
            for j, c in enumerate(columns):
                value = float(pair[c][row]) if c in pair else np.nan
                if np.isfinite(value):
                    dyn[e, j] = value
                    mask[e, j] = True
            n_hit += 1
        meta["n_edges_with_md"] = n_hit
        meta["md_edge_fraction"] = n_hit / max(1, n_edges)
    elif pair is not None:
        meta["note"] = (
            "pair tables were found but the static graph carries no node_atom_index, so "
            "the dynamic block is all-unknown; the mask records that. Re-run featurize "
            "to write graphs that include the node->atom map."
        )

    # Masked values stay 0 but the mask column tells the model they are unknown.
    # The model concatenates features with their mask, so 'unknown' and
    # 'observed zero' are different inputs.
    edge_features = np.hstack([static_edge, dyn]) if len(columns) else static_edge
    edge_mask = (
        np.hstack([np.ones_like(static_edge, dtype=bool), mask]) if len(columns) else np.ones_like(static_edge, dtype=bool)
    )
    return DynamicGraph(
        node_features=np.asarray(g["node_features"], dtype=np.float32),
        node_mask=np.asarray(g.get("node_mask", np.ones_like(g["node_features"], dtype=bool)), dtype=bool),
        node_role=np.asarray(g["node_role"], dtype=np.int64),
        edge_index=edge_index,
        edge_features=edge_features.astype(np.float32),
        edge_mask=edge_mask,
        edge_is_interface=np.asarray(g.get("edge_is_interface", np.zeros(n_edges, dtype=bool)), dtype=bool),
        edge_is_covalent=np.asarray(g.get("edge_is_covalent", np.zeros(n_edges, dtype=bool)), dtype=bool),
        dynamic_columns=columns,
        meta=meta,
    )


def pair_table_paths_for(md_pairs_dir: str | Path, traj_ids: Sequence[str]) -> list[Path]:
    d = Path(md_pairs_dir)
    return [d / f"{safe_name(t)}.npz" for t in traj_ids]
