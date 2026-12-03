"""Static structure features and the invariant graph builder (AGENTS.md 6.1).

Static tabular features are what the XGBoost baselines consume. The graph
builder writes an NPZ per system for the later GNN stages; coordinates are
never written into the tabular design matrix, because a raw coordinate is
orientation dependent and a tree model would happily fit the crystal frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from . import geometry as geo
from .md import Topology

#: pocket definition: protein residues with a heavy atom within this distance
POCKET_CUTOFF_ANGSTROM = 8.0

ELEMENT_VOCAB = ("C", "N", "O", "S", "P", "F", "CL", "BR", "I", "SE", "FE", "ZN", "MG", "MN", "CA", "NA", "K", "OTHER")
RESIDUE_VOCAB = (
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "OTHER",
)


def _onehot(value: str, vocab: Sequence[str]) -> np.ndarray:
    out = np.zeros(len(vocab), dtype=np.float32)
    v = str(value).upper()
    out[vocab.index(v) if v in vocab else len(vocab) - 1] = 1.0
    return out


def static_features(
    topo: Topology,
    *,
    contact_cutoffs: Sequence[float] = (4.0, 4.5, 5.0),
    pocket_cutoff: float = POCKET_CUTOFF_ANGSTROM,
    hbond_max_da: float = 3.5,
    hbond_min_angle: float = 150.0,
    compute_sasa: bool = True,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Orientation-invariant scalars from a single structure."""
    if topo.reference_coords is None:
        raise ValueError("static_features needs Topology.reference_coords")
    coords = topo.reference_coords
    meta: dict[str, Any] = {"notes": []}
    prot_h = topo.heavy_protein_idx
    lig_h = topo.heavy_ligand_idx
    if prot_h.size == 0 or lig_h.size == 0:
        raise ValueError("static_features needs both protein and ligand heavy atoms")

    d = geo.pairwise_distances(coords[prot_h], coords[lig_h], None)
    feats: dict[str, float] = {}
    for cut in contact_cutoffs:
        feats[f"st_n_contacts_{cut}"] = float((d <= cut).sum())
        feats[f"st_n_contact_residues_{cut}"] = float(
            np.unique(topo.residue_index[prot_h[np.where((d <= cut).any(axis=1))[0]]]).size
        )
    feats["st_min_interface_distance"] = float(d.min())
    feats["st_mean_min_ligand_distance"] = float(np.mean(d.min(axis=0)))
    feats["st_n_pocket_residues"] = float(
        np.unique(topo.residue_index[prot_h[np.where((d <= pocket_cutoff).any(axis=1))[0]]]).size
    )
    feats["st_n_protein_heavy_atoms"] = float(prot_h.size)
    feats["st_n_ligand_heavy_atoms"] = float(lig_h.size)

    lig_xyz = coords[lig_h]
    centroid = lig_xyz.mean(axis=0)
    feats["st_ligand_radius_of_gyration"] = float(
        np.sqrt(np.mean(np.sum((lig_xyz - centroid) ** 2, axis=1)))
    )
    feats["st_ligand_max_extent"] = float(
        np.max(geo.pairwise_distances(lig_xyz, lig_xyz, None))
    ) if lig_h.size > 1 else 0.0
    # depth of burial proxy: ligand centroid distance to the pocket surface shell
    pd_ = np.linalg.norm(coords[prot_h] - centroid, axis=1)
    feats["st_centroid_to_nearest_protein"] = float(pd_.min())
    feats["st_n_protein_within_8A_of_centroid"] = float((pd_ <= 8.0).sum())

    # hydrogen bonds with explicit geometry where hydrogens exist
    hyd = np.where(np.char.upper(topo.elements.astype(str)) == "H")[0]
    total_hb = 0.0
    used_h_any = False
    for donors, acceptors in (
        (np.where(topo.protein_is_donor)[0], topo.n_protein + np.where(topo.ligand_is_acceptor)[0]),
        (topo.n_protein + np.where(topo.ligand_is_donor)[0], np.where(topo.protein_is_acceptor)[0]),
    ):
        if donors.size == 0 or acceptors.size == 0:
            continue
        hxyz = None
        if hyd.size:
            dh = geo.pairwise_distances(coords[donors], coords[hyd], None)
            hxyz = coords[hyd[np.argmin(dh, axis=1)]]
        mask, used_h = geo.hbond_mask(
            coords[donors], hxyz, coords[acceptors], None, hbond_max_da, hbond_min_angle
        )
        total_hb += float(mask.sum())
        used_h_any = used_h_any or used_h
    feats["st_n_hbonds"] = total_hb
    feats["st_hbond_used_hydrogens"] = float(used_h_any)
    if not used_h_any:
        meta["notes"].append("hbond_distance_only_no_hydrogens")

    if compute_sasa:
        from .md import _sasa

        s_p = _sasa(coords[prot_h], topo.elements[prot_h])
        s_l = _sasa(coords[lig_h], topo.elements[lig_h])
        idx_all = np.concatenate([prot_h, lig_h])
        s_c = _sasa(coords[idx_all], topo.elements[idx_all])
        if None in (s_p, s_l, s_c):
            feats["st_ligand_sasa"] = np.nan
            feats["st_buried_sasa"] = np.nan
            meta["notes"].append("sasa_unavailable")
        else:
            feats["st_ligand_sasa"] = float(s_l)
            feats["st_buried_sasa"] = float(s_p + s_l - s_c)
            feats["st_buried_fraction"] = float((s_p + s_l - s_c) / s_l) if s_l > 0 else np.nan
    # element composition of the interface
    inter_prot = prot_h[np.where((d <= 4.5).any(axis=1))[0]]
    for el in ("C", "N", "O", "S"):
        feats[f"st_interface_protein_{el}"] = float(
            np.sum(np.char.upper(topo.elements[inter_prot].astype(str)) == el)
        )
    return feats, meta


@dataclass
class Graph:
    node_features: np.ndarray      # [N, F]
    node_role: np.ndarray          # [N] 0 = protein, 1 = ligand
    #: original atom index of each node, in the Topology's own indexing.
    #: Without this a later stage cannot map an MD pair-table row (which is in
    #: atom indices) onto a graph edge, so it is part of the graph, not a
    #: convenience.
    node_atom_index: np.ndarray    # [N]
    edge_index: np.ndarray         # [2, E]
    edge_features: np.ndarray      # [E, Fe]
    edge_is_covalent: np.ndarray   # [E]
    edge_is_interface: np.ndarray  # [E]
    node_mask: np.ndarray          # [N, F] True where observed
    meta: dict[str, Any]

    def sizes(self) -> dict[str, int]:
        return {
            "n_nodes": int(self.node_features.shape[0]),
            "n_edges": int(self.edge_index.shape[1]),
            "n_node_features": int(self.node_features.shape[1]),
            "n_edge_features": int(self.edge_features.shape[1]),
        }


def build_graph(
    topo: Topology,
    *,
    spatial_cutoff: float = 6.0,
    max_neighbors: int = 24,
    rbf_centers: int = 16,
    rbf_max: float = 8.0,
    pocket_cutoff: float = POCKET_CUTOFF_ANGSTROM,
    use_partial_charges: bool | None = None,
) -> Graph:
    """Invariant protein-ligand graph: sparse neighbour lists, RBF edges.

    Partial charges enter only if ``Topology.charges_verified`` is set (or the
    caller forces it). Unverified charges would be a fabricated feature.
    """
    if topo.reference_coords is None:
        raise ValueError("build_graph needs Topology.reference_coords")
    coords = topo.reference_coords
    use_charges = topo.charges_verified if use_partial_charges is None else use_partial_charges

    prot_h = topo.heavy_protein_idx
    lig_h = topo.heavy_ligand_idx
    # restrict the protein to the pocket: nodes a static student is allowed
    d = geo.pairwise_distances(coords[prot_h], coords[lig_h], None)
    pocket_res = np.unique(topo.residue_index[prot_h[np.where((d <= pocket_cutoff).any(axis=1))[0]]])
    keep_prot = prot_h[np.isin(topo.residue_index[prot_h], pocket_res)]
    nodes = np.concatenate([keep_prot, lig_h])
    n_prot_nodes = len(keep_prot)
    n_nodes = len(nodes)
    local_of_global = {int(g): i for i, g in enumerate(nodes)}

    charges = topo.ligand_partial_charge
    feats: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for i, g in enumerate(nodes):
        g = int(g)
        is_ligand = i >= n_prot_nodes
        element = str(topo.elements[g])
        row = [
            *_onehot(element, ELEMENT_VOCAB),
            *(
                _onehot(str(topo.residue_name[g]), RESIDUE_VOCAB)
                if not is_ligand
                else np.zeros(len(RESIDUE_VOCAB), dtype=np.float32)
            ),
            1.0 if is_ligand else 0.0,
            0.0 if is_ligand else 1.0,
            float(topo.protein_is_backbone[g]) if not is_ligand else 0.0,
            float(topo.ligand_is_donor[g - topo.n_protein]) if is_ligand else float(topo.protein_is_donor[g]),
            float(topo.ligand_is_acceptor[g - topo.n_protein]) if is_ligand else float(topo.protein_is_acceptor[g]),
            geo.vdw_radius(element),
        ]
        charge_val = 0.0
        charge_known = False
        if is_ligand and use_charges and charges is not None:
            charge_val = float(charges[g - topo.n_protein])
            charge_known = True
        row.append(charge_val)
        feats.append(np.asarray(row, dtype=np.float32))
        m = np.ones(len(row), dtype=bool)
        m[-1] = charge_known
        masks.append(m)

    node_features = np.vstack(feats)
    node_mask = np.vstack(masks)
    node_role = np.concatenate([np.zeros(n_prot_nodes, dtype=np.int64), np.ones(len(lig_h), dtype=np.int64)])

    # covalent edges (ligand bonds; protein bonds are not reconstructed here)
    cov_pairs: list[tuple[int, int]] = []
    for a, b in topo.ligand_bond_index:
        ga, gb = int(a) + topo.n_protein, int(b) + topo.n_protein
        if ga in local_of_global and gb in local_of_global:
            cov_pairs.append((local_of_global[ga], local_of_global[gb]))

    # spatial edges with a per-node neighbour cap
    xyz = coords[nodes]
    dist = geo.pairwise_distances(xyz, xyz, None)
    np.fill_diagonal(dist, np.inf)
    src_list: list[int] = []
    dst_list: list[int] = []
    for i in range(n_nodes):
        cand = np.where(dist[i] <= spatial_cutoff)[0]
        if cand.size > max_neighbors:
            cand = cand[np.argsort(dist[i][cand], kind="stable")[:max_neighbors]]
        src_list.extend([i] * cand.size)
        dst_list.extend(cand.tolist())

    # guarantee intermolecular edges exist even if the cap crowded them out
    inter = np.where(
        (node_role[:, None] != node_role[None, :]) & (dist <= spatial_cutoff)
    )
    existing = set(zip(src_list, dst_list))
    n_forced = 0
    for i, j in zip(*inter):
        if (int(i), int(j)) not in existing:
            src_list.append(int(i))
            dst_list.append(int(j))
            existing.add((int(i), int(j)))
            n_forced += 1

    edge_index = np.vstack([np.asarray(src_list, dtype=np.int64), np.asarray(dst_list, dtype=np.int64)])
    edge_d = dist[edge_index[0], edge_index[1]]
    centers = np.linspace(0.0, rbf_max, rbf_centers)
    gamma = 1.0 / (2.0 * (centers[1] - centers[0]) ** 2) if rbf_centers > 1 else 1.0
    rbf = geo.rbf_expand(edge_d, centers, gamma).astype(np.float32)

    cov_set = set(cov_pairs) | {(b, a) for a, b in cov_pairs}
    is_cov = np.asarray(
        [1.0 if (int(s), int(t)) in cov_set else 0.0 for s, t in zip(edge_index[0], edge_index[1])],
        dtype=np.float32,
    )
    is_inter = (node_role[edge_index[0]] != node_role[edge_index[1]]).astype(np.float32)
    edge_features = np.hstack(
        [rbf, is_cov[:, None], is_inter[:, None], (1.0 / np.maximum(edge_d, 0.5))[:, None].astype(np.float32)]
    )

    return Graph(
        node_features=node_features,
        node_role=node_role,
        node_atom_index=np.asarray(nodes, dtype=np.int64),
        edge_index=edge_index,
        edge_features=edge_features,
        edge_is_covalent=is_cov.astype(bool),
        edge_is_interface=is_inter.astype(bool),
        node_mask=node_mask,
        meta={
            "spatial_cutoff": spatial_cutoff,
            "max_neighbors": max_neighbors,
            "n_pocket_residues": int(pocket_res.size),
            "n_forced_interface_edges": int(n_forced),
            "partial_charges_used": bool(use_charges),
            "rbf_centers": rbf_centers,
            **{},
        },
    )
