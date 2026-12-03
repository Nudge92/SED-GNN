"""Dynamic summary graph: replica averaging, edge matching, masks."""

from __future__ import annotations

import numpy as np
import pytest

from sedgnn.common.io import write_npz
from sedgnn.features.dynamic_graph import (
    average_pair_tables,
    build_dynamic_graph,
    pair_table_paths_for,
)


def _static_graph(tmp_path, n_prot=3, n_lig=2):
    """Two protein nodes adjacent to ligand nodes, one protein-protein edge."""
    n = n_prot + n_lig
    role = np.array([0] * n_prot + [1] * n_lig, dtype=np.int64)
    # edges: (0,3) (0,4) (1,3) interface ; (0,1) protein-protein
    src = np.array([0, 0, 1, 0], dtype=np.int64)
    dst = np.array([3, 4, 3, 1], dtype=np.int64)
    edge_index = np.vstack([src, dst])
    is_inter = role[src] != role[dst]
    path = tmp_path / "SYS.npz"
    write_npz(
        path,
        node_features=np.zeros((n, 4), dtype=np.float32),
        node_mask=np.ones((n, 4), dtype=bool),
        node_role=role,
        # graph node i corresponds to original atom (10 + i)
        node_atom_index=np.arange(10, 10 + n, dtype=np.int64),
        edge_index=edge_index,
        edge_features=np.ones((edge_index.shape[1], 3), dtype=np.float32),
        edge_is_interface=is_inter,
        edge_is_covalent=np.zeros(edge_index.shape[1], dtype=bool),
    )
    return path


def _pair_table_npz(tmp_path, name, occ, dist_mean, pairs=((10, 13), (10, 14))):
    path = tmp_path / f"{name}.npz"
    arrays = {
        "protein_atom_index": np.array([p for p, _ in pairs], dtype=np.int64),
        "ligand_atom_index": np.array([l for _, l in pairs], dtype=np.int64),
        "protein_residue_index": np.zeros(len(pairs), dtype=np.int64),
        "dist_mean": np.array(dist_mean, dtype=np.float32),
        "dist_std": np.full(len(pairs), 0.2, dtype=np.float32),
        "dist_q10": np.array(dist_mean, dtype=np.float32) - 0.1,
        "dist_q50": np.array(dist_mean, dtype=np.float32),
        "dist_q90": np.array(dist_mean, dtype=np.float32) + 0.1,
        "hbond_occupancy": np.zeros(len(pairs), dtype=np.float32),
        "occupancy_4.5": np.array(occ, dtype=np.float32),
    }
    write_npz(path, **arrays)
    return path


def test_replicas_are_averaged_per_pair_with_a_seen_count(tmp_path):
    a = _pair_table_npz(tmp_path, "r1", occ=[1.0, 0.0], dist_mean=[3.0, 6.0])
    # the second replica saw only the first pair
    b = _pair_table_npz(tmp_path, "r2", occ=[0.0], dist_mean=[5.0], pairs=((10, 13),))
    out = average_pair_tables([a, b])
    assert out is not None
    idx = {(int(p), int(l)): i for i, (p, l) in enumerate(zip(out["protein_atom_index"], out["ligand_atom_index"]))}
    i0 = idx[(10, 13)]
    i1 = idx[(10, 14)]
    assert out["dist_mean"][i0] == pytest.approx(4.0), "seen by both replicas -> mean of 3 and 5"
    assert out["dist_mean"][i1] == pytest.approx(6.0), "seen by one replica -> its own value"
    assert out["n_replicas_seen"][i0] == 2.0
    assert out["n_replicas_seen"][i1] == 1.0, (
        "a pair seen in one replica of two must not look like a pair seen in both"
    )


def test_pair_statistics_land_on_the_right_interface_edges(tmp_path):
    g = _static_graph(tmp_path)
    pt = _pair_table_npz(tmp_path, "r1", occ=[0.9, 0.1], dist_mean=[3.0, 5.5])
    dyn = build_dynamic_graph(g, [pt])

    cols = dyn.dynamic_columns
    n_static = 3
    occ_col = n_static + cols.index("occupancy_4.5")
    dist_col = n_static + cols.index("dist_mean")

    # edge 0 is (node 0, node 3) == atoms (10, 13); edge 1 is (10, 14)
    assert dyn.edge_features[0, occ_col] == pytest.approx(0.9)
    assert dyn.edge_features[1, occ_col] == pytest.approx(0.1)
    assert dyn.edge_features[0, dist_col] == pytest.approx(3.0)
    assert dyn.meta["n_edges_with_md"] == 2


def test_edges_without_md_are_masked_unknown_not_zero(tmp_path):
    g = _static_graph(tmp_path)
    # the pair table covers only (10, 13), so edge 1 and edge 2 have no MD
    pt = _pair_table_npz(tmp_path, "r1", occ=[0.8], dist_mean=[3.2], pairs=((10, 13),))
    dyn = build_dynamic_graph(g, [pt])
    n_static = 3
    dynamic_mask = dyn.edge_mask[:, n_static:]
    assert bool(dynamic_mask[0].all()), "the covered edge is observed"
    assert not bool(dynamic_mask[1].any()), "an uncovered edge must be unknown"
    assert np.allclose(dyn.edge_features[1, n_static:], 0.0)
    assert dyn.meta["n_edges_with_md"] == 1


def test_protein_protein_edges_never_receive_pair_statistics(tmp_path):
    g = _static_graph(tmp_path)
    pt = _pair_table_npz(tmp_path, "r1", occ=[0.9, 0.9], dist_mean=[3.0, 3.0])
    dyn = build_dynamic_graph(g, [pt])
    n_static = 3
    # edge 3 is (node 0, node 1), both protein
    assert not bool(dyn.edge_mask[3, n_static:].any())


def test_static_only_system_still_builds_a_graph(tmp_path):
    g = _static_graph(tmp_path)
    dyn = build_dynamic_graph(g, [])
    assert dyn.dynamic_columns == []
    assert dyn.edge_features.shape[1] == 3, "no dynamic block when there is no MD"
    assert dyn.meta["n_edges_with_md"] == 0
    assert bool(dyn.edge_mask.all()), "the static block is always observed"


def test_missing_node_atom_map_is_reported_not_guessed(tmp_path):
    g = _static_graph(tmp_path)
    data = dict(np.load(g, allow_pickle=False))
    data.pop("node_atom_index")
    g2 = tmp_path / "no_map.npz"
    write_npz(g2, **data)
    pt = _pair_table_npz(tmp_path, "r1", occ=[0.9, 0.1], dist_mean=[3.0, 5.5])
    dyn = build_dynamic_graph(g2, [pt])
    assert dyn.meta["node_atom_map_available"] is False
    assert dyn.meta["n_edges_with_md"] == 0
    assert "note" in dyn.meta and "node_atom_index" in dyn.meta["note"]


def test_pair_table_paths_are_filesystem_safe():
    paths = pair_table_paths_for("/tmp/x", ["src|SYS1|R1", "src|SYS1|R2"])
    assert all("|" not in p.name for p in paths)
    assert paths[0] != paths[1]
