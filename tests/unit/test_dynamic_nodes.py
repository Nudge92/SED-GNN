"""동적 노드 블록: 마스크 규약과 집계.

가장 중요한 검사는 "접촉이 없다" 와 "모른다" 가 다른 입력으로 들어가는지다.
거리를 0 으로 채우면 '0 A 에 있다' 는 거짓이 되고, 접촉 수를 미관측으로 두면
'접촉이 없었다' 는 사실을 버린다.
"""

from __future__ import annotations

import numpy as np

from sedgnn.common.io import write_npz
from sedgnn.features.dynamic_nodes import DYNAMIC_NODE_COLUMNS, ligand_dynamic_nodes

COL = {c: i for i, c in enumerate(DYNAMIC_NODE_COLUMNS)}


def _pair_table(tmp_path, name="T.npz", *, ligand_atoms=(600, 600, 601), protein_atoms=(10, 11, 12)):
    path = tmp_path / name
    n = len(ligand_atoms)
    write_npz(
        path,
        protein_atom_index=np.array(protein_atoms, dtype=np.int64),
        ligand_atom_index=np.array(ligand_atoms, dtype=np.int64),
        protein_residue_index=np.arange(n, dtype=np.int64),
        dist_mean=np.array([3.0, 4.0, 5.0][:n], dtype=np.float32),
        dist_std=np.array([0.1, 0.3, 0.5][:n], dtype=np.float32),
        dist_q10=np.array([2.5, 3.5, 4.5][:n], dtype=np.float32),
        dist_q90=np.array([3.5, 4.5, 5.5][:n], dtype=np.float32),
        hbond_occupancy=np.array([0.8, 0.0, 0.0][:n], dtype=np.float32),
        **{
            "occupancy_4.0": np.array([1.0, 0.5, 0.0][:n], dtype=np.float32),
            "occupancy_4.5": np.array([1.0, 0.9, 0.2][:n], dtype=np.float32),
            "occupancy_5.0": np.array([1.0, 1.0, 0.6][:n], dtype=np.float32),
        },
    )
    return path


#: 노드 0,1 단백질 / 노드 2,3 리간드(전역 원자 600, 601) / 노드 4 리간드(602, 접촉 없음)
_NODE_ATOM = np.array([10, 11, 600, 601, 602], dtype=np.int64)
_NODE_ROLE = np.array([0, 0, 1, 1, 1], dtype=np.int64)
#: AI3 전역 -> PDBbind 전역. 색인이 어긋난 상태를 일부러 쓴다.
_MAP = {600: 600, 601: 601, 602: 602}


def test_protein_nodes_are_never_observed(tmp_path):
    v, m, meta = ligand_dynamic_nodes(
        [_pair_table(tmp_path)], ai3_to_pdbbind=_MAP,
        node_atom_index=_NODE_ATOM, node_role=_NODE_ROLE,
    )
    assert meta["status"] == "ok"
    assert not m[_NODE_ROLE == 0].any(), "단백질 원자는 이을 수 없으므로 전부 미관측이어야 한다"
    assert (v[_NODE_ROLE == 0] == 0).all()


def test_contacting_ligand_atom_is_fully_observed(tmp_path):
    v, m, _meta = ligand_dynamic_nodes(
        [_pair_table(tmp_path)], ai3_to_pdbbind=_MAP,
        node_atom_index=_NODE_ATOM, node_role=_NODE_ROLE,
    )
    node = 2                                  # 원자 600: 쌍표에 2행
    assert m[node].all()
    assert v[node, COL["md_n_partners"]] == 2.0
    assert v[node, COL["md_dist_min"]] == 3.0
    assert v[node, COL["md_dist_mean"]] == 3.5
    assert np.isclose(v[node, COL["md_dist_std_mean"]], 0.2)
    assert v[node, COL["md_hbond_max"]] == 0.8
    assert np.isclose(v[node, COL["md_hbond_sum"]], 0.8)
    assert np.isclose(v[node, COL["md_occ_sum_4.0"]], 1.5)
    assert v[node, COL["md_occ_max_4.5"]] == 1.0


def test_no_contact_means_observed_zero_count_but_unknown_distance(tmp_path):
    """★ 핵심 규약. 컷오프 안에 아무것도 없었다는 것은 사실이지만,
    파트너가 없으면 거리는 존재하지 않는다."""
    _v, m, meta = ligand_dynamic_nodes(
        [_pair_table(tmp_path)], ai3_to_pdbbind=_MAP,
        node_atom_index=_NODE_ATOM, node_role=_NODE_ROLE,
    )
    node = 4                                  # 원자 602: 쌍표에 없음
    assert m[node, COL["md_n_partners"]], "접촉 수 0 은 관측된 사실이다"
    assert m[node, COL["md_occ_sum_4.5"]], "점유 0 도 관측된 사실이다"
    assert not m[node, COL["md_dist_min"]], "거리는 미관측이어야 한다"
    assert not m[node, COL["md_dist_std_mean"]]
    assert not m[node, COL["md_hbond_max"]]
    assert not m[node, COL["md_occ_max_4.5"]], "최대값은 파트너가 있어야 정의된다"
    assert meta["n_ligand_nodes_mapped"] == 3
    assert meta["n_ligand_nodes_with_contact"] == 2


def test_missing_atom_map_gives_all_unknown(tmp_path):
    v, m, meta = ligand_dynamic_nodes(
        [_pair_table(tmp_path)], ai3_to_pdbbind={},
        node_atom_index=_NODE_ATOM, node_role=_NODE_ROLE,
    )
    assert meta["status"] == "no_atom_map"
    assert not m.any() and (v == 0).all()


def test_missing_pair_table_gives_all_unknown(tmp_path):
    v, m, meta = ligand_dynamic_nodes(
        [tmp_path / "absent.npz"], ai3_to_pdbbind=_MAP,
        node_atom_index=_NODE_ATOM, node_role=_NODE_ROLE,
    )
    assert meta["status"] == "no_pair_table"
    assert not m.any() and (v == 0).all()


def test_unmapped_pair_rows_are_counted_not_silently_dropped(tmp_path):
    """대응에 없는 리간드 원자가 쌍표에 있으면 센다. 조용히 버리면 안 된다."""
    path = _pair_table(tmp_path, ligand_atoms=(600, 999, 999), protein_atoms=(10, 11, 12))
    _v, _m, meta = ligand_dynamic_nodes(
        [path], ai3_to_pdbbind=_MAP, node_atom_index=_NODE_ATOM, node_role=_NODE_ROLE,
    )
    assert meta["n_pair_rows_unmapped"] == 2


def test_replicas_are_averaged_per_pair(tmp_path):
    """복제본 2개에서 같은 쌍은 평균되고, 본 복제본 수가 남는다."""
    a = _pair_table(tmp_path, "A.npz", ligand_atoms=(600,), protein_atoms=(10,))
    b = _pair_table(tmp_path, "B.npz", ligand_atoms=(600,), protein_atoms=(10,))
    v, _m, _meta = ligand_dynamic_nodes(
        [a, b], ai3_to_pdbbind=_MAP, node_atom_index=_NODE_ATOM, node_role=_NODE_ROLE,
    )
    node = 2
    assert v[node, COL["md_n_partners"]] == 1.0, "같은 쌍은 하나로 합쳐진다"
    assert v[node, COL["md_replicas_mean"]] == 2.0
