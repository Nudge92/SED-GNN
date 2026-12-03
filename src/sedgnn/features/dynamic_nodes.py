"""동적 노드 블록: MD 쌍 통계를 리간드 원자에 붙인다.

왜 에지가 아니라 노드인가 — 실측 때문이다.

``dynamic_graph.build_dynamic_graph`` 는 MD 통계를 계면 **에지**에 붙이도록
돼 있다. 그런데 그 join 은 원자 색인으로 하고, 색인은 두 계에서 다르다
(``ligand_atom_map`` 참조). 실측: 1a28 의 에지 11,057개 중 **0개** 매칭.

리간드 중원자는 그래프 동형사상으로 이을 수 있다(50/50). 단백질은 못 잇는다:
AI3 는 전원자 축소단위(3,818개), PDBbind 는 포켓 중원자(580개)이고, 정적 그래프
NPZ 에 잔기 색인이 없어 잔기 수준 대응도 만들 수 없다.

그래서 단백질 파트너를 **원자별로 집계**해 리간드 노드 특징으로 만든다.
얻는 것: 리간드 원자 하나하나의 접촉 수·최소거리·거리 변동(국소 유연성)·
수소결합 점유. 잃는 것: "어느 단백질 잔기와" 라는 정보. 이걸 얻으려면
featurize 를 다시 돌려 잔기 맵을 쓰고 AI3<->PDBbind 서열 정렬을 해야 한다.

마스크 규약 (교사가 값과 마스크를 함께 받는 이유)
    단백질 노드            : 전부 미관측. 원자를 못 이었으므로 모른다.
    접촉이 있는 리간드 원자: 전부 관측.
    접촉이 없는 리간드 원자: 접촉 **수는 관측된 0**, 거리는 **미관측**.
        쌍표는 컷오프 안의 후보쌍만 담는다. 빠졌다는 것은 컷오프 안에
        아무것도 없었다는 뜻이므로 개수 0 은 사실이다. 그러나 파트너가
        없으면 거리는 존재하지 않는다. 0 으로 채우면 "거리 0 A" 라는
        거짓이 된다.
    원자 대응 실패          : 전부 미관측.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .dynamic_graph import average_pair_tables

#: 쌍표의 occupancy_* 임계값. 고정해 두어야 모델 입력 폭이 시스템마다 흔들리지 않는다.
OCC_THRESHOLDS: tuple[str, ...] = ("4.0", "4.5", "5.0")

#: 거리·수소결합처럼 파트너가 있어야 정의되는 열
_PARTNER_REQUIRED: tuple[str, ...] = (
    "md_dist_min",
    "md_dist_mean",
    "md_dist_std_mean",
    "md_dist_q10_min",
    "md_dist_q90_max",
    "md_hbond_sum",
    "md_hbond_max",
    "md_replicas_mean",
)

#: 파트너가 없어도 0 이 참인 열
_ZERO_IS_TRUE: tuple[str, ...] = ("md_n_partners",) + tuple(
    f"md_occ_sum_{t}" for t in OCC_THRESHOLDS
)

DYNAMIC_NODE_COLUMNS: tuple[str, ...] = (
    ("md_n_partners",)
    + _PARTNER_REQUIRED
    + tuple(f"md_occ_sum_{t}" for t in OCC_THRESHOLDS)
    + tuple(f"md_occ_max_{t}" for t in OCC_THRESHOLDS)
)


def _agg(values: np.ndarray, how: str) -> float:
    v = values[np.isfinite(values)]
    if not len(v):
        return float("nan")
    return float({"min": v.min, "max": v.max, "mean": v.mean, "sum": v.sum}[how]())


def ligand_dynamic_nodes(
    pair_table_paths: Sequence[Any],
    *,
    ai3_to_pdbbind: dict[int, int],
    node_atom_index: np.ndarray,
    node_role: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """리간드 노드별 MD 요약과 그 마스크.

    ``ai3_to_pdbbind`` 가 비어 있으면(대응 실패) 전부 미관측으로 돌려준다.
    그래프는 그대로 쓸 수 있어야 한다 — 정적 전용 시스템은 오류가 아니다.
    """
    n_nodes = int(np.asarray(node_atom_index).shape[0])
    n_cols = len(DYNAMIC_NODE_COLUMNS)
    values = np.zeros((n_nodes, n_cols), dtype=np.float32)
    mask = np.zeros((n_nodes, n_cols), dtype=bool)
    meta: dict[str, Any] = {
        "n_nodes": n_nodes,
        "n_ligand_nodes": int(np.sum(np.asarray(node_role) == 1)),
        "n_ligand_nodes_mapped": 0,
        "n_ligand_nodes_with_contact": 0,
        "n_pair_rows": 0,
        "columns": list(DYNAMIC_NODE_COLUMNS),
    }
    if not ai3_to_pdbbind:
        meta["status"] = "no_atom_map"
        return values, mask, meta

    pair = average_pair_tables(list(pair_table_paths))
    if pair is None:
        meta["status"] = "no_pair_table"
        return values, mask, meta
    meta["n_pair_rows"] = int(len(pair["ligand_atom_index"]))

    # PDBbind 전역 원자색인 -> 그래프 노드
    atom_to_node: dict[int, int] = {}
    role = np.asarray(node_role).reshape(-1)
    for node, atom in enumerate(np.asarray(node_atom_index).reshape(-1).tolist()):
        if role[node] == 1:
            atom_to_node[int(atom)] = node

    # 쌍표 행을 리간드 원자별로 모은다 (쌍표의 리간드 색인은 AI3 전역)
    by_node: dict[int, list[int]] = {}
    unmapped = 0
    for i, ai3_atom in enumerate(pair["ligand_atom_index"].tolist()):
        pdb_atom = ai3_to_pdbbind.get(int(ai3_atom))
        if pdb_atom is None:
            unmapped += 1
            continue
        node = atom_to_node.get(int(pdb_atom))
        if node is None:
            unmapped += 1
            continue
        by_node.setdefault(node, []).append(i)
    meta["n_pair_rows_unmapped"] = unmapped

    col_of = {c: j for j, c in enumerate(DYNAMIC_NODE_COLUMNS)}
    zero_is_true_idx = [col_of[c] for c in _ZERO_IS_TRUE]

    # 대응된 모든 리간드 노드: 개수/점유 0 은 관측된 사실
    mapped_nodes = {
        atom_to_node[p] for p in ai3_to_pdbbind.values() if int(p) in atom_to_node
    }
    meta["n_ligand_nodes_mapped"] = len(mapped_nodes)
    for node in mapped_nodes:
        for j in zero_is_true_idx:
            mask[node, j] = True

    def _put(node: int, col: str, value: float) -> None:
        j = col_of[col]
        if np.isfinite(value):
            values[node, j] = value
            mask[node, j] = True

    for node, rows in by_node.items():
        idx = np.asarray(rows, dtype=np.int64)
        _put(node, "md_n_partners", float(len(idx)))
        if "dist_mean" in pair:
            d = pair["dist_mean"][idx]
            _put(node, "md_dist_min", _agg(d, "min"))
            _put(node, "md_dist_mean", _agg(d, "mean"))
        if "dist_std" in pair:
            _put(node, "md_dist_std_mean", _agg(pair["dist_std"][idx], "mean"))
        if "dist_q10" in pair:
            _put(node, "md_dist_q10_min", _agg(pair["dist_q10"][idx], "min"))
        if "dist_q90" in pair:
            _put(node, "md_dist_q90_max", _agg(pair["dist_q90"][idx], "max"))
        if "hbond_occupancy" in pair:
            h = pair["hbond_occupancy"][idx]
            _put(node, "md_hbond_sum", _agg(h, "sum"))
            _put(node, "md_hbond_max", _agg(h, "max"))
        if "n_replicas_seen" in pair:
            _put(node, "md_replicas_mean", _agg(pair["n_replicas_seen"][idx], "mean"))
        for t in OCC_THRESHOLDS:
            key = f"occupancy_{t}"
            if key in pair:
                o = pair[key][idx]
                _put(node, f"md_occ_sum_{t}", _agg(o, "sum"))
                _put(node, f"md_occ_max_{t}", _agg(o, "max"))

    meta["n_ligand_nodes_with_contact"] = len(by_node)
    meta["contact_fraction_of_mapped"] = (
        len(by_node) / len(mapped_nodes) if mapped_nodes else 0.0
    )
    meta["status"] = "ok"
    return values, mask, meta
