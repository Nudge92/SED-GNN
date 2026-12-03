"""리간드 원자 대응: 양성 대조, 순서 무관 복원, 거부 경로.

★ 이 파일이 왜 있나. 원래 쌍표를 원자 **색인**으로 정적 그래프 에지에 붙이고
있었다. 두 계의 색인이 달라 실데이터에서 11,057개 에지 중 0개가 맞았고,
오프셋이 조금만 달랐으면 엉뚱한 원자에 조용히 붙었을 것이다. 여기서 검사하는
것은 "색인이 어긋나 있어도 대응을 복원하는가" 다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest

from sedgnn.features.ligand_atom_map import (
    heavy_ligand_graph,
    match_heavy_ligand,
    self_match_control,
)


@dataclass
class FakeTopo:
    """``heavy_ligand_graph`` / ``match_heavy_ligand`` 가 쓰는 속성만."""

    elements: np.ndarray
    ligand_idx: np.ndarray
    ligand_bond_index: np.ndarray
    reference_coords: np.ndarray


def _chain(elements, coords, *, offset: int, extra_protein: int = 0):
    """사슬 분자 하나. 결합 색인은 리간드 **국소** 색인(0..n-1)이다."""
    n = len(elements)
    total = offset + n + extra_protein
    el = np.array(["C"] * total, dtype=object)
    xyz = np.zeros((total, 3), dtype=float)
    for i, (e, c) in enumerate(zip(elements, coords)):
        el[offset + i] = e
        xyz[offset + i] = c
    bonds = np.array([[i, i + 1] for i in range(n - 1)], dtype=np.int32)
    return FakeTopo(
        elements=el,
        ligand_idx=np.arange(offset, offset + n, dtype=np.int64),
        ligand_bond_index=bonds,
        reference_coords=xyz,
    )


# 비대칭 사슬: O-C-C-N-C. 양 끝이 다르므로 자기동형사상은 1개뿐이어야 한다.
_ELEMENTS = ["O", "C", "C", "N", "C"]
_COORDS = [(0.0, 0, 0), (1.5, 0, 0), (3.0, 0, 0), (4.5, 0, 0), (6.0, 0, 0)]


def test_positive_control_finds_identity_and_requires_bonds():
    topo = _chain(_ELEMENTS, _COORDS, offset=100)
    info = self_match_control(topo)
    assert info["n_heavy"] == 5
    assert info["n_bonds"] == 4
    assert info["n_automorphisms"] == 1          # 비대칭 사슬

    # 결합이 사라지면 대조가 실패해야 한다 — 이게 실제로 통과했던 버그다
    broken = _chain(_ELEMENTS, _COORDS, offset=100)
    broken.ligand_bond_index = np.zeros((0, 2), dtype=np.int32)
    with pytest.raises(AssertionError, match="결합이 0개"):
        self_match_control(broken)


def test_bond_index_is_local_not_global():
    """국소/전역을 섞으면 결합이 전부 버려진다. 폭을 직접 확인한다."""
    topo = _chain(_ELEMENTS, _COORDS, offset=500)
    _mol, glob, n_bonds = heavy_ligand_graph(topo)
    assert glob.tolist() == list(range(500, 505))   # 전역 색인은 500번대
    assert n_bonds == 4                             # 결합은 국소 색인으로 읽혀 살아남았다


def test_recovers_correspondence_when_order_differs():
    """AI3 쪽 원자 순서를 뒤집고 색인도 옮겨도 대응이 복원되어야 한다."""
    pdb = _chain(_ELEMENTS, _COORDS, offset=581)
    rev = list(reversed(_ELEMENTS))
    rev_xyz = list(reversed(_COORDS))
    ai3 = _chain(rev, rev_xyz, offset=4138)

    res = match_heavy_ligand(pdb, ai3)
    assert res.ok, res.status
    assert res.n_heavy == 5
    assert not res.identity_order          # 색인 순서로는 맞지 않는다
    assert res.rmsd_internal < 1e-6        # 같은 분자, 같은 형태

    # PDBbind 원자 i 는 AI3 의 반대쪽 끝에 대응해야 한다
    pairs = dict(zip(res.pdbbind_global.tolist(), res.ai3_global.tolist()))
    assert pairs[581] == 4142              # O  -> 뒤집힌 쪽 마지막
    assert pairs[585] == 4138              # 끝 C -> 뒤집힌 쪽 처음
    # 원소가 실제로 일치하는지 (대응이 맞는지의 직접 검사)
    for p, a in pairs.items():
        assert str(pdb.elements[p]) == str(ai3.elements[a])


def test_rejects_atom_count_mismatch():
    pdb = _chain(_ELEMENTS, _COORDS, offset=0)
    ai3 = _chain(_ELEMENTS[:4], _COORDS[:4], offset=0)
    assert match_heavy_ligand(pdb, ai3).status == "atom_count_differs"


def test_rejects_different_elements():
    pdb = _chain(_ELEMENTS, _COORDS, offset=0)
    ai3 = _chain(["S", "C", "C", "N", "C"], _COORDS, offset=0)
    assert match_heavy_ligand(pdb, ai3).status == "element_multiset_differs"


def test_rejects_different_connectivity():
    pdb = _chain(_ELEMENTS, _COORDS, offset=0)
    ai3 = _chain(_ELEMENTS, _COORDS, offset=0)
    # 같은 원소인데 연결을 별 모양으로 바꾼다 -> 동형사상 없음
    ai3.ligand_bond_index = np.array([[0, 1], [0, 2], [0, 3], [0, 4]], dtype=np.int32)
    assert match_heavy_ligand(pdb, ai3).status == "no_isomorphism"


def test_rejects_when_geometry_disagrees():
    """원소도 연결도 같지만 형태가 전혀 다르면 거부한다."""
    pdb = _chain(_ELEMENTS, _COORDS, offset=0)
    squashed = [(x * 0.2, 0, 0) for x, _, _ in _COORDS]
    ai3 = _chain(_ELEMENTS, squashed, offset=0)
    res = match_heavy_ligand(pdb, ai3, max_internal_rmsd=0.5)
    assert res.status == "internal_rmsd_too_large"
    assert not res.ok


def test_hydrogens_are_excluded():
    """수소를 세면 AMBER 양성자화 차이로 원자 수가 어긋난다. 중원자만 봐야 한다."""
    el = _ELEMENTS + ["H", "H"]
    xyz = _COORDS + [(0.0, 1.0, 0), (1.5, 1.0, 0)]
    pdb = _chain(el, xyz, offset=0)
    _mol, glob, _nb = heavy_ligand_graph(pdb)
    assert len(glob) == 5                      # 수소 2개는 빠졌다
    # 수소 개수가 다른 상대와도 중원자 대응은 성립한다
    ai3 = _chain(_ELEMENTS + ["H"], _COORDS + [(0.0, 1.0, 0)], offset=200)
    assert match_heavy_ligand(pdb, ai3).ok
