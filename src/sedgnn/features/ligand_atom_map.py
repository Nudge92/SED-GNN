"""리간드 원자 대응: PDBbind 결정구조 <-> AI3 MD 계.

★ 색인으로 잇는 것은 불가능하다. 실측했다(표본 50개, 중원자 기준):

  * 중원자 **수**는 50/50 일치한다. 궤적 검증(``ai3_traj.verify_against_pdbbind``)
    이 이미 정확한 일치를 요구하기 때문이다.
  * 그런데 원자 **순서**는 0/50 일치한다. 1a28 리간드는 PDBbind 가
    ``CCCOCCCCCCCCCCCCCCCCCOC`` 순서, AI3 는 ``OOCCCCCCCCCCCCCCCCCCCCC`` 순서다.
  * 색인으로 이으면 1a28 의 에지 11,057개 중 **0개**가 맞았다. 0 이라 안전해
    보이지만 운이 좋았을 뿐이다. 오프셋이 달랐다면 **엉뚱한 원자에 조용히**
    MD 통계가 붙었을 것이고, 그게 바로 명세서가 금지한 잘못된 MD 매핑이다.

그래서 분자 그래프 동형사상으로 잇는다. 두 가지를 의도적으로 버린다.

**수소.** AMBER 가 매긴 양성자화와 PDBbind 파일의 수소가 달라 전체 원자 수가
30/50 에서 어긋난다. 중원자만 쓰면 50/50 맞는다.

**결합 차수.** AI3 쪽 결합은 공유결합 반지름 추정값이다(궤적 PDB 에 CONECT 가
없다). 추정 차수로 맞추면 맞지 않는 쪽이 생긴다.

이 둘을 버리면 대칭 때문에 대응이 여럿 나온다(실측 중앙값 6개, 수소를 넣으면
864개였다). 분자 내부 거리행렬로 고른다. 1위와 2위의 차가 작으면 그 둘은
물리적으로 같은 원자이므로 어느 쪽을 골라도 같다(실측: 모호한 43개 중 29개가
0.05 A 미만).

근거 파일: ``artifacts/reports/ligand_atom_correspondence_probe3.csv``
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

#: 동형사상 열거 상한. 넘으면 모호성이 과하다고 보고 기록한다.
MAX_MATCHES = 2000
#: 내부거리 RMSD 가 이보다 크면 같은 분자의 같은 형태로 보지 않고 거부한다.
MAX_INTERNAL_RMSD = 2.5
#: 1-2위 차가 이보다 작으면 두 대응은 물리적으로 동등하다고 본다.
EQUIVALENT_GAP = 0.05


def _is_hydrogen(element: Any) -> bool:
    return str(element).strip().upper() in ("H", "D", "T")


@dataclass
class AtomMapResult:
    """PDBbind 전역 원자색인 <-> AI3 전역 원자색인 (중원자, 짝지어진 순서)."""

    pdbbind_global: np.ndarray
    ai3_global: np.ndarray
    status: str
    n_heavy: int = 0
    n_matches: int = 0
    rmsd_internal: float = float("nan")
    rmsd_gap: float = float("nan")
    identity_order: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "n_heavy": int(self.n_heavy),
            "n_matches": int(self.n_matches),
            "rmsd_internal": float(self.rmsd_internal),
            "rmsd_gap": float(self.rmsd_gap),
            "identity_order": bool(self.identity_order),
            "ambiguity_physically_equivalent": bool(
                self.n_matches > 1 and np.isfinite(self.rmsd_gap) and self.rmsd_gap < EQUIVALENT_GAP
            ),
            **self.meta,
        }


def _flat_mol(elements, bonds, n_atoms: int) -> tuple[Chem.Mol, int]:
    """원소와 연결만 남긴 그래프. 차수도 방향성도 없다."""
    m = Chem.RWMol()
    for i in range(n_atoms):
        a = Chem.Atom(str(elements[i]).strip().capitalize())   # PDB 는 BR/CL 로 쓴다
        a.SetNoImplicit(True)
        m.AddAtom(a)
    seen: set[tuple[int, int]] = set()
    for u, v in bonds:
        u, v = int(u), int(v)
        if u == v or not (0 <= u < n_atoms and 0 <= v < n_atoms):
            continue
        key = (min(u, v), max(u, v))
        if key in seen:
            continue
        seen.add(key)
        m.AddBond(u, v, Chem.BondType.SINGLE)
    mol = m.GetMol()
    for a in mol.GetAtoms():
        a.SetIsAromatic(False)
    for b in mol.GetBonds():
        b.SetIsAromatic(False)
    return mol, len(seen)


def heavy_ligand_graph(topo) -> tuple[Chem.Mol, np.ndarray, int]:
    """(그래프, 중원자 전역색인, 결합 수).

    ``ligand_bond_index`` 는 리간드 **국소** 색인(0..n_ligand-1)이다. 이걸 전역
    색인으로 착각해 56개 결합이 전부 버려진 적이 있고, 그 결과 원자 없는 그래프
    끼리 원소만 맞춰 '동형사상 50/50 성공'이라는 무의미한 값이 나왔다.
    """
    li_all = np.asarray(topo.ligand_idx, dtype=np.int64)
    el_all = np.asarray(topo.elements)
    bonds_all = np.asarray(topo.ligand_bond_index).reshape(-1, 2)
    heavy_local = np.array([i for i, g in enumerate(li_all) if not _is_hydrogen(el_all[g])], dtype=np.int64)
    remap = {int(o): i for i, o in enumerate(heavy_local)}
    glob = li_all[heavy_local]
    bonds = [
        (remap[int(u)], remap[int(v)])
        for u, v in bonds_all
        if int(u) in remap and int(v) in remap
    ]
    mol, n_bonds = _flat_mol(el_all[glob], bonds, len(glob))
    return mol, glob, n_bonds


def self_match_control(topo) -> dict[str, Any]:
    """양성 대조: 자기 자신과 맞추면 항등 순열이 반드시 나와야 한다.

    ★ 이 대조가 없어서 '결합 0개인 그래프끼리 맞추고 성공' 을 한 번 통과시켰다.
    """
    mol, glob, n_bonds = heavy_ligand_graph(topo)
    if len(glob) == 0:
        raise AssertionError("대조 실패: 리간드 중원자가 0개다")
    if n_bonds == 0 and len(glob) > 1:
        raise AssertionError(
            f"대조 실패: 중원자 {len(glob)}개인데 결합이 0개다 — 국소/전역 색인을 또 섞었다"
        )
    matches = mol.GetSubstructMatches(mol, uniquify=False, maxMatches=MAX_MATCHES)
    if tuple(range(len(glob))) not in matches:
        raise AssertionError("대조 실패: 자기 자신과의 매칭에 항등 순열이 없다")
    return {"n_heavy": int(len(glob)), "n_bonds": int(n_bonds), "n_automorphisms": len(matches)}


def match_heavy_ligand(
    pdbbind_topo,
    ai3_topo,
    *,
    max_matches: int = MAX_MATCHES,
    max_internal_rmsd: float = MAX_INTERNAL_RMSD,
) -> AtomMapResult:
    """두 계의 리간드 중원자를 잇는다. 못 이으면 거부하고 사유를 남긴다."""
    empty = np.zeros(0, dtype=np.int64)
    pmol, pglob, pnb = heavy_ligand_graph(pdbbind_topo)
    amol, aglob, anb = heavy_ligand_graph(ai3_topo)
    meta = {"n_bonds_pdbbind": int(pnb), "n_bonds_ai3": int(anb)}

    if len(pglob) != len(aglob):
        return AtomMapResult(empty, empty, "atom_count_differs", len(pglob), meta=meta)
    pel = sorted(str(x).strip().capitalize() for x in np.asarray(pdbbind_topo.elements)[pglob])
    ael = sorted(str(x).strip().capitalize() for x in np.asarray(ai3_topo.elements)[aglob])
    if pel != ael:
        return AtomMapResult(empty, empty, "element_multiset_differs", len(pglob), meta=meta)

    matches = [
        m for m in amol.GetSubstructMatches(pmol, uniquify=False, maxMatches=max_matches)
        if len(set(m)) == len(pglob)
    ]
    if not matches:
        return AtomMapResult(empty, empty, "no_isomorphism", len(pglob), meta=meta)

    # 내부거리로 고른다. 좌표계가 달라도(평행이동/회전) 내부거리는 바뀌지 않는다.
    pc = np.asarray(pdbbind_topo.reference_coords)[pglob]
    ac = np.asarray(ai3_topo.reference_coords)[aglob]
    Dp = np.linalg.norm(pc[:, None, :] - pc[None, :, :], axis=-1)
    scored: list[tuple[float, tuple[int, ...]]] = []
    for m in matches:
        perm = np.asarray(m, dtype=np.int64)
        Da = np.linalg.norm(ac[perm][:, None, :] - ac[perm][None, :, :], axis=-1)
        scored.append((float(np.sqrt(np.mean((Dp - Da) ** 2))), tuple(m)))
    scored.sort(key=lambda t: t[0])
    best_rmsd, best = scored[0]
    gap = scored[1][0] - best_rmsd if len(scored) > 1 else float("nan")

    if not np.isfinite(best_rmsd) or best_rmsd > max_internal_rmsd:
        return AtomMapResult(
            empty, empty, "internal_rmsd_too_large", len(pglob),
            n_matches=len(matches), rmsd_internal=best_rmsd, rmsd_gap=gap, meta=meta,
        )

    perm = np.asarray(best, dtype=np.int64)
    return AtomMapResult(
        pdbbind_global=pglob.astype(np.int64),
        ai3_global=aglob[perm].astype(np.int64),
        status="ok",
        n_heavy=len(pglob),
        n_matches=len(matches),
        rmsd_internal=best_rmsd,
        rmsd_gap=gap,
        identity_order=bool(np.array_equal(perm, np.arange(len(pglob)))),
        meta=meta,
    )
