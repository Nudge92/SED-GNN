"""단백질 PDB + 리간드 SDF 한 쌍 → pKd 예측.

학습과 **같은 경로**를 쓴다
--------------------------
`features.static.static_features` · `features.ligand.ligand_feature_row` ·
`models.baselines.build_design_matrix` 를 그대로 호출한다. 간이 Feature 를 따로
만들면 "배포 모델"이 벤치마크 모델과 다른 것이 되고, 그러면 저장된 벤치마크
예측과 일치하는지 시험할 수도 없다.

★ 하나 다른 점 — **포켓 잘라내기**
PDBbind 는 **미리 잘린 포켓 PDB** 를 함께 배포하고 학습은 그 파일로 했다. 사용자가
주는 것은 보통 **단백질 전체** PDB 다. 그래서 전체를 받으면 리간드 중원자로부터
`pocket_cutoff` 안의 **잔기 전체**를 남겨 포켓을 만든다.

이것은 PDBbind 의 포켓 정의를 **근사**한 것이고, 근사 비용은 추측하지 않고
**측정한다** — `tests/unit/test_serving.py` 가 같은 복합체에 대해
(ㄱ) PDBbind 포켓 파일로 예측한 값이 저장된 벤치마크와 일치하는지,
(ㄴ) 전체 단백질 + 잘라내기가 그 값과 얼마나 다른지를 센다.

★ 입력 게이트 (2026-12-02 추가)
------------------------------
학습 준비는 입력을 세 관문으로 걸렀다 — 원소 어휘 23종(실측 29건 제외) ·
공유결합 의심 min_d < 1.85 Å(1,071건 제외) · 포켓 밖 min_d > 6.0 Å(1건 제외).
**추론 경로에는 그 관문이 없었다**: 학습이 버린 유형의 입력을 배포 모델이 조용히
받아 숫자를 냈다. 같은 관문을 여기 이식했고, 임계값과 원소 목록은
**학습 쪽 상수를 import** 한다(복붙하면 두 곳이 갈라진다).

거부는 예외로 죽는 대신 `GateReport` 로 돌려준다. 그리고 `Chem.MolToSmiles` 는
Fe/Co 유기금속에서 **힙을 깨고 프로세스를 죽일 수 있고 try/except 로 막을 수
없으므로**, 원소 게이트를 그 호출 **앞**에 두고 그래도 남는 위험은
`predict_complex_isolated()` 의 **별 프로세스 워커**로 격리한다.
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..data.adapters import pdb_io

# ★ 게이트 임계값·원소 목록은 **학습 쪽 상수를 그대로 import** 한다. 복사하면 두 곳이
#   갈라지고, 그게 바로 "학습은 Ru 를 버리는데 서빙은 받는다" 상태를 만든 원인이다.
#   `tests/unit/test_serving_gates.py` 가 두 모듈의 상수가 **같은 객체**인지 검사한다.
#   (`..data.adapters` 의 `__init__` 이 이미 `pdbbind` 를 import 하므로 새 비용은 없다)
from ..data.adapters.pdbbind import (  # noqa: F401
    COVALENT_DISTANCE,
    POCKET_MAX_DISTANCE,
    SUPPORTED_ELEMENTS,
)
from ..features import ligand as lig_mod
from ..features import static as static_mod
from ..features.md import Topology

#: 학습에 쓴 설정 (configs/base.yaml features). 바꾸면 모델 입력이 달라진다.
CONTACT_CUTOFFS = (4.0, 4.5, 5.0)
POCKET_CUTOFF = 8.0
COMPUTE_SASA = True
ECFP_BITS = 2048

#: 배포 모델 학습셋(배포 joblib 의 `train_systems` 2,410개)의 리간드 크기 **실측** 범위.
#: 2026-12-02 측정: `artifacts/features/pdbbind_all_r3/features.parquet` 의
#: `lig_mw` / `lig_n_heavy_atoms` 를 그 2,410개로 걸러 min/max.
#: ★ **거부 게이트가 아니다.** 학습은 크기로 버린 것이 없으므로 여기서 거부하면
#:   서빙이 학습보다 엄격해진다 — 경고로만 붙인다(사용자가 범위를 알 수 있게).
TRAIN_LIGAND_MW_RANGE = (88.1, 2496.0)
TRAIN_LIGAND_HEAVY_ATOM_RANGE = (6, 177)


@dataclass
class ComplexInput:
    protein_pdb: pathlib.Path
    ligand_sdf: pathlib.Path
    #: 이미 포켓만 담긴 PDB 라면 True — 잘라내지 않는다(PDBbind 포켓 파일 등)
    protein_is_pocket: bool = False
    name: str = "query"


@dataclass
class GateReport:
    """입력 게이트 판정. **거부가 예외로 죽지 않도록** 사유를 담아 돌려준다.

    `reason` 은 학습 쪽 `exclusions.parquet` 의 사유 문자열과 **같은 이름**을 쓴다
    (`unsupported_elements` · `covalent_ligand_suspected` · `ligand_not_in_pocket` ·
    `no_heavy_atoms`). 그러면 "학습이 버린 1,135건" 과 서빙 거부가 같은 축에서 센다.
    """

    ok: bool
    reason: str = ""
    detail: str = ""
    checks: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "reason": self.reason, "detail": self.detail,
                **{f"check_{k}": v for k, v in self.checks.items()}}


class InputGateRejected(ValueError):
    """학습 파이프라인이 **제외한 유형**의 입력.

    `ValueError` 의 하위 클래스로 둔다 — 기존 호출자(CLI·DEMO 앱·테스트)는
    `ValueError` 를 잡고 있으므로 계약이 깨지지 않고, 새 호출자는 `.report` 로
    구조화된 사유를 읽을 수 있다.
    """

    def __init__(self, report: "GateReport"):
        super().__init__(f"입력 게이트 거부 [{report.reason}] {report.detail}")
        self.report = report


class FeatureContractViolation(ValueError):
    """설계행렬의 **열 이름·순서**가 학습된 가중치와 다르다.

    XGBoost 는 열을 **위치로** 먹는다(`FittedModel.predict` 가 `dm.X` 를 그대로
    넘긴다). 열 수만 같고 순서가 다르면 **조용히 틀린 값**이 나온다 — 그래서
    개수 검사만으로는 부족하다.
    """

    def __init__(self, message: str, detail: dict[str, Any] | None = None):
        super().__init__(message)
        self.detail = detail or {}


@dataclass
class PredictionResult:
    system_id: str
    pKd: float
    Kd_molar: float
    Kd_human: str
    n_protein_atoms: int
    n_ligand_atoms: int
    n_pocket_residues: int
    smiles: str
    features: dict[str, float] = field(default_factory=dict)
    contributions: pd.DataFrame | None = None
    warnings: list[str] = field(default_factory=list)
    model_name: str = ""
    model_path: str = ""
    #: 통과한 게이트가 실제로 **무엇을 측정했는지**(min_d·임계값·원소). 게이트를 끄면 빈 dict.
    gate_checks: dict[str, Any] = field(default_factory=dict)

    def as_row(self) -> pd.DataFrame:
        base = {
            "system_id": self.system_id, "model": self.model_name,
            "pKd_predicted": self.pKd, "Kd_molar": self.Kd_molar,
            "Kd_readable": self.Kd_human, "smiles": self.smiles,
            "n_protein_atoms": self.n_protein_atoms,
            "n_ligand_atoms": self.n_ligand_atoms,
            "n_pocket_residues": self.n_pocket_residues,
            "warnings": " | ".join(self.warnings),
        }
        return pd.DataFrame([{**base, **self.features}])


# ------------------------------------------------------------------ 단위 변환
def pkd_to_kd(pkd: float) -> tuple[float, str]:
    """pKd → Kd (몰 농도) 와 사람이 읽는 문자열.

    pKd = -log10(Kd[M]) 이므로 Kd = 10^(-pKd).
    """
    kd = float(10.0 ** (-pkd))
    for unit, scale in (("M", 1.0), ("mM", 1e-3), ("µM", 1e-6), ("nM", 1e-9),
                        ("pM", 1e-12), ("fM", 1e-15)):
        if kd >= scale:
            return kd, f"{kd / scale:,.3g} {unit}"
    return kd, f"{kd:.3e} M"


# ------------------------------------------------------------------ 입력 게이트
def ligand_elements(mol: Any) -> list[str]:
    """리간드 원소 기호(대문자, 정렬). SMILES 를 거치지 않는다."""
    return sorted({a.GetSymbol().upper() for a in mol.GetAtoms()})


def element_gate(mol: Any) -> GateReport:
    """리간드 원소가 **학습 어휘**(`SUPPORTED_ELEMENTS` 23종) 안인가.

    ★ 이 검사는 `Chem.MolToSmiles` **앞**에 있어야 한다. 학습 어댑터가 같은 이유로
    같은 순서를 쓴다(`data/adapters/pdbbind.py` 의 "element gate runs BEFORE the
    SMILES writer on purpose"): canonical SMILES 쓰기가 유기금속에서 **프로세스를
    죽이는** 단계이므로, 어차피 버릴 원소는 그 단계에 **닿기 전에** 버린다.

    실측(학습): 이 게이트로 29건 제외 — RU 10 · AS 5 · IR 5 · RH 2 · V 2 · PT 2 ·
    TE 1 · RE 1 · BE 1 (`data/processed/pdbbind_all/exclusions.parquet`).
    """
    syms = ligand_elements(mol)
    bad = sorted(set(syms) - SUPPORTED_ELEMENTS)
    if bad:
        return GateReport(
            ok=False, reason="unsupported_elements", detail=",".join(bad),
            checks={"elements": syms, "unsupported": bad,
                    "supported_vocabulary_size": len(SUPPORTED_ELEMENTS)})
    return GateReport(ok=True, checks={"elements": syms})


def min_heavy_atom_distance(topo: Topology) -> float | None:
    """단백질 중원자 ↔ 리간드 중원자 **최소거리** [Å]. 중원자가 없으면 None.

    학습 어댑터와 **같은 양**을 센다(`pdbbind.py` 의 `min_d`): 수소를 뺀 좌표끼리의
    최소거리. 큰 포켓에서 메모리가 터지지 않게 블록으로 계산한다.
    """
    coords = topo.reference_coords
    if coords is None:
        return None
    coords = np.asarray(coords, dtype=float)
    p_idx, l_idx = topo.heavy_protein_idx, topo.heavy_ligand_idx
    if p_idx.size == 0 or l_idx.size == 0:
        return None
    lig = coords[l_idx]
    best = np.inf
    step = 4096
    for s in range(0, p_idx.size, step):
        d = np.linalg.norm(coords[p_idx[s:s + step]][:, None, :] - lig[None, :, :], axis=-1)
        best = min(best, float(d.min()))
    return best


def contact_distance_gate(topo: Topology) -> GateReport:
    """공유결합 의심 · 포켓 밖 — **학습과 같은 두 임계값**을 적용한다.

    `min_d < COVALENT_DISTANCE`(1.85 Å) → `covalent_ligand_suspected`
      (학습 실측 1,071건 제외. 공유결합 리간드는 애초에 범위 밖이다)
    `min_d > POCKET_MAX_DISTANCE`(6.0 Å) → `ligand_not_in_pocket`
      (학습 실측 1건 제외)

    ★ 임계값은 `data/adapters/pdbbind.py` 에서 import 한 상수다 — 여기 숫자를
    적어 두면 학습 쪽이 바뀔 때 조용히 갈라진다.
    """
    min_d = min_heavy_atom_distance(topo)
    if min_d is None:
        return GateReport(ok=False, reason="no_heavy_atoms",
                          detail="단백질 또는 리간드에 중원자가 없다",
                          checks={"n_protein": int(topo.n_protein),
                                  "n_ligand": int(topo.n_ligand)})
    checks = {"min_heavy_atom_distance": min_d,
              "covalent_threshold": COVALENT_DISTANCE,
              "pocket_max_threshold": POCKET_MAX_DISTANCE}
    if min_d < COVALENT_DISTANCE:
        return GateReport(ok=False, reason="covalent_ligand_suspected",
                          detail=f"min_d={min_d:.2f} < {COVALENT_DISTANCE} Å",
                          checks=checks)
    if min_d > POCKET_MAX_DISTANCE:
        return GateReport(ok=False, reason="ligand_not_in_pocket",
                          detail=f"min_d={min_d:.2f} > {POCKET_MAX_DISTANCE} Å",
                          checks=checks)
    return GateReport(ok=True, checks=checks)


def size_range_warnings(lig_feats: dict[str, Any]) -> list[str]:
    """학습셋 리간드 크기 범위를 벗어났으면 **경고**를 만든다(거부하지 않는다)."""
    out: list[str] = []
    mw = lig_feats.get("lig_mw")
    lo, hi = TRAIN_LIGAND_MW_RANGE
    if mw is not None and np.isfinite(float(mw)) and not (lo <= float(mw) <= hi):
        out.append(f"리간드 분자량 {float(mw):.1f} 이 학습셋 실측 범위 "
                   f"[{lo}, {hi}] 밖이다 — 외삽이므로 값을 믿지 말 것")
    n = lig_feats.get("lig_n_heavy_atoms")
    lo2, hi2 = TRAIN_LIGAND_HEAVY_ATOM_RANGE
    if n is not None and np.isfinite(float(n)) and not (lo2 <= float(n) <= hi2):
        out.append(f"리간드 중원자 수 {float(n):.0f} 이 학습셋 실측 범위 "
                   f"[{lo2}, {hi2}] 밖이다 — 외삽이므로 값을 믿지 말 것")
    return out


def check_feature_contract(fitted: Any, columns: list[str]) -> None:
    """설계행렬 열이 artifact 의 **열 이름 목록과 순서까지** 같은지 확인한다.

    이전에는 열 **개수**(`n_features_in_`)만 봤다. XGBoost 는 열을 위치로 먹으므로
    개수가 같고 순서가 다르면 **조용히 틀린 예측**이 나온다. 그리고 원래 있던
    `getattr(fitted, "feature_names", [])` 검사는 **죽은 코드**였다 — `FittedModel`
    에 그런 속성이 없어서(`columns` 다) 항상 빈 목록이었고 아무것도 못 잡았다.
    """
    expected = list(getattr(fitted, "columns", None)
                    or getattr(fitted, "feature_names", None) or [])
    if not expected:
        return                         # 열 목록을 모르는 옛 번들 → 개수 검사에 맡긴다
    got = list(columns)
    if got == expected:
        return
    first_bad = next((i for i, (a, b) in enumerate(zip(got, expected)) if a != b), None)
    detail = {
        "n_expected": len(expected), "n_got": len(got),
        "first_mismatch_index": first_bad,
        "expected_at_mismatch": expected[first_bad] if first_bad is not None else None,
        "got_at_mismatch": got[first_bad] if first_bad is not None else None,
        "missing_vs_artifact": sorted(set(expected) - set(got))[:10],
        "unexpected_vs_artifact": sorted(set(got) - set(expected))[:10],
        "same_set_different_order": sorted(got) == sorted(expected),
    }
    raise FeatureContractViolation(
        f"설계행렬 열이 학습 가중치와 다르다: 기대 {len(expected)}열 / 받음 {len(got)}열, "
        f"첫 불일치 index={first_bad} "
        f"(기대 {detail['expected_at_mismatch']!r} ≠ 받음 {detail['got_at_mismatch']!r}). "
        + ("열 집합은 같고 **순서만** 다르다 — XGBoost 는 열을 위치로 먹으므로 "
           "그대로 예측하면 조용히 틀린 값이 나온다." if detail["same_set_different_order"]
           else "열 집합 자체가 다르다."),
        detail)


def read_ligand(path: str | pathlib.Path, *, element_gate_on: bool = True) -> tuple[Any, str]:
    """리간드를 **학습 어댑터와 같은 대체 순서**로 읽는다.

    PDBbind 리간드 파일은 변환물이라 일부가 RDKit 의 엄격 sanitize 를 통과하지
    못한다(방향족 질소 원자가가 흔한 원인). 어댑터는 엄격 → 완화 → MOL2 순서로
    시도하고 **어떤 경로로 읽혔는지 기록**한다. 서빙이 다른 순서를 쓰면 같은 파일에서
    다른 SMILES → 다른 ECFP4 → **다른 예측**이 나온다.
    실측(2026-12-01): 서빙이 SDF 엄격만 쓰던 동안 25개 중 2개가 KekulizeException 으로
    실패하고 5개가 벤치마크와 0.006~0.051 어긋났다.
    """
    from rdkit import Chem

    path = pathlib.Path(path)
    cands: list[tuple[str, pathlib.Path, bool]] = []
    if path.exists():
        cands += [(f"{path.suffix.lstrip('.')}_strict", path, True),
                  (f"{path.suffix.lstrip('.')}_relaxed", path, False)]
    alt = path.with_suffix(".mol2")
    if alt.exists() and alt != path:
        cands += [("mol2_strict", alt, True), ("mol2_relaxed", alt, False)]
    last = "ligand_unreadable"
    for label, p, strict in cands:
        try:
            if p.suffix.lower() == ".mol2":
                mol = Chem.MolFromMol2File(str(p), removeHs=False, sanitize=strict)
            else:
                mol = Chem.MolFromMolFile(str(p), removeHs=False, sanitize=strict)
        except Exception:
            mol = None
        if mol is None:
            last = f"{label}_failed"
            continue
        if not strict:
            try:
                mol.UpdatePropertyCache(strict=False)
                flags = (Chem.SanitizeFlags.SANITIZE_ALL
                         ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
                         ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE)
                Chem.SanitizeMol(mol, sanitizeOps=flags, catchErrors=True)
                Chem.SetAromaticity(mol, Chem.AromaticityModel.AROMATICITY_RDKIT)
            except Exception:
                last = f"{label}_sanitize_failed"
                continue
        if mol.GetNumConformers() == 0:
            last = f"{label}_no_conformer"
            continue
        # ★★ 원소 게이트는 `MolToSmiles` **앞**이다. 그 호출이 Fe/Co 유기금속에서
        #    힙을 깨고 프로세스를 죽이는 단계이고, 그건 try/except 로 막을 수 없다.
        #    다음 후보로 `continue` 하지 않고 **즉시 끝낸다** — 같은 파일의 원소 집합은
        #    어떤 읽기 경로에서도 같으므로, 계속하면 똑같이 크래시 지점에 닿는다.
        if element_gate_on:
            g = element_gate(mol)
            if not g.ok:
                return None, f"{g.reason}:{g.detail}"
        try:
            Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)
        except Exception:
            last = f"{label}_smiles_failed"
            continue
        return mol, label
    return None, last


def check_is_3d(mol: Any, where: str = "리간드 SDF") -> np.ndarray:
    """3차원 좌표인지 확인하고 좌표를 돌려준다.

    ★ `GetNumConformers() > 0` 만으로는 부족하다 — RDKit 은 2차원 구조에도
    z=0 인 conformer 를 만들어 주므로 검사를 통과한다. 그 상태로 진행하면
    포켓이 비어 Feature 열 수가 달라지고, **XGBoost 안쪽에서** "shape mismatch"
    로 깨진다(사용자가 원인을 알 수 없는 오류). 여기서 막는다.
    """
    if mol.GetNumConformers() == 0:
        raise ValueError(f"{where} 에 3차원 좌표(conformer)가 없다 — "
                         "결합 자세가 포함된 SDF 가 필요하다")
    conf = mol.GetConformer()
    xyz = np.asarray(conf.GetPositions(), dtype=float)
    if xyz.shape[0] < 2:
        return xyz
    spread = xyz.max(axis=0) - xyz.min(axis=0)
    if not bool(getattr(conf, "Is3D", lambda: True)()) or spread[2] < 1e-6:
        raise ValueError(
            f"{where} 가 **2차원 구조**다(z 좌표가 전부 같다). 이 모델은 결합 자세가 "
            "들어 있는 3차원 SDF 를 받는다 — 도킹이나 결정구조에서 얻은 포즈가 필요하다")
    if float(np.abs(xyz).max()) < 1e-9:
        raise ValueError(f"{where} 의 좌표가 전부 0 이다 — 유효한 포즈가 아니다")
    return xyz


# ------------------------------------------------------------------ 포켓 잘라내기
def cut_pocket(
    protein_pdb: str | pathlib.Path,
    ligand_coords: np.ndarray,
    cutoff: float = POCKET_CUTOFF,
    out_path: str | pathlib.Path | None = None,
) -> tuple[pathlib.Path, int, int]:
    """리간드에서 `cutoff` 안에 든 원자를 가진 **잔기 전체**를 남긴다.

    잔기 단위로 남기는 이유: 원자 단위로 자르면 잔기가 쪼개져 `residue_index` 기반
    집계(포켓 잔기 수·조성)가 틀린다. PDBbind 포켓도 잔기 단위다.
    """
    protein_pdb = pathlib.Path(protein_pdb)
    lines = protein_pdb.read_text(errors="replace").splitlines()
    keep_keys: set[tuple[str, str, str]] = set()
    atoms: list[tuple[tuple[str, str, str], np.ndarray]] = []
    for ln in lines:
        if not ln.startswith(("ATOM", "HETATM")):
            continue
        try:
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
        except ValueError:
            continue
        key = (ln[21:22], ln[22:27].strip(), ln[17:20].strip())   # 체인·잔기번호·잔기명
        atoms.append((key, xyz))
    if not atoms:
        raise ValueError(f"{protein_pdb.name}: ATOM/HETATM 레코드를 찾지 못했다")
    coords = np.stack([a[1] for a in atoms])
    lig = np.asarray(ligand_coords, dtype=float)
    # 블록으로 나눠 거리 계산 (큰 단백질에서 메모리 폭발 방지)
    near = np.zeros(len(coords), dtype=bool)
    step = 4096
    for s in range(0, len(coords), step):
        d = np.linalg.norm(coords[s:s + step, None, :] - lig[None, :, :], axis=-1)
        near[s:s + step] = (d <= cutoff).any(axis=1)
    for (key, _), ok in zip(atoms, near):
        if ok:
            keep_keys.add(key)
    out = pathlib.Path(out_path) if out_path else protein_pdb.with_name(
        protein_pdb.stem + "_pocket_cut.pdb")
    kept = 0
    with out.open("w") as fh:
        for ln in lines:
            if ln.startswith(("ATOM", "HETATM")):
                key = (ln[21:22], ln[22:27].strip(), ln[17:20].strip())
                if key in keep_keys:
                    fh.write(ln + "\n")
                    kept += 1
            elif ln.startswith(("TER", "END")):
                continue
        fh.write("END\n")
    return out, kept, len(keep_keys)


# ------------------------------------------------------------------ Topology
def _raise_for_ligand_read_failure(how: str) -> None:
    """`read_ligand` 실패 사유를 **게이트 거부**와 **읽기 실패**로 가른다."""
    if how.startswith("unsupported_elements"):
        bad = how.split(":", 1)[1] if ":" in how else ""
        raise InputGateRejected(GateReport(
            ok=False, reason="unsupported_elements", detail=bad,
            checks={"unsupported": [x for x in bad.split(",") if x],
                    "supported_vocabulary_size": len(SUPPORTED_ELEMENTS),
                    "note": "학습 준비가 같은 기준으로 29건을 제외했다"}))
    raise ValueError(f"리간드를 읽지 못했다 ({how}) — SDF/MOL2 형식과 3차원 좌표를 확인")


def build_topology(protein_pocket_pdb: str | pathlib.Path,
                   ligand_sdf: str | pathlib.Path,
                   *, gates: bool = True) -> tuple[Topology, Any, list[str]]:
    """학습 때와 같은 방식으로 Topology 를 만든다(어댑터 코드와 같은 규칙)."""
    from rdkit import Chem

    warnings: list[str] = []
    pocket = pdb_io.read_pdb_atoms(protein_pocket_pdb, keep_waters=False, keep_hetatm=True)
    if not len(pocket):
        raise ValueError("포켓에 원자가 없다 — 리간드 좌표와 단백질이 같은 공간에 있는지 확인")
    mol, how = read_ligand(ligand_sdf, element_gate_on=gates)
    if mol is None:
        _raise_for_ligand_read_failure(how)
    if how != "sdf_strict":
        warnings.append(
            f"리간드를 완화된 경로로 읽었다({how}). 학습 파이프라인도 같은 대체 경로를 "
            "쓰지만, 엄격 읽기와 원자 유형이 다를 수 있다")
    check_is_3d(mol)
    # ★ 수소를 **제거하지 않는다.** 학습 어댑터가 제거하지 않기 때문이다
    #   (SMILES 를 만들 때만 제거한다). 제거하면 donor 판정이 달라져
    #   `st_n_hbonds` 가 바뀐다 — 실측으로 1 vs 3 이 나왔고 예측이 0.006~0.051
    #   어긋났다. 서빙이 학습과 **다른 전처리**를 쓰면 벤치마크 숫자가 앱에
    #   적용되지 않는다.
    mol_noh = mol
    lig_xyz = np.asarray(mol_noh.GetConformer().GetPositions(), dtype=float)
    lig_elements = np.asarray([a.GetSymbol().upper() for a in mol_noh.GetAtoms()], dtype="<U2")
    donor, acceptor = [], []
    for atom in mol_noh.GetAtoms():
        sym = atom.GetSymbol().upper()
        donor.append(sym in ("N", "O", "S") and atom.GetTotalNumHs(includeNeighbors=True) > 0)
        acceptor.append(sym in ("N", "O", "F"))
    bonds = np.asarray([(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
                        for b in mol_noh.GetBonds()], dtype=np.int32).reshape(-1, 2)
    topo = Topology(
        elements=np.concatenate([pocket.elements.astype(str), lig_elements.astype(str)]),
        n_protein=len(pocket),
        n_ligand=int(mol_noh.GetNumAtoms()),
        residue_index=pocket.residue_index,
        residue_name=pocket.residue_names.astype(str),
        protein_is_donor=pocket.is_donor,
        protein_is_acceptor=pocket.is_acceptor,
        protein_is_backbone=pocket.is_backbone,
        ligand_is_donor=np.asarray(donor, dtype=bool),
        ligand_is_acceptor=np.asarray(acceptor, dtype=bool),
        ligand_bond_index=bonds,
        ligand_partial_charge=None,
        charges_verified=False,
        reference_coords=np.vstack([pocket.coords, lig_xyz]),
    )
    return topo, mol_noh, warnings


# ------------------------------------------------------------------ 모델
def load_model(model_path: str | pathlib.Path) -> dict[str, Any]:
    import joblib

    model_path = pathlib.Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"학습된 모델이 없다: {model_path}")
    bundle = joblib.load(model_path)
    if "fitted" not in bundle:
        raise ValueError(f"{model_path.name}: 'fitted' 키가 없다 — 모델 파일이 맞는지 확인")
    return bundle


# ------------------------------------------------------------------ 예측
def predict_complex(
    inp: ComplexInput,
    model_path: str | pathlib.Path,
    *,
    with_contributions: bool = True,
    work_dir: str | pathlib.Path | None = None,
    gates: bool = True,
) -> PredictionResult:
    """PDB + SDF → pKd. 학습과 같은 Feature 경로를 쓴다.

    `gates=True`(기본) 이면 학습 준비와 **같은 세 관문**을 적용하고, 거부는
    `InputGateRejected`(= `ValueError` 하위)로 올린다. 예외로 받고 싶지 않으면
    `predict_complex_isolated()` 를 쓴다 — 거부를 `SafeOutcome` 으로 돌려준다.

    `gates=False` 는 **게이트 자체를 재는 용도**(대조 실험)로만 쓴다. 이 경로는
    Fe/Co 유기금속 입력에서 RDKit 이 프로세스를 죽일 수 있다.
    """
    from rdkit import Chem

    from ..models.baselines import build_design_matrix

    warnings: list[str] = []
    work = pathlib.Path(work_dir) if work_dir else inp.protein_pdb.parent

    # 1) 리간드를 먼저 읽어 좌표를 얻는다(포켓을 자르려면 필요)
    #    ★ 원소 게이트가 이 안에서 `MolToSmiles` 앞에 걸린다
    pm, how0 = read_ligand(inp.ligand_sdf, element_gate_on=gates)
    if pm is None:
        _raise_for_ligand_read_failure(how0)
    lig_xyz0 = check_is_3d(pm)

    # 2) 포켓 준비
    if inp.protein_is_pocket:
        pocket_pdb = inp.protein_pdb
        n_res_kept = -1
    else:
        pocket_pdb, n_atoms_kept, n_res_kept = cut_pocket(
            inp.protein_pdb, lig_xyz0, POCKET_CUTOFF,
            out_path=work / f"{inp.name}_pocket_cut.pdb")
        if n_atoms_kept == 0:
            raise ValueError(
                f"리간드에서 {POCKET_CUTOFF} Å 안에 단백질 원자가 없다 — "
                "두 파일의 좌표계가 다르거나(도킹 전 구조) 리간드가 결합 자리에 없다")
        warnings.append(
            f"단백질 전체를 받아 리간드 {POCKET_CUTOFF} Å 안의 잔기 {n_res_kept}개만 "
            "남겼다. 학습은 PDBbind 가 배포한 포켓 파일로 했으므로 이것은 **근사**다")

    # 3) Topology → 정적 Feature (학습과 같은 함수)
    topo, mol, w = build_topology(pocket_pdb, inp.ligand_sdf, gates=gates)
    warnings += w

    # 3b) ★ 접촉거리 게이트 — 학습 준비가 1,071 + 1 건을 버린 그 기준 그대로.
    #     Topology 가 생긴 **직후**에 둔다: 그래야 min_d 를 학습과 같은 좌표
    #     (포켓 PDB 중원자 ↔ 리간드 중원자)에서 센다.
    gate_checks: dict[str, Any] = {}
    if gates:
        g = contact_distance_gate(topo)
        gate_checks = dict(g.checks)
        if not g.ok:
            raise InputGateRejected(g)

    st, st_meta = static_mod.static_features(
        topo, contact_cutoffs=CONTACT_CUTOFFS, pocket_cutoff=POCKET_CUTOFF,
        compute_sasa=COMPUTE_SASA)
    warnings += [str(n) for n in st_meta.get("notes", [])]

    # 4) 리간드 Feature + ECFP4 (학습과 같은 함수)
    #    ★ 여기 `MolToSmiles` 는 원소 게이트를 통과한 분자에만 닿는다(위 1단계).
    smiles = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)
    lig_feats, bits = lig_mod.ligand_feature_row(smiles, n_bits=ECFP_BITS)
    if gates:
        warnings += size_range_warnings(lig_feats)

    # 5) 설계 행렬 (학습과 같은 함수) → 예측
    bundle = load_model(model_path)
    fitted = bundle["fitted"]
    sid = inp.name
    row = {**st, **lig_feats, "has_static": True}
    frame = pd.DataFrame([row], index=[sid])
    ecfp = {sid: bits} if getattr(fitted.spec, "use_ecfp", False) else None
    dm = build_design_matrix(frame, fitted.spec, ecfp)
    # ★ 열 이름 + **순서**까지 맞는지. 개수만 보던 검사의 빈틈을 메운다.
    check_feature_contract(fitted, list(dm.columns))
    expected = _expected_n_features(fitted)
    if expected is not None and dm.X.shape[1] != expected:
        raise ValueError(
            f"입력 Feature 수가 모델 기대와 다르다: {dm.X.shape[1]} vs {expected}. "
            "구조에서 일부 Feature 를 계산할 수 없었다는 뜻이다 — 포켓이 비었거나 "
            "리간드 좌표가 단백질과 다른 공간에 있는지 확인할 것")
    pkd = float(np.asarray(fitted.predict(dm)).ravel()[0])
    kd, human = pkd_to_kd(pkd)

    contrib = None
    if with_contributions:
        try:
            contrib = _contributions(fitted, dm)
        except Exception as exc:                        # 기여도는 있으면 좋은 것
            warnings.append(f"기여도 계산 실패: {type(exc).__name__}: {exc}")

    n_pocket_res = int(len(np.unique(topo.residue_index))) if n_res_kept < 0 else n_res_kept
    return PredictionResult(
        system_id=sid, pKd=pkd, Kd_molar=kd, Kd_human=human,
        n_protein_atoms=int(topo.n_protein), n_ligand_atoms=int(topo.n_ligand),
        n_pocket_residues=n_pocket_res, smiles=smiles,
        features={k: float(v) for k, v in row.items()
                  if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool)},
        contributions=contrib, warnings=warnings,
        model_name=str(getattr(fitted.spec, "name", "unknown")),
        model_path=str(model_path),
        gate_checks=gate_checks,
    )


# ------------------------------------------------- 워커 격리 (A2: 프로세스 사망 방지)
@dataclass
class SafeOutcome:
    """격리 실행 결과. **성공이든 실패든 부모 프로세스는 살아 있다.**"""

    ok: bool
    result: PredictionResult | None = None
    reason: str = ""
    detail: str = ""
    gate: GateReport | None = None
    exception_type: str = ""
    worker_exitcode: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "reason": self.reason, "detail": self.detail,
                "exception_type": self.exception_type,
                "worker_exitcode": self.worker_exitcode,
                "pKd": None if self.result is None else float(self.result.pKd),
                "gate": None if self.gate is None else self.gate.as_dict()}


def _isolated_worker(q: Any, inp: ComplexInput, model_path: str,
                     with_contributions: bool, work_dir: str | None, gates: bool) -> None:
    """자식 프로세스 본체. 어떤 결과든 **queue 로만** 돌려준다."""
    try:
        res = predict_complex(inp, model_path, with_contributions=with_contributions,
                              work_dir=work_dir, gates=gates)
        q.put(("ok", res))
    except InputGateRejected as exc:
        q.put(("gate", exc.report))
    except BaseException as exc:                      # noqa: BLE001 — 전부 보고 대상
        q.put(("error", type(exc).__name__, str(exc)[:1000]))


def predict_complex_isolated(
    inp: ComplexInput,
    model_path: str | pathlib.Path,
    *,
    with_contributions: bool = True,
    work_dir: str | pathlib.Path | None = None,
    gates: bool = True,
    timeout_s: float = 900.0,
    start_method: str = "spawn",
) -> SafeOutcome:
    """`predict_complex` 를 **별 프로세스**에서 돌리고 결과를 구조화해 돌려준다.

    왜 별 프로세스인가 — `Chem.MolToSmiles` 는 Fe 유기금속 같은 입력에서 **힙을
    깨뜨리며 프로세스를 죽인다**. 그건 파이썬 예외가 아니라 SIGSEGV/abort 이므로
    `try/except` 로 잡을 수 없다. 원소 게이트가 알려진 유형을 먼저 거르지만
    (`element_gate`), "선언된 지원 원소"와 "실제 처리 가능"은 다르다 — 학습 실측에서
    B(붕소)는 게이트를 **통과한 뒤** dative bond `~` 때문에 3건이 깨졌다. 그래서
    남는 위험은 격리로 받는다.

    자식이 신호로 죽으면 `ok=False` · `reason="worker_process_killed"` ·
    `worker_exitcode=-11` 처럼 **실패로 기록**되고 부모는 계속 산다.
    """
    import multiprocessing as mp
    import queue as _queue
    import time

    ctx = mp.get_context(start_method)
    q: Any = ctx.Queue()
    proc = ctx.Process(
        target=_isolated_worker,
        args=(q, inp, str(model_path), bool(with_contributions),
              None if work_dir is None else str(work_dir), bool(gates)),
        daemon=False,
    )
    proc.start()
    payload = None
    deadline = time.monotonic() + float(timeout_s)
    timed_out = False
    while True:
        try:
            payload = q.get(timeout=0.1)
            break
        except _queue.Empty:
            pass
        if not proc.is_alive():
            try:                       # 파이프에 이미 들어간 값을 마지막으로 한 번 더
                payload = q.get(timeout=1.0)
            except _queue.Empty:
                payload = None
            break
        if time.monotonic() > deadline:
            timed_out = True
            proc.terminate()
            break
    proc.join(10)
    code = proc.exitcode
    if payload is None:
        if timed_out:
            return SafeOutcome(ok=False, reason="worker_timeout",
                               detail=f"{timeout_s} s 안에 끝나지 않아 종료시켰다",
                               worker_exitcode=code)
        return SafeOutcome(
            ok=False, reason="worker_process_killed",
            detail=(f"자식 프로세스가 결과 없이 종료했다 (exitcode={code}"
                    + (f", 신호 {-code}" if isinstance(code, int) and code < 0 else "")
                    + "). RDKit 힙 손상처럼 파이썬 예외로 잡히지 않는 사망이다"),
            worker_exitcode=code)
    kind = payload[0]
    if kind == "ok":
        return SafeOutcome(ok=True, result=payload[1], worker_exitcode=code)
    if kind == "gate":
        rep: GateReport = payload[1]
        return SafeOutcome(ok=False, reason=rep.reason, detail=rep.detail,
                           gate=rep, exception_type="InputGateRejected",
                           worker_exitcode=code)
    return SafeOutcome(ok=False, reason="prediction_failed", detail=payload[2],
                       exception_type=payload[1], worker_exitcode=code)


def _expected_n_features(fitted: Any) -> int | None:
    """모델이 기대하는 입력 열 수. 알 수 없으면 None."""
    model = getattr(fitted, "model", None)
    for attr in ("n_features_in_",):
        v = getattr(model, attr, None)
        if isinstance(v, (int, np.integer)):
            return int(v)
    try:
        return int(model.get_booster().num_features())
    except Exception:
        return None


def _contributions(fitted: Any, dm: Any) -> pd.DataFrame:
    """XGBoost 내장 `pred_contribs` (SHAP 값). ★ `shap` 패키지가 아니다 —
    이 환경에서 `shap` + numpy 2 가 세그폴트한 이력이 있다.

    ★ 전처리기가 있으면 **같은 변환을 거친 X** 를 줘야 한다. 원본을 주면 기여도가
    다른 공간의 값이 된다(예측과 합이 맞지 않는다).
    """
    import xgboost as xgb

    X = dm.X
    if getattr(fitted, "preprocessor", None) is not None:
        X = fitted.preprocessor.transform(X)
    booster = fitted.model.get_booster() if hasattr(fitted.model, "get_booster") else fitted.model
    d = xgb.DMatrix(X, feature_names=list(dm.columns))
    c = np.asarray(booster.predict(d, pred_contribs=True))[0]
    names = list(dm.columns) + ["bias"]
    n = min(len(names), len(c))
    t = pd.DataFrame({"feature": names[:n], "contribution": c[:n]})
    t["abs"] = t.contribution.abs()
    return t.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)
