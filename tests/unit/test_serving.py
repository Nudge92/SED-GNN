"""서빙 경로 — 앱 예측이 **저장된 벤치마크와 일치**하는지, 잘못된 입력을 거부하는지.

★ 가장 중요한 시험: 같은 복합체를 서빙 경로로 다시 예측했을 때 저장된 벤치마크
예측과 같아야 한다. 다르면 "배포 모델"이 벤치마크 모델과 다른 것이고, 포트폴리오의
성능 숫자가 앱에 적용되지 않는다.

이 저장소의 실제 산출물(PDBbind 구조 · 학습된 모델)이 필요하므로, 없으면 skip 한다.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL = ROOT / "artifacts/models/pdbbind_all_r3/cold_protein/fitted/static_ligand_seed0.joblib"
SYS = ROOT / "data/processed/pdbbind_all/systems.parquet"
PRED = ROOT / "artifacts/models/pdbbind_all_r3/cold_protein/predictions.parquet"

pytestmark = pytest.mark.skipif(
    not (MODEL.exists() and SYS.exists() and PRED.exists()),
    reason="저장소의 실제 산출물(모델·구조·예측)이 필요하다",
)


@pytest.fixture(scope="module")
def case():
    """external 평가셋에서 포켓·리간드 파일이 둘 다 있는 복합체 하나."""
    sysf = pd.read_parquet(SYS, columns=["system_id", "structure_protein_path",
                                         "structure_pocket_path", "structure_ligand_path"])
    pred = pd.read_parquet(PRED)
    ext = pred[(pred.fold == "external_test") & (pred.model == "static_ligand")
               & (pred.seed == 0) & (pred.cohort == "full")]
    for sid in sorted(ext.system_id):
        row = sysf[sysf.system_id == sid]
        if row.empty:
            continue
        r = row.iloc[0]
        pk, lg = pathlib.Path(r.structure_pocket_path), pathlib.Path(r.structure_ligand_path)
        if pk.exists() and lg.exists():
            return dict(sid=sid, pocket=pk, ligand=lg,
                        protein=pathlib.Path(r.structure_protein_path),
                        bench=float(ext[ext.system_id == sid].y_pred.iloc[0]),
                        y_true=float(ext[ext.system_id == sid].y_true.iloc[0]))
    pytest.skip("포켓·리간드 파일이 둘 다 있는 external 복합체를 찾지 못했다")


def test_serving_reproduces_the_stored_benchmark(case, tmp_path):
    """★★ 핵심: PDBbind 포켓 파일을 그대로 주면 벤치마크와 **같은 값**이 나와야 한다."""
    from sedgnn.serving import ComplexInput, predict_complex

    r = predict_complex(
        ComplexInput(case["pocket"], case["ligand"], protein_is_pocket=True, name=case["sid"]),
        MODEL, work_dir=tmp_path)
    assert abs(r.pKd - case["bench"]) < 1e-6, (
        f"서빙 {r.pKd:.6f} vs 벤치마크 {case['bench']:.6f} — 경로가 다르다")
    assert r.model_name == "static_ligand"
    assert r.n_ligand_atoms > 0 and r.n_protein_atoms > 0


def test_kd_conversion_is_consistent(case, tmp_path):
    """pKd → Kd 변환이 정의와 맞는가: Kd = 10^(-pKd)."""
    from sedgnn.serving import ComplexInput, predict_complex
    from sedgnn.serving.predict_complex import pkd_to_kd

    r = predict_complex(
        ComplexInput(case["pocket"], case["ligand"], protein_is_pocket=True, name=case["sid"]),
        MODEL, work_dir=tmp_path)
    assert r.Kd_molar == pytest.approx(10.0 ** (-r.pKd), rel=1e-9)
    kd, human = pkd_to_kd(9.0)
    assert kd == pytest.approx(1e-9)
    assert "nM" in human, human


def test_whole_protein_plus_pocket_cutting_is_measured_not_assumed(case, tmp_path):
    """★ 전체 단백질 + 잘라내기가 PDBbind 포켓과 **얼마나 다른지 수치로** 남긴다.

    같기를 요구하지 않는다 — PDBbind 포켓 정의를 정확히 복제하지 않았기 때문이다.
    요구하는 것은 (ㄱ) 돌아간다 (ㄴ) 차이가 보고된다 (ㄷ) 경고가 붙는다.
    """
    from sedgnn.serving import ComplexInput, predict_complex

    if not case["protein"].exists():
        pytest.skip("전체 단백질 파일이 없다")
    ref = predict_complex(
        ComplexInput(case["pocket"], case["ligand"], protein_is_pocket=True, name=case["sid"]),
        MODEL, work_dir=tmp_path)
    cut = predict_complex(
        ComplexInput(case["protein"], case["ligand"], protein_is_pocket=False,
                     name=case["sid"] + "_cut"), MODEL, work_dir=tmp_path)
    assert any("근사" in w for w in cut.warnings), "근사라는 경고가 없다"
    assert np.isfinite(cut.pKd)
    # 측정만 한다. 기록은 테스트 출력으로 남는다.
    print(f"\n포켓 파일 {ref.pKd:.4f} vs 전체+잘라내기 {cut.pKd:.4f} "
          f"· 차 {abs(ref.pKd - cut.pKd):.4f} log")


def test_ligand_without_3d_coordinates_is_refused(tmp_path):
    """★ 명확한 오류: 좌표 없는 SDF(2차원)는 거부해야 한다."""
    from rdkit import Chem

    from sedgnn.serving import ComplexInput, predict_complex

    mol = Chem.MolFromSmiles("CCO")
    sdf = tmp_path / "flat.sdf"
    w = Chem.SDWriter(str(sdf))
    w.write(mol)
    w.close()
    pdb = tmp_path / "p.pdb"
    pdb.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n")
    with pytest.raises(ValueError, match="좌표"):
        predict_complex(ComplexInput(pdb, sdf, name="flat"), MODEL, work_dir=tmp_path)


def test_ligand_far_from_protein_is_refused(case, tmp_path):
    """★ 명확한 오류: 리간드가 결합 자리에 없으면(좌표계가 다르면) 멈춰야 한다.

    조용히 '포켓 원자 0개'로 예측하면 **아무 의미 없는 숫자**가 나온다.
    """
    from rdkit import Chem

    from sedgnn.serving import ComplexInput, predict_complex

    supp = Chem.SDMolSupplier(str(case["ligand"]), removeHs=False, sanitize=False)
    mol = next(m for m in supp if m is not None)
    conf = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):                 # 1000 Å 밖으로 옮긴다
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (p.x + 1000.0, p.y, p.z))
    far = tmp_path / "far.sdf"
    w = Chem.SDWriter(str(far)); w.write(mol); w.close()
    with pytest.raises(ValueError, match="안에 단백질 원자가 없다"):
        predict_complex(
            ComplexInput(case["protein"] if case["protein"].exists() else case["pocket"],
                         far, protein_is_pocket=False, name="far"),
            MODEL, work_dir=tmp_path)


def test_unreadable_protein_is_refused(tmp_path):
    from sedgnn.serving import ComplexInput, predict_complex

    pdb = tmp_path / "empty.pdb"
    pdb.write_text("HEADER nothing here\nEND\n")
    sdf = tmp_path / "x.sdf"
    sdf.write_text("not an sdf\n")
    with pytest.raises(ValueError):
        predict_complex(ComplexInput(pdb, sdf, name="bad"), MODEL, work_dir=tmp_path)


def test_contributions_are_returned_and_rank_features(case, tmp_path):
    from sedgnn.serving import ComplexInput, predict_complex

    r = predict_complex(
        ComplexInput(case["pocket"], case["ligand"], protein_is_pocket=True, name=case["sid"]),
        MODEL, with_contributions=True, work_dir=tmp_path)
    assert r.contributions is not None, f"기여도가 없다: {r.warnings}"
    assert {"feature", "contribution"} <= set(r.contributions.columns)
    assert len(r.contributions) > 10
    # 내림차순으로 정렬돼 있어야 한다 (절대값 기준)
    a = r.contributions.contribution.abs().to_numpy()
    assert (a[:-1] >= a[1:] - 1e-12).all(), "기여도가 정렬되지 않았다"
