"""서빙 입력 게이트 — 학습이 버린 유형을 **추론에서도** 버리는가.

왜 이 파일이 생겼는가
--------------------
학습 준비(`data/adapters/pdbbind.py`)는 입력을 세 관문으로 걸렀다:
원소 어휘 23종(실측 29건 제외) · 공유결합 의심 min_d < 1.85 Å(1,071건 제외) ·
포켓 밖 min_d > 6.0 Å(1건 제외). **서빙에는 그 관문이 없었다** — 학습이 버린
유형의 입력을 배포 모델이 조용히 받아 숫자를 냈고, 그 중 두 건
(`6qfu` Ir · `3rj7` Re)은 `Chem.MolToSmiles` 에서 **SIGSEGV 로 프로세스를 죽였다.**

이 파일이 지키는 것
1. 게이트 상수가 **학습 쪽 상수 그 객체**다(복붙 아님) → 두 곳이 갈라질 수 없다
2. 원소·공유결합·포켓거리 게이트가 **실제로 거부**한다
3. 열 이름 목록이 **순서까지** 가중치와 같아야 하고, 섞으면 거부된다
4. 정상 입력은 **값이 바뀌지 않는다**(게이트가 정상 경로를 건드리지 않았다)
5. 프로세스를 죽이는 입력에서 **부모가 살아남고 실패로 기록**된다
"""
from __future__ import annotations

import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL = ROOT / "artifacts/models/pdbbind_all_r3/cold_protein/fitted/static_ligand_seed0.joblib"
SYS = ROOT / "data/processed/pdbbind_all/systems.parquet"
PRED = ROOT / "artifacts/models/pdbbind_all_r3/cold_protein/predictions.parquet"

#: 학습이 `unsupported_elements` 로 버린 복합체 (exclusions.parquet). 파일이 없으면 skip.
PDBBIND_ROOTS = [
    pathlib.Path.home() / "다운로드/PDBbind_v2020_refined/refined-set",
    pathlib.Path.home() / "다운로드/PDBbind_v2020_other_PL/v2020-other-PL",
]
EXCLUDED_ELEMENT_PDB = "2cfd"      # RU
PROCESS_KILLING_PDB = "6qfu"       # IR — gates=False 에서 SIGSEGV 재현됨
COVALENT_PDB = "1y19"              # min_d=0.05 Å


def _pdbbind_case(pdb_id: str) -> dict | None:
    for r in PDBBIND_ROOTS:
        d = r / pdb_id
        if d.is_dir():
            pk, lg = d / f"{pdb_id}_pocket.pdb", d / f"{pdb_id}_ligand.sdf"
            if pk.exists() and lg.exists():
                return {"pocket": pk, "ligand": lg}
    return None


# ----------------------------------------------------- 1. 상수가 갈라질 수 없음
def test_gate_constants_are_the_training_constants_not_copies():
    """★ 복붙 금지의 **기계적 증명**: 같은 객체/같은 값이어야 한다.

    숫자를 서빙에 적어 두면 학습 쪽을 고칠 때 조용히 갈라진다. 그 상태가 바로
    "학습은 Ru 를 버리는데 서빙은 받는다"를 만든 원인이다.
    """
    import importlib

    from sedgnn.data.adapters import pdbbind

    # ★ `from sedgnn.serving import predict_complex` 는 **함수**를 준다 —
    #   패키지 `__init__` 이 같은 이름으로 함수를 re-export 해서 **서브모듈을 가린다**.
    #   모듈 상수를 보려면 모듈을 직접 import 해야 한다.
    pc = importlib.import_module("sedgnn.serving.predict_complex")

    assert pc.SUPPORTED_ELEMENTS is pdbbind.SUPPORTED_ELEMENTS
    assert pc.COVALENT_DISTANCE == pdbbind.COVALENT_DISTANCE == 1.85
    assert pc.POCKET_MAX_DISTANCE == pdbbind.POCKET_MAX_DISTANCE == 6.0
    assert len(pc.SUPPORTED_ELEMENTS) == 23


# ----------------------------------------------------------- 2. 원소 게이트
@pytest.mark.parametrize("smiles,bad", [("[Ru]", "RU"), ("[Pt]", "PT"),
                                        ("[Ir]", "IR"), ("[As]", "AS"),
                                        ("[Re]", "RE"), ("[Be]", "BE")])
def test_element_gate_rejects_elements_the_training_run_excluded(smiles, bad):
    from rdkit import Chem

    from sedgnn.serving import element_gate

    g = element_gate(Chem.MolFromSmiles(smiles, sanitize=False))
    assert not g.ok
    assert g.reason == "unsupported_elements"
    assert bad in g.detail


@pytest.mark.parametrize("smiles", ["CCO", "c1ccccc1C(=O)N[C@@H](C)C(=O)O",
                                    "[Fe]", "[Co]", "[Zn]", "B(O)O"])
def test_element_gate_passes_the_supported_vocabulary(smiles):
    """★ 음성 대조: Fe/Co/Zn/B 는 **학습이 받은** 원소다 → 거부하면 안 된다.

    서빙이 학습보다 엄격해지면 그것도 불일치다.
    """
    from rdkit import Chem

    from sedgnn.serving import element_gate

    g = element_gate(Chem.MolFromSmiles(smiles, sanitize=False))
    assert g.ok, g.as_dict()


# ------------------------------------------------------- 3. 접촉거리 게이트
def _toy_topology(gap: float):
    """단백질 원자 1개 ↔ 리간드 원자 1개를 `gap` Å 떨어뜨린 최소 Topology."""
    from sedgnn.features.md import Topology

    return Topology(
        elements=np.array(["C", "C"], dtype="<U2"),
        n_protein=1, n_ligand=1,
        residue_index=np.array([0]), residue_name=np.array(["ALA"], dtype="<U3"),
        protein_is_donor=np.array([False]), protein_is_acceptor=np.array([False]),
        protein_is_backbone=np.array([True]),
        ligand_is_donor=np.array([False]), ligand_is_acceptor=np.array([False]),
        reference_coords=np.array([[0.0, 0.0, 0.0], [gap, 0.0, 0.0]]),
    )


@pytest.mark.parametrize("gap,reason", [
    (0.05, "covalent_ligand_suspected"),     # 학습 실측 최소값
    (1.0, "covalent_ligand_suspected"),
    (1.84, "covalent_ligand_suspected"),     # 임계 바로 아래
    (6.01, "ligand_not_in_pocket"),          # 임계 바로 위
    (60.8, "ligand_not_in_pocket"),          # 학습이 버린 2r1w 와 같은 눈금
])
def test_contact_distance_gate_rejects_outside_the_training_window(gap, reason):
    from sedgnn.serving import contact_distance_gate

    g = contact_distance_gate(_toy_topology(gap))
    assert not g.ok
    assert g.reason == reason
    assert g.checks["min_heavy_atom_distance"] == pytest.approx(gap)


@pytest.mark.parametrize("gap", [1.85, 2.0, 3.5, 6.0])
def test_contact_distance_gate_passes_inside_the_training_window(gap):
    """★ 음성 대조: 경계값 1.85 와 6.0 은 학습이 **받은** 쪽이다(`<` 와 `>`)."""
    from sedgnn.serving import contact_distance_gate

    assert contact_distance_gate(_toy_topology(gap)).ok


def test_min_heavy_atom_distance_ignores_hydrogens():
    """학습은 **중원자끼리**의 거리를 센다. 수소를 세면 공유결합 판정이 달라진다."""
    from sedgnn.features.md import Topology

    from sedgnn.serving import min_heavy_atom_distance

    topo = Topology(
        elements=np.array(["C", "H", "C"], dtype="<U2"),
        n_protein=2, n_ligand=1,
        residue_index=np.array([0, 0]), residue_name=np.array(["ALA", "ALA"], dtype="<U3"),
        protein_is_donor=np.array([False, False]),
        protein_is_acceptor=np.array([False, False]),
        protein_is_backbone=np.array([True, False]),
        ligand_is_donor=np.array([False]), ligand_is_acceptor=np.array([False]),
        reference_coords=np.array([[0.0, 0, 0], [3.9, 0, 0], [4.0, 0, 0]]),
    )
    assert min_heavy_atom_distance(topo) == pytest.approx(4.0)   # 0.1 (수소) 이 아니다


# -------------------------------------------- 4. A5 열 이름·순서 계약
class _FakeFitted:
    def __init__(self, columns):
        self.columns = list(columns)


def test_feature_contract_accepts_the_exact_column_order():
    from sedgnn.serving import check_feature_contract

    cols = ["lig_mw", "st_n_hbonds", "ecfp4_0", "ecfp4_1"]
    check_feature_contract(_FakeFitted(cols), list(cols))      # 예외가 없어야 한다


def test_feature_contract_refuses_shuffled_column_order():
    """★★ A5 음성 대조: 열을 **일부러 섞으면** 거부돼야 한다.

    개수만 보는 검사는 이걸 못 잡는다 — XGBoost 는 열을 위치로 먹으므로
    집합이 같고 순서만 달라도 **조용히 틀린 값**이 나온다.
    """
    from sedgnn.serving import FeatureContractViolation, check_feature_contract

    cols = ["lig_mw", "st_n_hbonds", "ecfp4_0", "ecfp4_1"]
    shuffled = [cols[1], cols[0], cols[3], cols[2]]
    with pytest.raises(FeatureContractViolation) as ei:
        check_feature_contract(_FakeFitted(cols), shuffled)
    assert ei.value.detail["same_set_different_order"] is True
    assert ei.value.detail["n_expected"] == ei.value.detail["n_got"] == 4
    assert ei.value.detail["first_mismatch_index"] == 0
    assert isinstance(ei.value, ValueError)         # 기존 호출자 호환


def test_feature_contract_refuses_a_renamed_column():
    from sedgnn.serving import FeatureContractViolation, check_feature_contract

    cols = ["lig_mw", "st_n_hbonds", "ecfp4_0"]
    with pytest.raises(FeatureContractViolation):
        check_feature_contract(_FakeFitted(cols), ["lig_mw", "st_n_hbond", "ecfp4_0"])


def test_feature_contract_is_not_dead_code_on_the_real_artifact():
    """★ 원래 검사는 **죽은 코드**였다 — `FittedModel` 에 `feature_names` 가 없어서
    `getattr(fitted, "feature_names", [])` 가 항상 빈 목록이었다. 배포 artifact 가
    실제로 열 목록을 들고 있는지(그래서 검사가 돈다는 것을) 확인한다."""
    if not MODEL.exists():
        pytest.skip("배포 artifact 가 없다")
    import joblib

    fitted = joblib.load(MODEL)["fitted"]
    assert not hasattr(fitted, "feature_names"), "옛 검사가 보던 속성은 존재하지 않는다"
    assert len(getattr(fitted, "columns")) == 2084
    assert fitted.model.n_features_in_ == 2084


# ------------------------------------- 5. 실제 데이터 — 거부 · 불변 · 생존
@pytest.mark.realdata
def test_serving_refuses_a_complex_with_an_element_the_training_run_excluded():
    case = _pdbbind_case(EXCLUDED_ELEMENT_PDB)
    if case is None or not MODEL.exists():
        pytest.skip(f"{EXCLUDED_ELEMENT_PDB} 구조 또는 모델이 없다")
    from sedgnn.serving import ComplexInput, InputGateRejected, predict_complex

    with pytest.raises(InputGateRejected) as ei:
        predict_complex(ComplexInput(case["pocket"], case["ligand"],
                                     protein_is_pocket=True, name=EXCLUDED_ELEMENT_PDB),
                        MODEL, with_contributions=False)
    assert ei.value.report.reason == "unsupported_elements"
    assert "RU" in ei.value.report.detail
    assert isinstance(ei.value, ValueError)


@pytest.mark.realdata
def test_serving_refuses_a_covalent_suspected_complex():
    case = _pdbbind_case(COVALENT_PDB)
    if case is None or not MODEL.exists():
        pytest.skip(f"{COVALENT_PDB} 구조 또는 모델이 없다")
    from sedgnn.serving import ComplexInput, InputGateRejected, predict_complex

    with pytest.raises(InputGateRejected) as ei:
        predict_complex(ComplexInput(case["pocket"], case["ligand"],
                                     protein_is_pocket=True, name=COVALENT_PDB),
                        MODEL, with_contributions=False)
    assert ei.value.report.reason == "covalent_ligand_suspected"
    assert ei.value.report.checks["min_heavy_atom_distance"] < 1.85


@pytest.mark.realdata
def test_gates_do_not_move_a_normal_prediction(tmp_path):
    """★★ 음성 대조(실데이터): 정상 복합체는 게이트 전후가 **같은 값**이어야 한다.

    저장된 벤치마크와도 같아야 한다 — 그게 "게이트가 정상 경로를 건드리지 않았다"의
    가장 강한 증거다.
    """
    if not (MODEL.exists() and SYS.exists() and PRED.exists()):
        pytest.skip("저장소 산출물이 필요하다")
    import pandas as pd

    from sedgnn.serving import ComplexInput, predict_complex

    sysf = pd.read_parquet(SYS, columns=["system_id", "structure_pocket_path",
                                         "structure_ligand_path"])
    pred = pd.read_parquet(PRED)
    ext = pred[(pred.fold == "external_test") & (pred.model == "static_ligand")
               & (pred.seed == 0) & (pred.cohort == "full")]
    for sid in sorted(ext.system_id.astype(str)):
        row = sysf[sysf.system_id == sid]
        if row.empty:
            continue
        pk = pathlib.Path(row.iloc[0].structure_pocket_path)
        lg = pathlib.Path(row.iloc[0].structure_ligand_path)
        if not (pk.exists() and lg.exists()):
            continue
        bench = float(ext[ext.system_id == sid].y_pred.iloc[0])
        on = predict_complex(ComplexInput(pk, lg, protein_is_pocket=True, name=sid),
                             MODEL, with_contributions=False, work_dir=tmp_path)
        off = predict_complex(ComplexInput(pk, lg, protein_is_pocket=True, name=sid),
                              MODEL, with_contributions=False, work_dir=tmp_path,
                              gates=False)
        assert on.pKd == off.pKd, "게이트가 정상 입력의 예측을 움직였다"
        assert abs(on.pKd - bench) < 1e-6, "게이트 적용 후 벤치마크와 어긋났다"
        assert on.gate_checks["min_heavy_atom_distance"] >= 1.85
        return
    pytest.skip("포켓·리간드 파일이 둘 다 있는 external 복합체가 없다")


def test_isolated_worker_records_a_signal_death_instead_of_dying_with_it(monkeypatch):
    """★★ A2 의 **결정적** 시험: 자식이 신호로 죽으면 `worker_process_killed` 로 기록된다.

    실제 RDKit 세그폴트를 트리거로 쓰지 않는 이유 — **힙 손상은 재현이 들쭉날쭉하다.**
    같은 `6qfu`(Ir) 입력이 한 번은 exitcode −11 로 죽고(실측) 한 번은 값을 냈다.
    그래서 "죽는다"를 단정하는 시험은 깜빡인다. 여기서는 사망 **기록 경로**를
    자식에서 SIGSEGV 를 직접 쏴 결정적으로 검사한다.
    (`fork` 를 쓰는 이유: monkeypatch 가 자식에 그대로 상속돼야 한다)
    """
    import importlib
    import os
    import signal

    pc = importlib.import_module("sedgnn.serving.predict_complex")

    def _suicide(*_a, **_k):
        # pytest 가 faulthandler 를 켜 두므로, 끄지 않으면 **의도된** 사망이
        # stderr 에 C-레벨 추적을 쏟아 "스위트가 깨진 것처럼" 보인다(실제로 내가
        # 한 번 그렇게 오독했다). 자식에서만 끈다.
        import faulthandler

        faulthandler.disable()
        os.kill(os.getpid(), signal.SIGSEGV)

    monkeypatch.setattr(pc, "predict_complex", _suicide)
    out = pc.predict_complex_isolated(
        pc.ComplexInput(pathlib.Path("/nonexistent.pdb"), pathlib.Path("/nonexistent.sdf")),
        "/nonexistent.joblib", with_contributions=False, timeout_s=60.0,
        start_method="fork")
    assert out.ok is False
    assert out.reason == "worker_process_killed", out.as_dict()
    assert out.worker_exitcode == -int(signal.SIGSEGV)
    assert "신호 11" in out.detail
    # 이 줄에 도달했다 = 부모 프로세스가 자식의 SIGSEGV 를 넘기고 살아남았다


@pytest.mark.realdata
def test_shuffling_the_design_matrix_columns_is_refused_end_to_end(monkeypatch, tmp_path):
    """★★ A5 음성 대조(실경로): 설계행렬 열 순서를 **일부러 섞어** 서빙에 흘리면
    거부돼야 한다. 열 **수**는 그대로이므로 기존 `n_features_in_` 검사는 통과한다 —
    즉 이 시험은 새 계약 검사만이 잡는다.
    """
    if not (MODEL.exists() and SYS.exists() and PRED.exists()):
        pytest.skip("저장소 산출물이 필요하다")
    import pandas as pd

    from sedgnn.models import baselines as bl
    from sedgnn.serving import ComplexInput, FeatureContractViolation, predict_complex

    sysf = pd.read_parquet(SYS, columns=["system_id", "structure_pocket_path",
                                         "structure_ligand_path"])
    pred = pd.read_parquet(PRED)
    ext = pred[(pred.fold == "external_test") & (pred.model == "static_ligand")
               & (pred.seed == 0) & (pred.cohort == "full")]
    case = None
    for sid in sorted(ext.system_id.astype(str)):
        row = sysf[sysf.system_id == sid]
        if row.empty:
            continue
        pk = pathlib.Path(row.iloc[0].structure_pocket_path)
        lg = pathlib.Path(row.iloc[0].structure_ligand_path)
        if pk.exists() and lg.exists():
            case = (sid, pk, lg)
            break
    if case is None:
        pytest.skip("포켓·리간드 파일이 둘 다 있는 external 복합체가 없다")
    sid, pk, lg = case

    real = bl.build_design_matrix

    def shuffling(frame, spec, ecfp=None):
        dm = real(frame, spec, ecfp)
        cols = list(dm.columns)
        cols[0], cols[1] = cols[1], cols[0]           # 두 열만 맞바꾼다
        return bl.DesignMatrix(dm.X, cols, dm.index)

    monkeypatch.setattr(bl, "build_design_matrix", shuffling)
    with pytest.raises(FeatureContractViolation) as ei:
        predict_complex(ComplexInput(pk, lg, protein_is_pocket=True, name=sid),
                        MODEL, with_contributions=False, work_dir=tmp_path)
    assert ei.value.detail["same_set_different_order"] is True
    assert ei.value.detail["n_expected"] == ei.value.detail["n_got"] == 2084


@pytest.mark.realdata
@pytest.mark.slow
def test_a_known_crashing_input_never_takes_the_parent_down():
    """★ A2 실데이터: `6qfu`(Ir)는 게이트 없이 돌리면 `MolToSmiles` 에서 SIGSEGV 로
    죽은 전력이 있다(실측 exitcode −11, `evidence/phase1/stream2_a2_segfault_sites.md`).
    **죽는지 여부는 단정하지 않는다**(힙 손상은 재현이 들쭉날쭉하다). 단정하는 것은
    ⑴ 어느 쪽이든 **구조화된 결과**로 돌아온다 ⑵ 부모가 산다
    ⑶ 게이트를 켜면 SMILES 에 **닿기 전에** 거부된다 — 이게 근본 수정이다.
    """
    case = _pdbbind_case(PROCESS_KILLING_PDB)
    if case is None or not MODEL.exists():
        pytest.skip(f"{PROCESS_KILLING_PDB} 구조 또는 모델이 없다")
    from sedgnn.serving import ComplexInput, SafeOutcome, predict_complex_isolated

    inp = ComplexInput(case["pocket"], case["ligand"], protein_is_pocket=True,
                       name=PROCESS_KILLING_PDB)
    bad = predict_complex_isolated(inp, MODEL, with_contributions=False,
                                   gates=False, timeout_s=300.0)
    assert isinstance(bad, SafeOutcome)             # 부모가 살아서 결과를 받았다
    if not bad.ok:
        assert bad.reason in ("worker_process_killed", "prediction_failed"), bad.as_dict()

    good = predict_complex_isolated(inp, MODEL, with_contributions=False,
                                    gates=True, timeout_s=300.0)
    assert good.ok is False
    assert good.reason == "unsupported_elements"
    assert good.worker_exitcode == 0, "거부는 정상 종료여야 한다(사망 아님)"
