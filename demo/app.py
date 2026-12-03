"""SED-GNN 시연 — 단백질 PDB + 리간드 SDF 로 결합친화도(pKd) 추정.

실행:
    streamlit run DEMO_APP/app.py

이 앱은 **얇은 UI** 다. 계산은 전부 `sedgnn.serving.predict_complex` 가 하고,
그 함수는 학습 파이프라인과 **같은 코드**(`features.static` · `features.ligand` ·
`models.baselines.build_design_matrix`)를 호출한다. 새 모델을 학습하지 않는다.

검증(실측 2026-12-01): PDBbind 포켓 파일을 입력으로 주면 저장된 벤치마크 예측과
**25/25 복합체에서 최대차 0.00e+00** 로 일치한다 — `tests/unit/test_serving.py`.
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

import pandas as pd
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sedgnn.serving import ComplexInput, predict_complex  # noqa: E402
from sedgnn.serving.predict_complex import POCKET_CUTOFF  # noqa: E402

MODEL_CANDIDATES = [
    ROOT / "artifacts/models/pdbbind_all_r3/cold_protein/fitted/static_ligand_seed0.joblib",
    ROOT / "artifacts/models/pdbbind_all/cold_protein/fitted/static_ligand_seed0.joblib",
]
SYS_TABLE = ROOT / "data/processed/pdbbind_all/systems.parquet"
PRED_TABLE = ROOT / "artifacts/models/pdbbind_all_r3/cold_protein/predictions.parquet"

st.set_page_config(page_title="SED-GNN 결합친화도 추정", layout="wide")


# ----------------------------------------------------------------- 사이드바
def pick_model() -> pathlib.Path | None:
    for p in MODEL_CANDIDATES:
        if p.exists():
            return p
    return None


def render_structure(pdb_text: str, sdf_text: str) -> None:
    """포켓(또는 입력 단백질) + 리간드를 같이 그린다. py3Dmol 이 없으면 안내만."""
    try:
        import py3Dmol
        from streamlit.components.v1 import html
    except Exception:
        st.info("3차원 보기는 `py3Dmol` 이 필요합니다: `pip install py3Dmol`", icon="ℹ️")
        return
    try:
        view = py3Dmol.view(width=840, height=460)
        view.addModel(pdb_text, "pdb")
        view.setStyle({"model": 0}, {"cartoon": {"color": "#9fb6cd", "opacity": 0.6},
                                     "stick": {"radius": 0.08,
                                               "colorscheme": "whiteCarbon"}})
        view.addModel(sdf_text, "sdf")
        view.setStyle({"model": 1}, {"stick": {"radius": 0.18,
                                               "colorscheme": "cyanCarbon"},
                                     "sphere": {"scale": 0.22}})
        view.zoomTo({"model": 1})
        view.setBackgroundColor("white")
        html(view._make_html(), height=480)
        st.caption("회색 = 단백질(포켓) · 청록 = 리간드. 마우스로 돌릴 수 있습니다.")
    except Exception as exc:
        st.info(f"구조를 그리지 못했습니다: {type(exc).__name__}: {exc}", icon="ℹ️")


model_path = pick_model()

st.title("SED-GNN — 단백질·리간드 결합친화도 추정")
st.caption("최종 배포 모델 `static_ligand` (XGBoost · 계면 기하 24열 + 리간드 12열 + ECFP4)")

st.error(
    "**이 값은 실험 측정값이 아니라 후보 물질의 결합친화도 추정값입니다.** "
    "외부 평가셋(CASF-2016 core · 107개)에서 평균 절대 오차 **1.24 log** 였습니다 — "
    "결합 세기를 평균 약 17배 틀린다는 뜻입니다. 순위를 좁히는 용도로만 쓰고, "
    "실험 결정을 이 숫자만으로 내리지 마십시오.",
    icon="⚠️")

with st.sidebar:
    st.header("모델")
    if model_path is None:
        st.error("학습된 모델을 찾지 못했습니다.\n\n"
                 "`python -m sedgnn train --config configs/pdbbind_all.yaml` 를 먼저 실행하세요.")
    else:
        st.success(f"`{model_path.relative_to(ROOT)}`")
    st.markdown("---")
    st.header("입력 안내")
    st.markdown(
        f"""
**단백질 PDB** — 전체 단백질도 받습니다. 그 경우 리간드에서 **{POCKET_CUTOFF:.0f} Å**
안의 잔기만 남겨 포켓을 만듭니다.

★ 학습은 PDBbind 가 배포한 **포켓 파일**로 했습니다. 전체 단백질을 주면 그 근사
때문에 예측이 **중앙 0.037 · 상위 10% 0.132 · 최대 0.406 log** 움직입니다(25개 실측).
포켓 파일이 있으면 아래 체크박스를 켜십시오.

**리간드 SDF** — **결합 자세가 들어 있는 3차원** 구조여야 합니다. 2차원 SDF 는
거부합니다. 좌표계가 단백질과 같아야 합니다(도킹 결과나 결정구조).
""")
    st.markdown("---")
    st.caption("판본: 명세서 v0.9 · 2026-12-01")

if model_path is None:
    st.stop()

tab_run, tab_example, tab_about = st.tabs(["예측", "예제 복합체", "읽는 법 · 한계"])

# ----------------------------------------------------------------- 예측 탭
with tab_run:
    c1, c2 = st.columns(2)
    with c1:
        up_pdb = st.file_uploader("단백질 PDB", type=["pdb", "ent"])
        is_pocket = st.checkbox(
            "이 파일은 이미 **포켓만** 담고 있다 (잘라내지 않음)", value=False,
            help="PDBbind 의 `*_pocket.pdb` 처럼 결합 자리만 들어 있으면 켜십시오. "
                 "학습 입력과 같아져 가장 정확합니다.")
    with c2:
        up_sdf = st.file_uploader("리간드 SDF (3차원 포즈)", type=["sdf", "mol"])

    go = st.button("예측 실행", type="primary", disabled=not (up_pdb and up_sdf))

    if go:
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            pdb_p = tmp / (up_pdb.name or "protein.pdb")
            sdf_p = tmp / (up_sdf.name or "ligand.sdf")
            pdb_p.write_bytes(up_pdb.getvalue())
            sdf_p.write_bytes(up_sdf.getvalue())
            try:
                with st.spinner("Feature 추출 중 (학습과 같은 경로)…"):
                    res = predict_complex(
                        ComplexInput(pdb_p, sdf_p, protein_is_pocket=is_pocket,
                                     name=pathlib.Path(up_pdb.name).stem or "query"),
                        model_path, with_contributions=True, work_dir=tmp)
            except ValueError as exc:
                st.error(f"**입력을 처리할 수 없습니다.**\n\n{exc}")
                st.stop()
            except Exception as exc:                 # 예상 못 한 오류도 숨기지 않는다
                st.error(f"**예상하지 못한 오류**: {type(exc).__name__}: {exc}")
                st.stop()

            st.session_state["result"] = res
            # ★ 임시 폴더는 with 블록을 벗어나면 사라진다. 세션에 **텍스트로** 담는다
            stem = pathlib.Path(up_pdb.name).stem or "query"
            cut = tmp / f"{stem}_pocket_cut.pdb"
            shown = cut if (not is_pocket and cut.exists()) else pdb_p
            st.session_state["structure_texts"] = (
                shown.read_text(errors="replace"), sdf_p.read_text(errors="replace"))

    res = st.session_state.get("result")
    if res is not None:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("예측 pKd", f"{res.pKd:.2f}")
        m2.metric("추정 Kd", res.Kd_human)
        m3.metric("포켓 잔기", f"{res.n_pocket_residues}")
        m4.metric("리간드 원자", f"{res.n_ligand_atoms}")

        st.caption(f"SMILES `{res.smiles}`")
        for w in res.warnings:
            st.warning(w, icon="⚠️")

        st.subheader("단백질–리간드 구조")
        texts = st.session_state.get("structure_texts")
        if texts:
            render_structure(*texts)
        else:
            st.info("구조 텍스트가 세션에 없습니다 (예측을 다시 실행하세요).", icon="ℹ️")

        st.subheader("예측에 기여한 Feature")
        if res.contributions is not None:
            top = res.contributions.head(15).copy()
            top["방향"] = top.contribution.map(lambda v: "↑ 올림" if v > 0 else "↓ 내림")
            st.dataframe(top[["feature", "contribution", "방향"]], width="stretch",
                         hide_index=True)
            st.caption(
                "XGBoost 내장 `pred_contribs`(SHAP 값). `bias` 는 학습셋 평균에서 "
                "출발하는 몫입니다. ★ 이것은 **모델이 무엇을 썼나**이고, "
                "**그 Feature 가 실제로 중요하다는 뜻은 아닙니다** — 이 프로젝트에서 "
                "순열 중요도로 재니 MD·에너지 열은 망가뜨려도 성능이 거의 안 떨어졌습니다.")
        else:
            st.info("기여도를 계산하지 못했습니다.")

        st.subheader("추출된 Feature 전체")
        ftab = pd.DataFrame({"feature": list(res.features),
                             "값": list(res.features.values())})
        st.dataframe(ftab, width="stretch", hide_index=True, height=260)

        st.download_button("결과 CSV 저장", res.as_row().to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"sedgnn_{res.system_id}.csv", mime="text/csv")

# ------------------------------------------------------------- 예제 탭
with tab_example:
    st.subheader("예제 복합체 — 저장소에 있는 PDBbind 구조로 바로 실행")
    if not (SYS_TABLE.exists() and PRED_TABLE.exists()):
        st.info("예제를 쓰려면 `prepare`·`train` 산출물이 필요합니다.")
    else:
        sysf = pd.read_parquet(SYS_TABLE, columns=[
            "system_id", "structure_protein_path", "structure_pocket_path",
            "structure_ligand_path"])
        pred = pd.read_parquet(PRED_TABLE)
        ext = pred[(pred.fold == "external_test") & (pred.model == "static_ligand")
                   & (pred.seed == 0) & (pred.cohort == "full")]
        ok = []
        for sid in sorted(ext.system_id)[:60]:
            r = sysf[sysf.system_id == sid]
            if r.empty:
                continue
            r = r.iloc[0]
            if (pathlib.Path(r.structure_pocket_path).exists()
                    and pathlib.Path(r.structure_ligand_path).exists()):
                ok.append(sid)
        if not ok:
            st.info("구조 파일을 찾지 못했습니다 (PDBbind 경로 환경변수를 확인).")
        else:
            sid = st.selectbox("external 평가셋 복합체 (학습에 쓰지 않은 것)", ok)
            use_whole = st.checkbox(
                "전체 단백질로 실행 (포켓 잘라내기 근사를 확인)", value=False)
            if st.button("예제 실행", type="primary"):
                r = sysf[sysf.system_id == sid].iloc[0]
                prot = (pathlib.Path(r.structure_protein_path) if use_whole
                        else pathlib.Path(r.structure_pocket_path))
                with tempfile.TemporaryDirectory() as td:
                    res = predict_complex(
                        ComplexInput(prot, pathlib.Path(r.structure_ligand_path),
                                     protein_is_pocket=not use_whole, name=sid),
                        model_path, with_contributions=True, work_dir=pathlib.Path(td))
                bench = float(ext[ext.system_id == sid].y_pred.iloc[0])
                y = float(ext[ext.system_id == sid].y_true.iloc[0])
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("실험 pKd (정답)", f"{y:.3f}")
                c2.metric("앱 예측", f"{res.pKd:.3f}", f"{res.pKd - y:+.3f} vs 정답")
                c3.metric("저장된 벤치마크 예측", f"{bench:.3f}")
                c4.metric("앱 − 벤치마크", f"{abs(res.pKd - bench):.2e}")
                if abs(res.pKd - bench) < 1e-6:
                    st.success("앱과 벤치마크가 **정확히 일치**합니다 — 같은 전처리·같은 모델입니다.")
                elif use_whole:
                    st.warning(
                        f"전체 단백질을 썼으므로 포켓 잘라내기 근사만큼 차이가 납니다 "
                        f"({abs(res.pKd - bench):.3f} log). 25개 실측 분포: "
                        "중앙 0.037 · p90 0.132 · 최대 0.406.")
                else:
                    st.error(f"포켓 파일인데 벤치마크와 {abs(res.pKd - bench):.4f} 차이가 "
                             "납니다 — 전처리가 어긋났다는 신호입니다.")
                st.session_state["result"] = res
                st.session_state["structure_texts"] = (
                    prot.read_text(errors="replace"),
                    pathlib.Path(r.structure_ligand_path).read_text(errors="replace"))
                render_structure(*st.session_state["structure_texts"])
                st.caption("‘예측’ 탭에서 기여도와 Feature 전체를 볼 수 있습니다.")

# ------------------------------------------------------------- 안내 탭
with tab_about:
    st.subheader("이 숫자를 어떻게 읽어야 하나")
    st.markdown("""
**pKd** 는 결합 세기의 로그 눈금입니다. `pKd = -log10(Kd[M])` 이고 **클수록 꽉 붙습니다.**
pKd 가 1 커지면 **10배** 더 꽉 붙습니다.

| pKd | Kd | 느낌 |
|---|---|---|
| 9 | 1 nM | 매우 센 결합 (약으로 쓸 만함) |
| 7 | 100 nM | 센 결합 |
| 5 | 10 µM | 약한 결합 |
| 3 | 1 mM | 거의 안 붙음 |

### 성능 — 외부 평가셋 107개

| 모델 | MAE |
|---|---|
| **`static_ligand` (이 앱)** | **1.24** |
| 그냥 학습셋 중앙값만 답하기 | 1.57 |

MAE 1.24 는 "평균적으로 결합 세기를 약 **17배** 틀린다"는 뜻입니다. 중앙값 기준선
(1.57)보다는 확실히 낫지만, **개별 분자의 절대값을 믿을 수준은 아닙니다.**
여러 후보의 **순위를 좁히는 용도**로 쓰는 것이 맞습니다.

### 이 앱이 하지 않는 것

- **도킹하지 않습니다.** 리간드 SDF 에 들어 있는 **포즈를 그대로** 씁니다.
  포즈가 틀리면 예측도 틀립니다.
- **MD·에너지를 쓰지 않습니다.** 최종 모델이 쓰지 않기 때문입니다 —
  프로젝트에서 MD·에너지를 더해도 성능이 개선되지 않았습니다.
- **적용 범위(AD) 판정을 하지 않습니다.** 학습 분포에서 먼 입력에도 숫자를 내놓습니다.

### 알려진 한계 (실측)

| 한계 | 실측값 |
|---|---|
| 전체 단백질 입력 시 포켓 근사 오차 | 중앙 **0.037** · p90 0.132 · 최대 **0.406** log (25개) |
| 포켓 파일 입력 시 벤치마크 일치 | **25/25 최대차 0.00e+00** |
| 평가셋이 새 데이터가 아님 | external 107개는 여러 번 들여다본 집합입니다 |
| 학습 데이터 편향 | 비슷한 단백질을 빼는 규칙 때문에 **50.7% 를 버렸고**, 버린 쪽이 가장 많이 연구된 표적들입니다 |

자세한 한계: `LIMITATIONS.md` · 검증 기록: `FINAL_VERIFICATION.md` ·
쉬운 설명: `PORTFOLIO_STUDY_GUIDE.md`
""")
