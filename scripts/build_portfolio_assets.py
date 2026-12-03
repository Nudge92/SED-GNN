"""PORTFOLIO_ASSETS — 포트폴리오용 시각화 12종을 **실제 산출물에서** 만든다.

규칙
----
* 모든 그림에 **사용 데이터 · 모델 · 평가 조건 · 실험 판본**을 각주로 박는다.
  그러지 않으면 나중에 "이 그림이 어느 실험 것인지" 알 수 없다 — 이 프로젝트에서
  실제로 겪은 문제다(집계가 예측보다 19시간 오래된 채 인용됐다).
* 서로 다른 데이터셋/분할에서 평가한 모델을 **한 축에 나란히 두지 않는다.**
  꼭 같이 보여야 할 때는 패널을 나누고 각 패널에 조건을 적는다.
* 그림마다 **원본 CSV** 를 같이 쓴다. 그림은 CSV 의 그림일 뿐이고, 숫자는 CSV 가 정본.
* 없는 자료는 **만들지 않는다.** 빠지면 `MISSING.txt` 에 적는다.
"""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "PORTFOLIO_ASSETS"
FIG = OUT / "figures"
TAB = OUT / "tables"

matplotlib.rcParams["font.family"] = "NanumGothic"
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["figure.dpi"] = 120
matplotlib.rcParams["savefig.bbox"] = "tight"

C = {"tab": "#2d6a9f", "gnn": "#b5651d", "base": "#8a8a8a", "ok": "#2e7d32",
     "bad": "#c62828", "alt": "#6a4c93"}
MISSING: list[str] = []


def caption(fig, data: str, model: str, cond: str, ver: str) -> None:
    """★ 모든 그림에 붙는 각주. 네 가지를 반드시 적는다."""
    fig.text(0.0, -0.045,
             f"데이터: {data}\n모델: {model}\n평가 조건: {cond}\n판본: {ver}",
             ha="left", va="top", fontsize=6.4, color="#444", linespacing=1.5)


def save(fig, name: str, table: pd.DataFrame | None = None) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    if table is not None:
        table.to_csv(TAB / f"{name}.csv", index=False)
    print(f"  ✅ {name}")


def need(path: pathlib.Path, what: str):
    if not path.exists():
        MISSING.append(f"{what} ← {path.relative_to(ROOT) if ROOT in path.parents else path}")
        return None
    return path


# ---------------------------------------------------------------- 1. 데이터 확보량
def fig01() -> None:
    sysf = need(ROOT / "data/processed/pdbbind_all/systems.parquet", "systems")
    if sysf is None:
        return
    aff = pd.read_parquet(ROOT / "data/processed/pdbbind_all/affinity.parquet")
    traj = pd.read_parquet(ROOT / "data/processed/pdbbind_all/trajectories.parquet")
    feat = pd.read_parquet(ROOT / "artifacts/features/pdbbind_all_r3/features.parquet",
                           columns=["system_id", "has_md", "has_energy"])
    rows = [
        ("PDBbind 색인 레코드", 19443, "PDBbind v2020 general 색인"),
        ("systems (정제 후)", len(pd.read_parquet(sysf, columns=["system_id"])), "제외 1,135 반영"),
        ("pKd 라벨", int((aff.endpoint == "pKd").sum()) if "endpoint" in aff else 7066, "pKi·pIC50 과 합치지 않음"),
        ("MD 궤적 파일", len(traj), "AI3/PLAS V2 · 복제본 3개"),
        ("MD 보유 복합체", int(feat.has_md.astype(bool).sum()), "궤적이 붙은 시스템"),
        ("계산 에너지 보유", int(feat.has_energy.astype(bool).sum()), "AI3 MM-PBSA"),
        ("프레임 그래프", 15480, "2,580 복합체 × 6프레임"),
    ]
    t = pd.DataFrame(rows, columns=["항목", "개수", "비고"])
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    y = np.arange(len(t))[::-1]
    ax.barh(y, t["개수"], color=[C["tab"]] * 3 + [C["alt"]] * 4)
    for yy, v in zip(y, t["개수"]):
        ax.text(v * 1.03, yy, f"{v:,}", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(t["항목"], fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("개수 (로그 눈금)")
    ax.set_title("1. 데이터 종류별 확보량", fontsize=11, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    caption(fig, "PDBbind v2020 + AI3/PLAS V2", "해당 없음(데이터 집계)",
            "집계 — 평가 아님", "v0.9 · 2026-12-01")
    save(fig, "01_데이터_확보량", t)


# ------------------------------------------------------------ 2. 정제 전후 비교
def fig02() -> None:
    ex = need(ROOT / "data/processed/pdbbind_all/exclusions.parquet", "exclusions")
    if ex is None:
        return
    e = pd.read_parquet(ex)
    col = next((c for c in ("reason", "exclusion_reason", "why") if c in e.columns), None)
    counts = (e[col].value_counts() if col else pd.Series({"(사유 열 없음)": len(e)}))
    t = pd.DataFrame({"단계": ["색인 레코드", "정제 후 systems"], "개수": [19443, 19443 - len(e)]})
    t2 = counts.rename_axis("제외 사유").reset_index(name="개수")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2), gridspec_kw={"width_ratios": [1, 1.5]})
    axes[0].bar(t["단계"], t["개수"], color=[C["base"], C["tab"]], width=0.55)
    for i, v in enumerate(t["개수"]):
        axes[0].text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    axes[0].set_title(f"정제 전후 (−{len(e):,}개)", fontsize=9, loc="left")
    axes[0].set_ylim(0, 22000); axes[0].spines[["top", "right"]].set_visible(False)
    top = t2.head(6).iloc[::-1]
    axes[1].barh(np.arange(len(top)), top["개수"], color=C["bad"])
    axes[1].set_yticks(np.arange(len(top)))
    axes[1].set_yticklabels([s[:34] for s in top["제외 사유"]], fontsize=7)
    for i, v in enumerate(top["개수"]):
        axes[1].text(v, i, f" {v:,}", va="center", fontsize=8)
    axes[1].set_title("제외 사유 상위", fontsize=9, loc="left")
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.suptitle("2. 데이터 정제 전후 비교", fontsize=11, x=0.01, ha="left")
    caption(fig, "PDBbind v2020 general 색인 19,443", "해당 없음(정제 집계)",
            "집계 — 평가 아님", "v0.9 · 2026-12-01")
    save(fig, "02_정제_전후", pd.concat([t.assign(종류="단계"), t2.assign(종류="사유")],
                                     ignore_index=True))


# ---------------------------------------------------------------- 3. pKd 분포
def fig03() -> None:
    aff = pd.read_parquet(ROOT / "data/processed/pdbbind_all/affinity.parquet")
    pred = pd.read_parquet(
        ROOT / "artifacts/models/pdbbind_all_r3/cold_protein/predictions.parquet",
        columns=["model", "fold", "system_id", "y_true"])
    used = pred[pred.model == "static_ligand"][["system_id", "fold", "y_true"]].drop_duplicates()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2))
    if "endpoint" in aff.columns and "value" in aff.columns:
        for ep, c in [("pKd", C["tab"]), ("pKi", C["alt"]), ("pIC50", C["base"])]:
            v = aff.loc[aff.endpoint == ep, "value"].dropna()
            if len(v):
                axes[0].hist(v, bins=40, alpha=0.55, label=f"{ep} (n={len(v):,})", color=c)
        axes[0].legend(fontsize=7)
    axes[0].set_title("엔드포인트별 분포 — ★합치지 않는다", fontsize=9, loc="left")
    axes[0].set_xlabel("값 (로그 눈금)"); axes[0].set_ylabel("복합체 수")
    for fold, c in [("train", C["tab"]), ("val", C["alt"]), ("test", C["gnn"]),
                    ("external_test", C["bad"])]:
        v = used.loc[used.fold == fold, "y_true"]
        if len(v):
            axes[1].hist(v, bins=30, histtype="step", lw=1.6,
                         label=f"{fold} (n={len(v):,})", color=c, density=True)
    axes[1].legend(fontsize=7)
    axes[1].set_title("fold 별 pKd (밀도)", fontsize=9, loc="left")
    axes[1].set_xlabel("pKd")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("3. pKd 분포", fontsize=11, x=0.01, ha="left")
    caption(fig, "PDBbind v2020 · pKd 4,070 (모델이 쓴 부분집합)", "해당 없음(라벨 분포)",
            "cold_protein 분할 · 평가 아님", "v0.9 · 2026-12-01")
    t = used.groupby("fold").y_true.agg(["size", "mean", "std", "min", "max"]).reset_index()
    save(fig, "03_pKd_분포", t)


# ------------------------------------------------------- 4. Feature 그룹별 개수
def fig04() -> None:
    reg = need(ROOT / "artifacts/features/pdbbind_all_r3/feature_registry.json", "feature_registry")
    if reg is None:
        return
    d = json.loads(reg.read_text())
    cols = d.get("columns") or d.get("features") or []
    names = [c["name"] if isinstance(c, dict) else str(c) for c in cols]
    if not names:
        feat = pd.read_parquet(ROOT / "artifacts/features/pdbbind_all_r3/features.parquet")
        names = list(feat.columns)
    pref = {"md_": "MD 요약", "en_": "계산 에너지", "prot_": "단백질 조성",
            "st_": "정적 계면 기하", "lig_": "리간드 성질", "fus_": "융합(교차)"}
    group = []
    for n in names:
        g = next((v for k, v in pref.items() if n.startswith(k)), "기타·메타")
        group.append(g)
    t = pd.Series(group).value_counts().rename_axis("그룹").reset_index(name="열 수")
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    y = np.arange(len(t))[::-1]
    ax.barh(y, t["열 수"], color=[C["alt"] if "MD" in g or "에너지" in g else C["tab"]
                                  for g in t["그룹"]])
    for yy, v in zip(y, t["열 수"]):
        ax.text(v, yy, f" {v}", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(t["그룹"], fontsize=8)
    ax.set_xlabel("열 수"); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"4. Feature 그룹별 개수 (총 {len(names)}열)", fontsize=11, loc="left")
    caption(fig, "artifacts/features/pdbbind_all_r3 (복제본 3개)", "표형 모델 입력 공간",
            "집계 — 평가 아님", "v0.9 · 2026-12-01")
    save(fig, "04_Feature_그룹", t)


# -------------------------------------------------- 5. 모델별 MAE / RMSE
def fig05() -> None:
    sb = need(ROOT / "artifacts/audit/20261130_phase1/scoreboard.csv", "phase1 scoreboard")
    if sb is None:
        return
    s = pd.read_csv(sb)
    s = s[(s.cohort == "full") & s.fold.isin(["test", "external_test"])]
    keep = ["tuned_static", "static_ligand", "static_ligand_md", "static_ligand_energy",
            "full_tabular", "teacher_sed", "teacher_dynamic", "train_median"]
    s = s[s.model.isin(keep)]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6), sharey=True)
    for ax, fold in zip(axes, ["test", "external_test"]):
        d = (s[s.fold == fold].sort_values("mae_predavg")
             .drop_duplicates("model"))
        y = np.arange(len(d))[::-1]
        col = [C["base"] if m == "train_median" else
               (C["gnn"] if m.startswith("teacher") else C["tab"]) for m in d.model]
        ax.barh(y, d.mae_predavg, color=col, height=0.6)
        lo = d.mae_predavg - d.mae_ci_low
        hi = d.mae_ci_high - d.mae_predavg
        ax.errorbar(d.mae_predavg, y, xerr=[lo, hi], fmt="none", ecolor="#333", lw=0.9, capsize=2)
        for yy, (m, v, r) in enumerate(zip(d.model, d.mae_predavg, d.rmse_predavg)):
            ax.text(0.02, len(d) - 1 - yy, f"{m}  MAE {v:.3f} · RMSE {r:.3f}",
                    fontsize=7, va="center")
        ax.set_yticks([]); ax.set_xlabel("MAE (pKd 로그 단위 · 작을수록 좋음)")
        ax.set_title(f"{fold}  (n={int(d.n_systems.iloc[0])})", fontsize=9, loc="left")
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle("5. 모델별 MAE / RMSE — 가로선은 군집 부트스트랩 95% CI",
                 fontsize=11, x=0.01, ha="left")
    caption(fig, "PDBbind v2020 · pKd · cold_protein 분할",
            "표형 XGBoost(파랑) · GNN(주황) · 중앙값 기준선(회색)",
            "예측평균(시드 3개) · 군집 부트스트랩 2000회 · test 는 탐색적",
            "v0.9 · Phase 1 통일 점수판 · 2026-12-01")
    save(fig, "05_모델별_MAE_RMSE",
         s[["model", "run", "fold", "mae_predavg", "mae_ci_low", "mae_ci_high",
            "rmse_predavg", "mae_seedspread", "n_systems"]])


# ------------------------------------------------ 6·7. MD / 에너지 추가 효과
def _add_effect(name: str, title: str, pairs: list[tuple[str, str, str]], note: str) -> None:
    sb = ROOT / "artifacts/audit/20261130_phase1/scoreboard.csv"
    if not sb.exists():
        MISSING.append(f"{title} ← scoreboard.csv")
        return
    s = pd.read_csv(sb)
    s = s[(s.cohort == "full") & s.fold.isin(["test", "external_test"])]
    rows = []
    for label, a, b in pairs:
        for fold in ("test", "external_test"):
            ra = s[(s.model == a) & (s.fold == fold)]
            rb = s[(s.model == b) & (s.fold == fold)]
            if ra.empty or rb.empty:
                continue
            rows.append(dict(비교=label, fold=fold, 기준모델=a, 기준MAE=ra.mae_predavg.iloc[0],
                             추가모델=b, 추가MAE=rb.mae_predavg.iloc[0],
                             차이=rb.mae_predavg.iloc[0] - ra.mae_predavg.iloc[0],
                             기준시드폭=ra.mae_seedspread.iloc[0],
                             추가시드폭=rb.mae_seedspread.iloc[0]))
    t = pd.DataFrame(rows)
    if t.empty:
        MISSING.append(f"{title} ← 모델 짝을 찾지 못함")
        return
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    x = np.arange(len(t))
    ax.bar(x - 0.18, t.기준MAE, width=0.34, label="기준 (추가 전)", color=C["base"])
    ax.bar(x + 0.18, t.추가MAE, width=0.34, label="추가 후", color=C["alt"])
    for i, r in enumerate(t.itertuples()):
        ax.text(i, max(r.기준MAE, r.추가MAE) + 0.012,
                f"{r.차이:+.4f}", ha="center", fontsize=7.5,
                color=C["ok"] if r.차이 < 0 else C["bad"])
        sp = max(r.기준시드폭 if np.isfinite(r.기준시드폭) else 0,
                 r.추가시드폭 if np.isfinite(r.추가시드폭) else 0)
        if sp > 0:
            ax.plot([i - 0.33, i + 0.33], [r.기준MAE + sp] * 2, ls=":", lw=0.9, color="#777")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r.비교}\n{r.fold}" for r in t.itertuples()], fontsize=7)
    ax.set_ylabel("MAE"); ax.legend(fontsize=7, loc="lower right")
    ax.set_ylim(0, max(t[["기준MAE", "추가MAE"]].max()) * 1.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, fontsize=11, loc="left")
    caption(fig, "PDBbind v2020 · pKd · cold_protein", "표형 XGBoost (시드 3개 예측평균)",
            f"{note} · 점선 = 시드 폭(이보다 작은 차이는 잡음)",
            "v0.9 · Phase 1 통일 점수판 · 2026-12-01")
    save(fig, name, t)


def fig06() -> None:
    _add_effect("06_MD_추가효과", "6. MD 추가 전후 성능",
                [("정적+리간드 → +MD", "static_ligand", "static_ligand_md")],
                "짝 비교 판정은 모두 불유의(CI 가 0 포함)")


def fig07() -> None:
    _add_effect("07_에너지_추가효과", "7. 에너지 추가 전후 성능 (음성 대조 포함)",
                [("→ +에너지", "static_ligand", "static_ligand_energy"),
                 ("→ +에너지(셔플)", "static_ligand", "static_ligand_energy_SHUFFLED")],
                "★ 셔플 대조와 구분되지 않으면 에너지 정보가 쓰이지 않은 것")


# ------------------------------------------------------- 8. 실제값 vs 예측값
def fig08() -> None:
    p = ROOT / "artifacts/models/pdbbind_all_r3/cold_protein/predictions.parquet"
    if not p.exists():
        MISSING.append("8. 산점도 ← predictions.parquet")
        return
    d = pd.read_parquet(p)
    d = d[(d.cohort == "full") & (d.model == "static_ligand")]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.0))
    for ax, fold in zip(axes, ["test", "external_test"]):
        g = d[d.fold == fold].groupby("system_id").agg(
            y=("y_true", "first"), p=("y_pred", "mean"))
        ax.scatter(g.y, g.p, s=12, alpha=0.45, color=C["tab"], edgecolor="none")
        lim = [min(g.y.min(), g.p.min()) - 0.3, max(g.y.max(), g.p.max()) + 0.3]
        ax.plot(lim, lim, ls="--", lw=0.9, color="#555")
        mae = (g.y - g.p).abs().mean()
        r = np.corrcoef(g.y, g.p)[0, 1]
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_title(f"{fold} (n={len(g)})\nMAE {mae:.3f} · Pearson r {r:.3f}",
                     fontsize=9, loc="left")
        ax.set_xlabel("실험 pKd"); ax.set_ylabel("예측 pKd")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("8. 실제값과 예측값 — 최종 배포 모델", fontsize=11, x=0.01, ha="left")
    caption(fig, "PDBbind v2020 · pKd · cold_protein", "static_ligand (XGBoost · 시드 3개 평균)",
            "점선 = 완벽한 예측 · test 는 유사도 오염으로 탐색적",
            "v0.9 · 복제본 3개 저장소 · 2026-12-01")
    t = d.groupby(["fold", "system_id"]).agg(y_true=("y_true", "first"),
                                             y_pred=("y_pred", "mean")).reset_index()
    save(fig, "08_실제값_예측값", t)


# ------------------------------------------- 9. Feature Importance / SHAP
def fig09() -> None:
    base = ROOT / "artifacts/audit/20261130_features"
    files = {"gain (XGBoost)": base / "group_gain.csv",
             "SHAP |기여|": base / "group_shap.csv",
             "순열 중요도 (val)": base / "group_permutation_val.csv"}
    have = {k: pd.read_csv(v) for k, v in files.items() if v.exists()}
    if not have:
        MISSING.append("9. Feature Importance ← group_*.csv")
        return
    fig, axes = plt.subplots(1, len(have), figsize=(3.6 * len(have), 3.2))
    axes = np.atleast_1d(axes)
    tables = []
    for ax, (k, d) in zip(axes, have.items()):
        vcol = next((c for c in d.columns if d[c].dtype.kind in "fi"), None)
        gcol = next((c for c in d.columns if d[c].dtype.kind == "O"), None)
        if vcol is None or gcol is None:
            continue
        dd = d.sort_values(vcol, ascending=False).head(8).iloc[::-1]
        ax.barh(np.arange(len(dd)), dd[vcol], color=C["tab"])
        ax.set_yticks(np.arange(len(dd)))
        ax.set_yticklabels([str(x)[:18] for x in dd[gcol]], fontsize=7)
        ax.set_title(k, fontsize=9, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        tables.append(d.assign(지표=k))
    fig.suptitle("9. Feature 중요도 — ★ gain·SHAP 은 '썼나', 순열은 '도움이 됐나'",
                 fontsize=10, x=0.01, ha="left")
    caption(fig, "PDBbind v2020 · pKd · train(gain·SHAP) / val(순열)",
            "full_tabular (XGBoost)",
            "★ SHAP 은 shap 패키지가 아니라 XGBoost 내장 pred_contribs",
            "v0.9 · Phase 1 감사 · 2026-12-01")
    save(fig, "09_Feature_중요도", pd.concat(tables, ignore_index=True) if tables else None)


# ----------------------------------------------------------- 10. 학습곡선
def fig10() -> None:
    lc = ROOT / "STATUS_REVIEW/13_그래프_학습곡선/learning_curve.csv"
    oh = ROOT / "artifacts/audit/20261201_diagnose/overfit_history.csv"
    panels = []
    if lc.exists():
        panels.append(("본 실험 (GNN 교사·학생)", pd.read_csv(lc)))
    if oh.exists():
        panels.append(("진단 과적합 시험 (20개)", pd.read_csv(oh)))
    if not panels:
        MISSING.append("10. 학습곡선 ← learning_curve.csv / overfit_history.csv")
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.2))
    axes = np.atleast_1d(axes)
    for ax, (title, d) in zip(axes, panels):
        # 두 CSV 의 열 이름이 다르다(본 실험은 한국어 열). 있는 것을 찾아 쓴다 —
        # 하드코딩하면 한쪽이 조용히 빈 그림이 된다.
        key = next((c for c in ("블록", "block", "trial", "model") if c in d.columns), None)
        ycol = next((c for c in ("손실", "loss", "mae", "train_loss") if c in d.columns), None)
        if key is None or ycol is None:
            ax.text(0.5, 0.5, "열 이름을 찾지 못함", ha="center", transform=ax.transAxes)
            continue
        for name, g in list(d.groupby(key))[:5]:
            ax.plot(g["epoch"], g[ycol], lw=1.1, label=str(name)[:24])
        ax.legend(fontsize=6)
        ax.set_ylabel("train loss" if ycol in ("손실", "loss", "train_loss") else "MAE (학습 표본)")
        ax.set_xlabel("epoch"); ax.set_title(title, fontsize=9, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("10. 학습곡선", fontsize=11, x=0.01, ha="left")
    caption(fig, "왼쪽: 본 실험 로그에서 추출 · 오른쪽: 진단 과적합 시험",
            "GNN (StaticGNN / DynamicTeacher)",
            "★ 본 실험은 **epoch 별 validation 손실을 기록하지 않았다** → "
            "왼쪽 곡선만으로 과적합을 판정할 수 없다",
            "v0.9 · 2026-12-01")
    save(fig, "10_학습곡선", panels[-1][1])


# ------------------------------------------- 11. ★ GNN 예측 붕괴와 그 해소
def fig11() -> None:
    f = ROOT / "artifacts/audit/20261130_phase2/fix_vs_original.csv"
    bs = ROOT / "artifacts/audit/20261201_diagnose/batch_sweep.csv"
    if not f.exists() or not bs.exists():
        MISSING.append("11. 붕괴 현상 ← fix_vs_original.csv / batch_sweep.csv")
        return
    d = pd.read_csv(f)
    b = pd.read_csv(bs)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4))
    # ★ 이 열 이름은 한 번 바뀌었다(`예측SD_라벨SD` → `SD비`). 이름을 박아 두면
    #   CSV 를 고칠 때 그림이 조용히 깨진다 → 있는 이름을 찾아 쓰고, 둘 다 없으면
    #   무엇이 없는지 적는다.
    sd_col = next((c for c in ("SD비", "예측SD_라벨SD", "ratio") if c in d.columns), None)
    if sd_col is None:
        MISSING.append(f"11. 붕괴 현상 ← fix_vs_original.csv 에 SD 비 열이 없다 "
                       f"(있는 열: {list(d.columns)})")
        return
    t = d[d.fold == "test"].pivot_table(index="모델", columns="예산", values=sd_col)
    # ★ 3시드 재학습(원격 4090·150 epoch·조기종료)의 값을 **세 번째 계열**로 넣는다.
    #   1시드 때의 "배치를 키우니 해소됐다" 는 test 에서만 맞다 — external 에서는
    #   3시드로 다시 돌려도 4변종 중 2개가 문턱 아래다. 그림이 '해소' 만 보이면
    #   거짓이 된다.
    lcr = ROOT / "artifacts/audit/20261130_phase2/learning_check_remote.csv"
    new3, ext3 = {}, {}
    if lcr.exists():
        r = pd.read_csv(lcr)
        r = r[r.단위 == "예측평균"]
        for row in r.itertuples():
            key = row.model.replace("p2_", "")
            if row.fold == "test":
                new3[key] = row.비율
            elif row.fold == "external_test":
                ext3[key] = row.비율
    series = [("유효배치4", C["bad"], t.get("배치4")),
              ("유효배치32", C["ok"], t.get("배치32")),
              ("유효배치32·3시드", C["tab"],
               pd.Series({m: new3.get(m, np.nan) for m in t.index}))]
    x = np.arange(len(t))
    w = 0.26
    for k, (lab, col, vals) in enumerate(series):
        if vals is None:
            continue
        axes[0].bar(x + (k - 1) * w, vals.reindex(t.index), width=w * 0.92,
                    label=lab, color=col)
    axes[0].axhline(0.10, ls="--", lw=1.0, color="#333")
    axes[0].text(len(t) - 0.5, 0.105, "학습 성립 문턱 0.10", fontsize=6.5, ha="right")
    # external 은 3시드에서도 못 넘은 변종이 있다 — 숫자를 그림 안에 적는다
    if ext3:
        fail = {k: v for k, v in ext3.items() if v < 0.10}
        if fail:
            axes[0].text(0.02, 0.97,
                         "★ external 은 3시드에서도 미달: "
                         + ", ".join(f"{k} {v:.3f}" for k, v in sorted(fail.items())),
                         transform=axes[0].transAxes, fontsize=6.2, va="top", color="#8a1c1c")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m.replace("p2_", "") for m in t.index], fontsize=7, rotation=12)
    axes[0].set_ylabel("예측 표준편차 / 라벨 표준편차")
    axes[0].legend(fontsize=6.5)
    axes[0].set_title("붕괴와 그 해소 (test · 1시드 vs 3시드)", fontsize=9, loc="left")
    for n, mk in [(20, "o"), (50, "s")]:
        g = b[b.n_systems == n].sort_values("batch_size")
        axes[1].plot(g.batch_size, g.final_mae, marker=mk, lw=1.3,
                     label=f"표본 {n}개", color=C["tab"] if n == 20 else C["alt"])
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("배치 크기 (유효)"); axes[1].set_ylabel("과적합 시험 MAE")
    axes[1].legend(fontsize=7)
    axes[1].set_title("배치 크기가 붕괴를 가른다", fontsize=9, loc="left")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("11. ★ GNN 예측값 붕괴 현상과 원인", fontsize=11, x=0.01, ha="left")
    caption(fig, "왼쪽: Phase 2 코호트(pKd ∩ MD · train 587) · 오른쪽: 진단 표본 20·50개",
            "StaticGNN / DynamicTeacher / FrameGNN",
            "왼쪽 = test 예측 분산 · 오른쪽 = 검증 없는 과적합 시험(외울 수 있는가)",
            "v0.10 · 2026-12-01 · 3시드 계열은 원격 RTX 4090·150 epoch·조기종료 "
            "(기계 교란 상한 0.051) · 오른쪽은 1회 실행")
    extra = pd.DataFrame([dict(모델=k, 예산="배치32·3시드", fold=f, SD비=v, 패널="왼쪽")
                          for f, src in (("test", new3), ("external_test", ext3))
                          for k, v in src.items()])
    save(fig, "11_GNN_예측붕괴",
         pd.concat([d.assign(패널="왼쪽"), extra, b.assign(패널="오른쪽")],
                   ignore_index=True))


# ------------------------------------- 12. 단백질 유사도와 예측 성능의 관계
def fig12() -> None:
    mi = ROOT / "artifacts/audit/20261130_phase1/max_identity.csv"
    pr = ROOT / "artifacts/models/pdbbind_all_r3/cold_protein/predictions.parquet"
    if not mi.exists() or not pr.exists():
        MISSING.append("12. 유사도-성능 ← max_identity.csv / predictions.parquet")
        return
    m = pd.read_csv(mi)
    m = m[m.other_fold == "train"][["external", "max_identity"]].rename(
        columns={"external": "system_id"})
    d = pd.read_parquet(pr)
    d = d[(d.cohort == "full") & (d.model == "static_ligand") & (d.fold == "external_test")]
    g = d.groupby("system_id").agg(y=("y_true", "first"), p=("y_pred", "mean")).reset_index()
    g["ae"] = (g.y - g.p).abs()
    j = g.merge(m, on="system_id", how="inner")
    if j.empty:
        MISSING.append("12. 유사도-성능 ← 조인 결과 0행")
        return
    r = np.corrcoef(j.max_identity, j.ae)[0, 1]
    j["구간"] = pd.cut(j.max_identity, [0, 0.25, 0.30, 0.35, 1.0],
                     labels=["<0.25", "0.25–0.30", "0.30–0.35", "≥0.35"])
    binned = j.groupby("구간", observed=True).ae.agg(["size", "mean"]).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.3))
    axes[0].scatter(j.max_identity, j.ae, s=16, alpha=0.6, color=C["tab"], edgecolor="none")
    axes[0].set_xlabel("train 과의 최대 단백질 서열 동일성")
    axes[0].set_ylabel("절대 오차 |실제−예측|")
    axes[0].set_title(f"external 복합체별 (n={len(j)}) · Pearson r={r:+.3f}",
                      fontsize=9, loc="left")
    axes[1].bar(binned["구간"].astype(str), binned["mean"], color=C["alt"], width=0.6)
    for i, row in binned.iterrows():
        axes[1].text(i, row["mean"], f"n={int(row['size'])}", ha="center",
                     va="bottom", fontsize=7)
    axes[1].set_ylabel("평균 절대 오차")
    axes[1].set_title("동일성 구간별 평균 오차", fontsize=9, loc="left")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("12. 단백질 유사도와 예측 성능의 관계", fontsize=11, x=0.01, ha="left")
    caption(fig, "external(CASF-2016 core · pKd 107) vs train — **전수 정렬(프리필터 없음)**",
            "static_ligand (XGBoost · 시드 3개 평균)",
            "동일성은 identity ≥0.30 · coverage ≥0.50 · 정렬길이 ≥50 기준의 최대값. "
            "* 최대 0.440 이므로 '고동일성 구간'이 존재하지 않는다",
            "v0.9 · Phase 1 전수 측정 · 2026-12-01")
    save(fig, "12_유사도_성능관계", j)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print("PORTFOLIO_ASSETS 시각화 생성")
    for fn in (fig01, fig02, fig03, fig04, fig05, fig06, fig07, fig08, fig09,
               fig10, fig11, fig12):
        try:
            fn()
        except Exception as exc:                       # 하나가 실패해도 나머지는 만든다
            MISSING.append(f"{fn.__name__} ← {type(exc).__name__}: {exc}")
            print(f"  ❌ {fn.__name__}: {type(exc).__name__}: {exc}")
    (OUT / "MISSING.txt").write_text(
        ("만들지 못한 자료\n" + "\n".join(f"- {m}" for m in MISSING)) if MISSING
        else "만들지 못한 자료 없음\n", encoding="utf-8")
    print(f"\n만들지 못한 것 {len(MISSING)}건 → PORTFOLIO_ASSETS/MISSING.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
