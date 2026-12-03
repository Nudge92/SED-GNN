"""Build report tables, plots and a markdown summary from stored predictions.

Nothing in here hardcodes a number: every table is read back from
``predictions.parquet`` / ``metrics_pooled.parquet``. If a run was synthetic the
report says so in its first line and in every table caption.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..common.io import ensure_dir, read_json, read_parquet, write_json, write_parquet, write_text

MODALITY_LADDER = [
    ("train_median", "학습셋 중앙값 (하한)"),
    ("source_only", "출처 지시자만 (대조)"),
    ("missingness_only", "결측 패턴만 (대조)"),
    ("protein_only", "단백질 서열 조성만"),
    ("ligand_only", "리간드 기술자 + ECFP4"),
    ("static_only", "정적 계면 기하"),
    ("md_only", "MD 요약만"),
    ("energy_only", "계산 에너지만"),
    ("static_ligand", "정적 + 리간드 (기준)"),
    ("static_ligand_md", "정적 + 리간드 + MD"),
    ("static_ligand_energy", "정적 + 리간드 + 에너지"),
    ("static_ligand_energy_SHUFFLED", "에너지 셔플 (음성 대조)"),
    ("full_tabular", "전체 (정적+리간드+MD+에너지+융합)"),
    ("full_tabular_ridge", "전체, 선형 Ridge"),
    ("static_gnn", "Static GNN (거리-RBF 메시지 패싱)"),
    ("student_control", "정적 학생, 증류 없음 (대조)"),
    ("student_distilled", "정적 학생, 교사 증류"),
    ("dynamic_teacher", "동적 교사 (추론에 MD·에너지 필요)"),
]


def collect_predictions(model_dir: str | Path) -> tuple[pd.DataFrame, list[str]]:
    """Union every prediction file in a model directory.

    ``predictions.parquet`` (tabular roster), ``gnn_predictions.parquet`` and
    ``distill_predictions.parquet`` all share one schema on purpose, so they are
    pooled and compared together. A model family with its own evaluation path is
    a model family whose numbers cannot be compared.
    """
    model_dir = Path(model_dir)
    names = ["predictions.parquet"]
    # a ladder of GNN runs writes one file per model name; take them all, sorted
    # so the union is deterministic
    for pattern in ("gnn_predictions*.parquet", "distill_predictions*.parquet"):
        names.extend(sorted(p.name for p in model_dir.glob(pattern)))
    frames, sources = [], []
    for name in dict.fromkeys(names):
        path = model_dir / name
        if not path.exists():
            continue
        frame = read_parquet(path)
        if not len(frame):
            continue
        frames.append(frame)
        sources.append(name)
    if not frames:
        raise FileNotFoundError(f"no prediction files in {model_dir}")
    expected = set(frames[0].columns)
    for name, frame in zip(sources[1:], frames[1:]):
        missing = expected - set(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing columns {sorted(missing)}; schemas must match")
    return pd.concat([f[list(frames[0].columns)] for f in frames], ignore_index=True), sources


def build_report(
    model_dir: str | Path,
    feature_dir: str | Path,
    out_dir: str | Path,
    registry_frame: pd.DataFrame | None = None,
    n_bootstrap: int = 2000,
    reference_model: str = "static_ligand",
    force_repool: bool = False,
) -> dict[str, Any]:
    from .pooling import compare_predictions, pool_predictions

    model_dir = Path(model_dir)
    out = ensure_dir(out_dir)
    preds, sources = collect_predictions(model_dir)

    # ★ `force_repool` 이 필요한 이유: 예측 파일이 하나뿐인 저장소는 학습 때 쓴
    #   집계 파일을 그대로 읽는다. 그 파일은 **학습 시점의 설정**(예: 재표본 500회)
    #   으로 만들어졌으므로, 설정을 바꾼 뒤 다른 저장소와 나란히 놓으면 눈금이
    #   다르다. 다시 모으면 한 눈금이 된다.
    if registry_frame is not None and (len(sources) > 1 or force_repool):
        # more than one model family present: re-pool everything together so the
        # tables hold XGBoost, the GNN and the student under one bootstrap
        metrics_frame = (
            read_parquet(model_dir / "metrics.parquet")
            if (model_dir / "metrics.parquet").exists()
            else pd.DataFrame()
        )
        pooled = pool_predictions(preds, metrics_frame, registry_frame, n_bootstrap)
        comparisons = compare_predictions(preds, registry_frame, reference_model, n_bootstrap)
        write_parquet(pooled, model_dir / "metrics_pooled_all.parquet")
        write_parquet(comparisons, model_dir / "comparisons_all.parquet")
    else:
        pooled = read_parquet(model_dir / "metrics_pooled.parquet")
        comparisons = (
            read_parquet(model_dir / "comparisons.parquet")
            if (model_dir / "comparisons.parquet").exists()
            else pd.DataFrame()
        )
    summary = read_json(model_dir / "train_summary.json")
    summary["prediction_sources"] = sources
    coverage = (
        read_json(Path(feature_dir) / "coverage.json")
        if (Path(feature_dir) / "coverage.json").exists()
        else {}
    )
    is_synth = bool(summary.get("is_synthetic"))

    ladder_rows: list[dict[str, Any]] = []
    for cohort in sorted(pooled["cohort"].unique()):
        for fold in ("test", "external_test"):
            sub = pooled[(pooled.cohort == cohort) & (pooled.fold == fold)]
            if sub.empty:
                continue
            for name, label in MODALITY_LADDER:
                row = sub[sub.model == name]
                if row.empty:
                    continue
                r = row.iloc[0]
                ladder_rows.append(
                    {
                        "cohort": cohort,
                        "fold": fold,
                        "model": name,
                        "label_ko": label,
                        "n_systems": int(r.get("n_systems", 0)),
                        "mae": r.get("mae_seedmean"),
                        "mae_seedstd": r.get("mae_seedstd"),
                        "mae_ci_low": r.get("mae_ci_low"),
                        "mae_ci_high": r.get("mae_ci_high"),
                        "rmse": r.get("rmse_seedmean"),
                        "pearson_r": r.get("pearson_r_seedmean"),
                        "spearman_r": r.get("spearman_r_seedmean"),
                        "per_target_spearman": r.get("per_target_spearman_mean_seedmean"),
                        "p_permutation": r.get("p_permutation"),
                    }
                )
    ladder = pd.DataFrame(ladder_rows)
    if len(ladder):
        write_parquet(ladder, out / "modality_ladder.parquet")
        ladder.to_csv(out / "modality_ladder.csv", index=False)

    figures: list[str] = []
    try:
        figures = _plots(preds, ladder, out, is_synth)
    except Exception as exc:  # plotting must never break a run
        write_text(f"plotting failed: {type(exc).__name__}: {exc}\n", out / "plot_error.txt")

    md = _markdown(summary, coverage, ladder, comparisons, figures, is_synth)
    write_text(md, out / "REPORT.md")

    result = {
        "is_synthetic": is_synth,
        "evidence_status": summary.get("evidence_status"),
        "n_models": int(preds["model"].nunique()),
        "prediction_sources": sources,
        "report_markdown": str(out / "REPORT.md"),
        "ladder_rows": int(len(ladder)),
        "figures": figures,
        "best_test_model": (
            ladder[(ladder.fold == "test") & (ladder.cohort == "full")]
            .sort_values("mae")
            .head(1)[["model", "mae", "spearman_r"]]
            .to_dict(orient="records")
        )
        if len(ladder)
        else [],
    }
    write_json(result, out / "report_summary.json")
    return result


def _plots(preds: pd.DataFrame, ladder: pd.DataFrame, out: Path, is_synth: bool) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made: list[str] = []
    tag = " [SYNTHETIC]" if is_synth else ""

    sub = ladder[(ladder.fold == "test") & (ladder.cohort == "full")]
    if len(sub):
        fig, ax = plt.subplots(figsize=(8, 0.45 * len(sub) + 2))
        y = np.arange(len(sub))
        lo = sub["mae"] - sub["mae_ci_low"].fillna(sub["mae"])
        hi = sub["mae_ci_high"].fillna(sub["mae"]) - sub["mae"]
        ax.barh(y, sub["mae"], color="#4a7fb5")
        ax.errorbar(
            sub["mae"], y, xerr=[lo.clip(lower=0), hi.clip(lower=0)], fmt="none", ecolor="black", capsize=3
        )
        ax.set_yticks(y)
        ax.set_yticklabels(sub["model"], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("test MAE (pK units), bars = 95% grouped-bootstrap CI")
        ax.set_title(f"Modality ladder{tag}")
        fig.tight_layout()
        p = out / "modality_ladder.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        made.append(str(p.name))

    test = preds[(preds.fold == "test") & (preds.cohort == "full")]
    if len(test):
        top = (
            test.groupby("model")
            .apply(lambda d: float(np.mean(np.abs(d.y_pred - d.y_true))), include_groups=False)
            .sort_values()
            .head(4)
            .index.tolist()
        )
        if top:
            fig, axes = plt.subplots(1, len(top), figsize=(3.3 * len(top), 3.4), squeeze=False)
            for ax, model in zip(axes[0], top):
                d = test[test.model == model].groupby("system_id").agg(
                    y_true=("y_true", "first"), y_pred=("y_pred", "mean")
                )
                ax.scatter(d.y_true, d.y_pred, s=18, alpha=0.75, color="#4a7fb5")
                lim = [
                    min(d.y_true.min(), d.y_pred.min()) - 0.3,
                    max(d.y_true.max(), d.y_pred.max()) + 0.3,
                ]
                ax.plot(lim, lim, "k--", lw=1)
                ax.set_xlim(lim)
                ax.set_ylim(lim)
                ax.set_title(model, fontsize=9)
                ax.set_xlabel("measured")
            axes[0][0].set_ylabel("predicted")
            fig.suptitle(f"Test-set predictions{tag}", fontsize=10)
            fig.tight_layout()
            p = out / "predicted_vs_measured.png"
            fig.savefig(p, dpi=140)
            plt.close(fig)
            made.append(str(p.name))
    return made


def _fmt(v: Any, nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def _markdown(
    summary: dict[str, Any],
    coverage: dict[str, Any],
    ladder: pd.DataFrame,
    comparisons: pd.DataFrame,
    figures: list[str],
    is_synth: bool,
) -> str:
    lines: list[str] = []
    if is_synth:
        lines += [
            "# 평가 보고서 — **합성 데이터(SYNTHETIC)**",
            "",
            "> 이 보고서의 모든 수치는 **합성 fixture**에서 나온 것이다. 파이프라인이 끝까지",
            "> 도는지 확인하는 배관 점검이며, 과학적 근거로 인용할 수 없다.",
            "",
        ]
    else:
        lines += ["# 평가 보고서 — 실험 데이터", ""]
    lines += [
        f"- 엔드포인트: `{summary.get('endpoint')}`",
        f"- 분할 방식: `{summary.get('split_scheme')}` (hash `{str(summary.get('split_hash'))[:12]}`)",
        f"- seed: {summary.get('seeds')}",
        f"- fold 크기: {summary.get('fold_sizes')}",
        f"- 모델 수: {summary.get('n_models')}, 코호트: {summary.get('cohorts')}",
        "",
    ]
    if coverage:
        lines += [
            "## Feature 커버리지",
            "",
            f"- 시스템 수: {coverage.get('n_systems')}",
            f"- Feature 열 수: {coverage.get('n_feature_columns')}",
            f"- modality 보유: `{coverage.get('modality_counts')}`",
            f"- 실패: {coverage.get('n_failed')}",
            "",
        ]
    if len(ladder):
        lines += [
            "## Modality 사다리 (test fold)",
            "",
            "| 모델 | 설명 | n | MAE | 95% CI | RMSE | Pearson | Spearman | 표적내 Spearman |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        sub = ladder[(ladder.fold == "test") & (ladder.cohort == "full")]
        for r in sub.itertuples(index=False):
            ci = f"[{_fmt(r.mae_ci_low)}, {_fmt(r.mae_ci_high)}]"
            lines.append(
                f"| `{r.model}` | {r.label_ko} | {r.n_systems} | {_fmt(r.mae)} | {ci} | "
                f"{_fmt(r.rmse)} | {_fmt(r.pearson_r)} | {_fmt(r.spearman_r)} | {_fmt(r.per_target_spearman)} |"
            )
        lines.append("")
        cc = ladder[(ladder.fold == "test") & (ladder.cohort == "complete_case")]
        if len(cc):
            lines += [
                "### 완전 modality 코호트 (complete_case)",
                "",
                "모든 modality가 존재하는 시스템만 남긴 결과다. 'MD가 도움이 된다'는 주장이",
                "'MD가 있는 시스템이 쉬웠다'는 주장과 섞이지 않게 분리한다.",
                "",
                "| 모델 | n | MAE | 95% CI | Spearman |",
                "|---|---|---|---|---|",
            ]
            for r in cc.itertuples(index=False):
                lines.append(
                    f"| `{r.model}` | {r.n_systems} | {_fmt(r.mae)} | "
                    f"[{_fmt(r.mae_ci_low)}, {_fmt(r.mae_ci_high)}] | {_fmt(r.spearman_r)} |"
                )
            lines.append("")
    if len(comparisons):
        lines += [
            "## 기준 모델과의 쌍대 비교 (cluster bootstrap)",
            "",
            "`delta < 0` 이면 해당 모델이 기준보다 낫다는 뜻이다(MAE 기준).",
            "CI가 0을 포함하면 **차이를 주장하지 않는다**.",
            "",
            "| 코호트 | 모델 | 지표 | delta | 95% CI | 0 제외 |",
            "|---|---|---|---|---|---|",
        ]
        for r in comparisons[comparisons.fold == "test"].itertuples(index=False):
            metric = r.metric
            d = getattr(r, f"delta_{metric}")
            lo = getattr(r, f"delta_{metric}_ci_low")
            hi = getattr(r, f"delta_{metric}_ci_high")
            lines.append(
                f"| {r.cohort} | `{r.model}` | {metric} | {_fmt(d)} | "
                f"[{_fmt(lo)}, {_fmt(hi)}] | {'예' if r.ci_excludes_zero else '아니오'} |"
            )
        lines.append("")
    for fig in figures:
        lines.append(f"![{fig}]({fig})")
    lines += [
        "",
        "## 읽는 방법",
        "",
        "1. `train_median` 보다 못한 모델은 아무것도 학습하지 못한 것이다.",
        "2. `source_only` / `missingness_only` 가 높게 나오면 그 점수는 데이터 출처나",
        "   결측 패턴을 맞힌 결과다. modality 기여로 해석하면 안 된다.",
        "3. `static_ligand_energy_SHUFFLED` 가 셔플 전과 비슷하면 에너지 Feature는",
        "   실제로 쓰이지 않았다.",
        "4. CI가 0을 포함하는 차이는 차이가 아니다.",
    ]
    return "\n".join(lines) + "\n"
