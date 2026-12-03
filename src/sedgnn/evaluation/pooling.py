"""Pooling and paired comparison, shared by every model family.

One code path scores the tabular roster, the GNN and the distilled student, so
a new model family cannot quietly get its own evaluation. ``build_report``
unions every ``*predictions.parquet`` in a model directory before pooling, which
is what puts XGBoost and the GNN in the same table with the same bootstrap.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from .metrics import bootstrap_metrics, paired_difference, permutation_test


def group_vector(system_ids: Sequence[str], registry_frame: pd.DataFrame, column: str) -> list[str]:
    lookup = registry_frame.set_index("system_id")[column].to_dict()
    return [str(lookup.get(str(s), f"UNKNOWN::{s}")) for s in system_ids]


def pool_predictions(
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    registry_frame: pd.DataFrame,
    n_bootstrap: int,
) -> pd.DataFrame:
    """Seed-averaged metrics plus grouped bootstrap CIs on the seed-mean prediction.

    Both views are reported because they can disagree: the CI on the averaged
    prediction says "is this model's consensus better", while the spread across
    seeds says "is this model stable".

    Two columns, two quantities, and they are **not** interchangeable:

    * ``<metric>_seedmean`` -- mean of the per-seed metrics. Always the seed
      mean, for every model family (``seedmean_source`` says where it came
      from: the per-seed metrics file, or recomputed from the predictions).
    * ``<metric>_pooled`` -- the metric of the seed-averaged prediction.

    The averaged prediction is normally the better of the two, so filling one
    column with the other for a single model family tilts the comparison in
    that family's favour. That bug existed until 2026-11-30 and was worth
    0.013-0.058 log for the GNN family -- the same size as the effects this
    project measures.
    """
    rows: list[dict[str, Any]] = []
    # ``build_report`` 는 metrics.parquet 이 없으면 빈 DataFrame 을 넘긴다. 빈 표에는
    # model 열조차 없어서 그냥 참조하면 AttributeError 로 죽는다(테스트가 잡았다).
    has_metrics = {"model", "cohort", "fold"}.issubset(set(metrics.columns))
    for (model, cohort, fold), sub in predictions.groupby(["model", "cohort", "fold"]):
        per_seed = (
            metrics[(metrics.model == model) & (metrics.cohort == cohort) & (metrics.fold == fold)]
            if has_metrics
            else metrics.iloc[0:0]
        )
        avg = sub.groupby("system_id").agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
        groups = group_vector(list(avg.index), registry_frame, "protein_group")
        row: dict[str, Any] = {
            "model": model,
            "cohort": cohort,
            "fold": fold,
            "n_systems": int(len(avg)),
            "n_seeds": int(sub["seed"].nunique()),
            "is_synthetic": bool(sub["is_synthetic"].iloc[0]),
        }
        for metric in ("mae", "rmse", "pearson_r", "spearman_r", "per_target_spearman_mean"):
            if metric in per_seed.columns:
                vals = per_seed[metric].to_numpy(dtype=float)
                vals = vals[np.isfinite(vals)]
                row[f"{metric}_seedmean"] = float(np.mean(vals)) if vals.size else np.nan
                row[f"{metric}_seedstd"] = float(np.std(vals, ddof=1)) if vals.size > 1 else np.nan
        # ★ 한 열에 두 가지 양이 섞이지 않게 한다.
        #   per-seed metrics 파일이 없는 계열(GNN·증류)은 예전에 **예측평균** 값을
        #   `*_seedmean` 열에 적었다. 그러면 표형 행은 시드평균, GNN 행은 예측평균이
        #   되어 같은 열에서 비교할 수 없다. 실측 차이 0.013~0.058 log 이고
        #   (2026-11-30 · `artifacts/audit/20261130_phase1/seedmean_semantics.csv`)
        #   예측평균이 항상 더 좋아 보이므로 **GNN 쪽이 유리하게** 기울었다.
        #   → 파일에 행이 없으면 예측에서 시드별로 직접 계산한다.
        need = [m for m in ("mae", "rmse", "pearson_r", "spearman_r")
                if not np.isfinite(row.get(f"{m}_seedmean", np.nan))]
        # 출처 표시는 **MAE** 를 기준으로 한다(머리줄 지표). 어떤 지표만 파일에 있고
        # 어떤 건 없을 수 있어서, 전체를 한 라벨로 뭉개면 틀린 말이 된다.
        row["seedmean_source"] = "predictions_per_seed" if "mae" in need else "metrics_file"
        if need:
            from .metrics import regression_metrics as _reg
            per = [
                _reg(g["y_true"].to_numpy(float), g["y_pred"].to_numpy(float))
                for _, g in sub.groupby("seed")
            ]
            for metric in need:
                vals = np.asarray([pm.get(metric, np.nan) for pm in per], dtype=float)
                vals = vals[np.isfinite(vals)]
                row[f"{metric}_seedmean"] = float(np.mean(vals)) if vals.size else np.nan
                row[f"{metric}_seedstd"] = float(np.std(vals, ddof=1)) if vals.size > 1 else np.nan
        # Point estimates computed from the predictions themselves, so a model
        # family that does not write a per-seed metrics file (the GNN, the
        # student) still reports a number instead of NaN.
        y = avg["y_true"].to_numpy(float)
        yp = avg["y_pred"].to_numpy(float)
        if len(avg):
            from .metrics import per_target_ranking, regression_metrics

            direct = regression_metrics(y, yp)
            direct.update(per_target_ranking(y, yp, groups))
            for key, value in direct.items():
                row.setdefault(f"{key}_pooled", value)
            # 마지막 안전망: 시드별로도 정의되지 않는 지표(상수 예측의 상관계수 등)만
            # 여기서 채운다. 위에서 시드별로 계산하므로 MAE/RMSE 는 걸리지 않는다.
            # ★ `seedmean_source` 를 덮어쓰지 않는다 — 그 열은 MAE 의 출처를 뜻하고,
            #   상관계수가 정의되지 않았다는 사실은 별 열에 적는다.
            undefined: list[str] = []
            for metric in ("mae", "rmse", "pearson_r", "spearman_r"):
                if not np.isfinite(row.get(f"{metric}_seedmean", np.nan)):
                    row[f"{metric}_seedmean"] = direct.get(metric, np.nan)
                    undefined.append(metric)
            row["seedmean_undefined_metrics"] = ",".join(undefined)
        if len(avg) >= 5:
            row.update(
                bootstrap_metrics(
                    avg["y_true"].to_numpy(float),
                    avg["y_pred"].to_numpy(float),
                    groups,
                    n_resamples=n_bootstrap,
                )
            )
            if fold in ("test", "external_test"):
                row.update(
                    permutation_test(
                        avg["y_true"].to_numpy(float),
                        avg["y_pred"].to_numpy(float),
                        n_permutations=min(2000, n_bootstrap),
                    )
                )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["cohort", "fold", "model"]).reset_index(drop=True)


def compare_predictions(
    predictions: pd.DataFrame,
    registry_frame: pd.DataFrame,
    reference_model: str,
    n_bootstrap: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (cohort, fold), sub in predictions.groupby(["cohort", "fold"]):
        if fold not in ("test", "external_test"):
            continue
        avg = sub.groupby(["model", "system_id"]).agg(
            y_true=("y_true", "first"), y_pred=("y_pred", "mean")
        ).reset_index()
        models = sorted(avg["model"].unique())
        ref = reference_model if reference_model in models else models[0]
        ref_df = avg[avg.model == ref].set_index("system_id")
        for model in models:
            if model == ref:
                continue
            cur = avg[avg.model == model].set_index("system_id")
            common = sorted(set(ref_df.index) & set(cur.index))
            if len(common) < 5:
                continue
            groups = group_vector(common, registry_frame, "protein_group")
            for metric in ("mae", "spearman_r"):
                res = paired_difference(
                    ref_df.loc[common, "y_true"].to_numpy(float),
                    ref_df.loc[common, "y_pred"].to_numpy(float),
                    cur.loc[common, "y_pred"].to_numpy(float),
                    groups,
                    metric=metric,
                    n_resamples=n_bootstrap,
                )
                rows.append(
                    {
                        "cohort": cohort,
                        "fold": fold,
                        "reference": ref,
                        "model": model,
                        "metric": metric,
                        "n_systems": len(common),
                        **res,
                    }
                )
    return pd.DataFrame(rows)
