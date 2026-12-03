"""`*_seedmean` 열이 **한 가지 양**만 담는지 확인한다.

★ 왜 테스트가 필요한가 — 2026-11-30 실측으로 이 열은 계열마다 다른 양이었다:
표형 모델은 시드평균, GNN·증류는 예측평균. 예측평균이 항상 더 좋아 보이므로
GNN 쪽이 0.013~0.058 log 유리하게 기울어 있었다. 그런데 **두 값은 둘 다 그럴듯한
숫자라서 표만 보면 틀린 걸 알 수 없다.** 그래서 두 양이 확실히 갈라지는 입력
(심은 값)으로 확인한다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sedgnn.evaluation.pooling import pool_predictions

N_SYS = 24


def _registry(n: int = N_SYS) -> pd.DataFrame:
    return pd.DataFrame({"system_id": [f"s{i}" for i in range(n)],
                         "protein_group": [f"g{i % 12}" for i in range(n)]})


def _preds(model: str, offsets: dict[int, float], fold: str = "test") -> pd.DataFrame:
    """시드마다 일정한 부호의 오차를 심는다 → 시드평균 ≠ 예측평균이 된다."""
    rows = []
    for seed, off in offsets.items():
        for i in range(N_SYS):
            rows.append(dict(model=model, kind="x", cohort="full", fold=fold, seed=seed,
                             system_id=f"s{i}", endpoint="pKd", y_true=0.0, y_pred=off,
                             is_synthetic=False))
    return pd.DataFrame(rows)


def test_seedmean_is_the_seed_mean_even_without_a_metrics_file():
    """양성 대조. 시드 +1/−1 → 시드평균 MAE 1.0 · 예측평균 MAE 0.0.

    예전 코드는 metrics 파일에 행이 없으면 `mae_seedmean` 에 0.0(예측평균)을
    적었다. 1.0 이 나와야 맞다.
    """
    preds = _preds("gnn_like", {0: +1.0, 1: -1.0})
    pooled = pool_predictions(preds, pd.DataFrame(), _registry(), n_bootstrap=10)
    r = pooled.iloc[0]
    assert r["mae_seedmean"] == pytest.approx(1.0), "예측평균이 시드평균 열에 들어갔다"
    assert r["mae_pooled"] == pytest.approx(0.0), "예측평균 열이 바뀌었다"
    assert r["seedmean_source"] == "predictions_per_seed"
    assert r["mae_seedstd"] == pytest.approx(0.0)


def test_seedmean_comes_from_the_metrics_file_when_it_exists():
    """음성 대조. 파일에 행이 있으면 그 값을 쓰고, 출처를 적어야 한다."""
    preds = _preds("tabular_like", {0: +1.0, 1: -1.0})
    metrics = pd.DataFrame([
        dict(model="tabular_like", cohort="full", fold="test", seed=0, mae=0.7),
        dict(model="tabular_like", cohort="full", fold="test", seed=1, mae=0.9),
    ])
    pooled = pool_predictions(preds, metrics, _registry(), n_bootstrap=10)
    r = pooled.iloc[0]
    assert r["mae_seedmean"] == pytest.approx(0.8)
    assert r["seedmean_source"] == "metrics_file"


def test_two_families_are_measured_on_the_same_quantity():
    """★ 이게 실제로 틀렸던 것: 두 계열을 한 열에서 비교할 수 있어야 한다.

    두 모델에 **똑같은** 예측을 주고 한쪽만 metrics 파일을 준다.
    `mae_seedmean` 이 같아야 한다 — 다르면 그 열로 계열을 비교할 수 없다.
    """
    off = {0: +1.0, 1: -1.0, 2: +0.5}
    preds = pd.concat([_preds("has_file", off), _preds("no_file", off)], ignore_index=True)
    per_seed = [np.mean(np.abs(v)) for v in off.values()]
    metrics = pd.DataFrame([
        dict(model="has_file", cohort="full", fold="test", seed=s, mae=float(m))
        for s, m in zip(off, per_seed)
    ])
    pooled = pool_predictions(preds, metrics, _registry(), n_bootstrap=10).set_index("model")
    assert pooled.loc["has_file", "mae_seedmean"] == pytest.approx(
        pooled.loc["no_file", "mae_seedmean"]
    ), "같은 예측인데 계열에 따라 다른 양이 적혔다"
    assert pooled.loc["has_file", "seedmean_source"] == "metrics_file"
    assert pooled.loc["no_file", "seedmean_source"] == "predictions_per_seed"


def test_pooled_column_stays_the_averaged_prediction():
    """`*_pooled` 는 예측평균이라는 뜻을 유지해야 한다(두 열의 역할이 바뀌면 안 된다)."""
    preds = _preds("m", {0: +2.0, 1: -2.0})
    pooled = pool_predictions(preds, pd.DataFrame(), _registry(), n_bootstrap=10).iloc[0]
    assert pooled["mae_pooled"] == pytest.approx(0.0)
    assert pooled["mae_seedmean"] == pytest.approx(2.0)
    assert pooled["mae_seedmean"] > pooled["mae_pooled"], "예측평균이 시드평균보다 나쁠 수 없다"


def test_force_repool_recomputes_instead_of_trusting_the_stored_file(tmp_path):
    """★ 양성 대조: 저장된 집계 파일에 **틀린 값**을 심고 둘 다 돌려 본다.

    예측 파일이 하나뿐이면 `build_report` 는 학습 때 만든 집계 파일을 그대로 읽는다.
    그 파일이 다른 설정(예: 재표본 500회)으로 만들어졌으면 다른 저장소와 눈금이
    다르다 — 실제로 이 저장소에서 CI 가 최대 0.0215 어긋나 있었다.
    `--repool` 이 이걸 다시 계산하는지, 심은 거짓값으로 확인한다.
    """
    import json

    from sedgnn.evaluation.report import build_report

    preds = _preds("static_ligand", {0: +1.0, 1: -1.0})
    preds = pd.concat([preds, _preds("static_ligand", {0: +1.0, 1: -1.0}, fold="external_test")],
                      ignore_index=True)
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    preds.to_parquet(model_dir / "predictions.parquet")
    (model_dir / "train_summary.json").write_text(json.dumps({"is_synthetic": False}))
    # 심은 거짓 집계: MAE 9.99
    fake = pd.DataFrame([
        dict(model="static_ligand", cohort="full", fold=f, n_systems=N_SYS, n_seeds=2,
             mae_seedmean=9.99, mae_ci_low=9.0, mae_ci_high=10.0, is_synthetic=False)
        for f in ("test", "external_test")
    ])
    fake.to_parquet(model_dir / "metrics_pooled.parquet")

    trust = build_report(model_dir, tmp_path, tmp_path / "out_trust",
                         registry_frame=_registry(), n_bootstrap=10)
    assert trust["best_test_model"][0]["mae"] == pytest.approx(9.99), \
        "저장된 파일을 읽지 않았다 — 이 테스트의 전제가 깨졌다"

    fresh = build_report(model_dir, tmp_path, tmp_path / "out_fresh",
                         registry_frame=_registry(), n_bootstrap=10, force_repool=True)
    assert fresh["best_test_model"][0]["mae"] == pytest.approx(1.0), \
        "--repool 인데도 심은 거짓값이 살아남았다"
