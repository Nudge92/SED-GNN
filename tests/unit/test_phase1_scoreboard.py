"""Phase 1 점수판 — 회차가 섞이지 않는지, 라벨 충돌을 잡는지, 시드 두 관점이 모두 나오는지.

★ 양성 대조를 반드시 함께 둔다. "충돌 0건"은 검사가 돌지 않아도 나오는 답이다
   ([[verify-the-verifier]]). 그래서 충돌을 **심은** 입력으로 먼저 잡히는지 본다.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import phase1_scoreboard as ps  # noqa: E402


def frame(model="m", fold="test", seeds=(0,), n=12, pred_offset=1.0, y_true=None, cohort="full"):
    rows = []
    rng = np.random.default_rng(0)
    truth = np.arange(n, dtype=float) if y_true is None else np.asarray(y_true, float)
    for s in seeds:
        for i in range(n):
            rows.append(dict(model=model, fold=fold, seed=s, system_id=f"sys{i}",
                             y_true=truth[i], y_pred=truth[i] + pred_offset, cohort=cohort))
    _ = rng
    return pd.DataFrame(rows)


def registry(n=12, groups=6):
    return pd.DataFrame({"system_id": [f"sys{i}" for i in range(n)],
                         "protein_group": [f"g{i % groups}" for i in range(n)]})


def runspec(tmp_path, run, frame_, **kw):
    p = tmp_path / f"{run}.parquet"
    frame_.to_parquet(p)
    return dict(run=run, label=run, family=kw.get("family", "tabular"),
                feature_store=kw.get("feature_store", "store"), paths=[p])


def test_runs_are_not_merged(tmp_path):
    """같은 (model, fold) 가 두 회차에 있어도 한 숫자로 합쳐지면 안 된다."""
    a = runspec(tmp_path, "r1", frame(pred_offset=1.0))
    b = runspec(tmp_path, "r3", frame(pred_offset=0.5))
    long, man = ps.load_runs([a, b])
    sb = ps.scoreboard(long, registry(), n_bootstrap=0)
    assert len(sb) == 2, "회차가 합쳐졌다"
    got = dict(zip(sb.run, sb.mae_predavg))
    assert got["r1"] == pytest.approx(1.0)
    assert got["r3"] == pytest.approx(0.5)
    assert set(man.status) == {"읽음"}


def test_label_conflict_is_detected_and_clean_input_passes(tmp_path):
    """양성 대조: 정답값이 회차마다 다르면 잡아야 한다. 음성 대조: 같으면 0건."""
    clean_a = runspec(tmp_path, "r1", frame())
    clean_b = runspec(tmp_path, "r3", frame(pred_offset=0.5))
    long, _ = ps.load_runs([clean_a, clean_b])
    assert len(ps.check_labels_consistent(long)) == 0, "깨끗한 입력인데 충돌이 났다"

    moved = frame(pred_offset=0.5)
    moved.loc[moved.system_id == "sys3", "y_true"] += 2.0   # 라벨을 심는다
    bad_b = runspec(tmp_path, "r3b", moved)
    long2, _ = ps.load_runs([clean_a, bad_b])
    bad = ps.check_labels_consistent(long2)
    assert list(bad.system_id) == ["sys3"], f"심은 충돌을 못 잡았다: {bad}"


def test_duplicate_rows_are_refused(tmp_path):
    """같은 (run, model, fold, seed, system_id) 가 두 번 오면 조용히 평균되면 안 된다."""
    d = frame()
    doubled = pd.concat([d, d], ignore_index=True)
    spec = runspec(tmp_path, "r1", doubled)
    with pytest.raises(ValueError, match="중복"):
        ps.load_runs([spec])


def test_predavg_and_perseed_are_both_reported_and_can_disagree(tmp_path):
    """예측평균 MAE 와 시드별 MAE 평균은 **다른 양**이다. 둘 다 나와야 한다.

    심은 값: y_true=0 · 시드0 예측 +1 · 시드1 예측 −1
      → 시드별 MAE 는 각각 1.0 (평균 1.0), 예측평균은 0 이므로 MAE 0.0.
    """
    rows = []
    for s, off in [(0, +1.0), (1, -1.0)]:
        for i in range(12):
            rows.append(dict(model="m", fold="test", seed=s, system_id=f"sys{i}",
                             y_true=0.0, y_pred=off, cohort="full"))
    spec = runspec(tmp_path, "r1", pd.DataFrame(rows))
    long, _ = ps.load_runs([spec])
    sb = ps.scoreboard(long, registry(), n_bootstrap=0)
    r = sb.iloc[0]
    assert r.mae_predavg == pytest.approx(0.0), "예측평균이 시드별 평균으로 대체됐다"
    assert r.mae_seedmean == pytest.approx(1.0)
    assert r.mae_seedspread == pytest.approx(0.0)
    assert r.mae_seed_values == "1.0000;1.0000"
    assert r.n_seeds == 2


def test_seed_spread_is_measured_not_assumed(tmp_path):
    """시드 폭은 심은 값대로 나와야 한다(0.3)."""
    rows = []
    for s, off in [(0, 1.0), (1, 1.1), (2, 1.3)]:
        for i in range(12):
            rows.append(dict(model="m", fold="test", seed=s, system_id=f"sys{i}",
                             y_true=0.0, y_pred=off, cohort="full"))
    spec = runspec(tmp_path, "r1", pd.DataFrame(rows))
    long, _ = ps.load_runs([spec])
    sb = ps.scoreboard(long, registry(), n_bootstrap=0)
    r = sb.iloc[0]
    assert r.mae_seedspread == pytest.approx(0.3)
    assert r.mae_seedmin == pytest.approx(1.0) and r.mae_seedmax == pytest.approx(1.3)


def test_missing_required_column_is_refused(tmp_path):
    d = frame().drop(columns=["y_true"])
    spec = runspec(tmp_path, "r1", d)
    with pytest.raises(ValueError, match="필수 열 없음"):
        ps.load_runs([spec])


def test_missing_file_is_recorded_not_silently_dropped(tmp_path):
    ok = runspec(tmp_path, "r1", frame())
    gone = dict(run="r9", label="없는 회차", family="tabular", feature_store="s",
                paths=[tmp_path / "does_not_exist.parquet"])
    _, man = ps.load_runs([ok, gone])
    assert set(man[man.run == "r9"].status) == {"없음"}, "없는 파일이 조용히 사라졌다"


def test_bootstrap_ci_only_on_eval_folds(tmp_path):
    spec_test = runspec(tmp_path, "r1", frame(fold="test"))
    spec_train = runspec(tmp_path, "r2", frame(fold="train"))
    long, _ = ps.load_runs([spec_test, spec_train])
    sb = ps.scoreboard(long, registry(), n_bootstrap=50)
    by = sb.set_index("run")
    assert np.isfinite(by.loc["r1", "mae_ci_low"])
    assert not np.isfinite(by.loc["r2", "mae_ci_low"]), "train 에도 CI 를 계산했다"
