"""scripts/seed_spread.py 의 판정이 실제로 작동하는지 — 양성·음성 대조.

이 스크립트는 "시드 처리 방식이 판정을 바꾸는가" 를 보는 도구다. 도구 자체가
조용히 틀리면 "시드와 무관하다" 는 안심되는 답이 나오고, 그게 내 가설 쪽이라
의심이 들지 않는다. 그래서 **답을 아는 입력**으로 먼저 돌린다.

  양성대조: target 이 base 보다 모든 시스템에서 0.5 낫다 → 개선·유의여야 한다
  음성대조: 두 모델 예측이 완전히 같다 → ΔMAE 0 · p = 1.0 이어야 한다
  시드불일치: 시드마다 부호가 반대 → 방향일치 False 로 잡혀야 한다
"""
from __future__ import annotations

import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("seed_spread", ROOT / "scripts" / "seed_spread.py")
seed_spread = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seed_spread)


def _store(n_sys: int = 60, n_clusters: int = 12, seeds=(0, 1, 2)) -> pd.DataFrame:
    """(model, fold, seed, system_id, ae) 를 직접 만든다 — 판정 함수의 입력 형식."""
    rng = np.random.default_rng(0)
    sids = [f"s{i:03d}" for i in range(n_sys)]
    groups = pd.Series([f"g{i % n_clusters}" for i in range(n_sys)], index=sids)
    rows = []
    for s in seeds:
        base = rng.uniform(0.6, 2.0, n_sys)   # 0.5 를 빼도 양수 — 클램프에 걸리지 않게
        for model, shift in (("base", 0.0), ("better", -0.5), ("same", 0.0)):
            for fold in ("test", "external_test"):
                for sid, a in zip(sids, base):
                    rows.append(dict(model=model, fold=fold, seed=s, system_id=sid,
                                     ae=max(a + shift, 0.01)))
    return pd.DataFrame(rows), groups


@pytest.fixture()
def patched_axes(monkeypatch):
    monkeypatch.setattr(seed_spread, "AXES", [("양성", "better", "base"),
                                              ("음성", "same", "base")])
    return None


def _avg(ae: pd.DataFrame) -> pd.DataFrame:
    """by_seed=False 가 받는 형식: 시드를 평균해 시스템마다 한 줄."""
    return ae.groupby(["model", "fold", "system_id"], as_index=False).ae.mean()


def test_duplicate_rows_are_refused(patched_axes):
    """★ by_seed=False 에 시드가 남은 입력을 주면 조용히 틀리지 말고 멈춰야 한다."""
    ae, groups = _store()
    with pytest.raises(ValueError, match="중복"):
        seed_spread.verdicts(ae, groups, set(), by_seed=False, seed=0)


def test_positive_and_negative_control(patched_axes):
    ae, groups = _store()
    v = seed_spread.verdicts(_avg(ae), groups, set(), by_seed=False, seed=0)
    pos = v[v.비교 == "양성"]
    neg = v[v.비교 == "음성"]
    # 양성: 정확히 -0.5 개선이고 유의해야 한다
    assert set(pos.방향) == {"개선"}, pos.to_string()
    assert np.allclose(pos.참ΔMAE, -0.5, atol=1e-9), pos.참ΔMAE.tolist()
    assert (pos.p_BH < 0.05).all(), pos.p_BH.tolist()
    # 음성: 차이 0 · p 는 1.0 으로 잘려야 한다 (1.00005 가 아니다)
    assert np.allclose(neg.참ΔMAE, 0.0, atol=1e-12), neg.참ΔMAE.tolist()
    assert (neg.p == 1.0).all(), neg.p.tolist()
    assert (neg.p <= 1.0).all()


def test_per_seed_detects_disagreement(monkeypatch):
    """시드마다 부호가 뒤집히면 '방향일치' 가 False 로 잡혀야 한다."""
    monkeypatch.setattr(seed_spread, "AXES", [("뒤집힘", "flip", "base")])
    rng = np.random.default_rng(1)
    sids = [f"s{i:03d}" for i in range(40)]
    groups = pd.Series([f"g{i % 8}" for i in range(40)], index=sids)
    rows = []
    for s, shift in ((0, -0.4), (1, +0.4), (2, -0.4)):
        base = rng.uniform(0.6, 2.0, 40)
        for model, sh in (("base", 0.0), ("flip", shift)):
            for sid, a in zip(sids, base):
                rows.append(dict(model=model, fold="test", seed=s, system_id=sid,
                                 ae=max(a + sh, 0.01)))
    ae = pd.DataFrame(rows)
    v = seed_spread.verdicts(ae, groups, set(), by_seed=True, seed=0)
    assert set(v.시드) == {0, 1, 2}
    assert v.방향.nunique() == 2, v[["시드", "참ΔMAE", "방향"]].to_string()
    # 예측평균 쪽은 상쇄되어 작아진다 — 두 방식이 다른 답을 줄 수 있다는 점
    assert abs(v.참ΔMAE.mean()) < 0.2


def test_md_scope_filters_rows(patched_axes):
    ae, groups = _store()
    keep = set(groups.index[:20])
    v = seed_spread.verdicts(_avg(ae), groups, keep, by_seed=False, seed=0)
    assert set(v.범위) == {"전체", "MD보유"}
    assert v[v.범위 == "MD보유"].n.max() == 20
    assert v[v.범위 == "전체"].n.max() == 60
