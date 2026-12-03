"""merge_remote_seeds 의 검사가 **정말 실패하는지** 먼저 확인한다.

안 도는 검사는 조용히 '통과' 로 찍힌다. 그래서 각 검사마다 **실패해야 하는
입력**을 만들어 SystemExit 이 나는지 본다(양성 대조).
"""
from __future__ import annotations

import pathlib
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from merge_remote_seeds import merge_one  # noqa: E402


def frame(seed: int, ids=("a", "b", "c"), y=(1.0, 2.0, 3.0)) -> pd.DataFrame:
    return pd.DataFrame({
        "model": [f"m_t_s{seed}"] * len(ids), "kind": ["gnn"] * len(ids),
        "cohort": ["full"] * len(ids), "fold": ["test"] * len(ids),
        "seed": [seed] * len(ids), "system_id": list(ids),
        "endpoint": ["pKd"] * len(ids), "y_true": list(y),
        "y_pred": [v + 0.1 * seed for v in y], "is_synthetic": [False] * len(ids),
    })


def write(d: pathlib.Path, frames: dict[int, pd.DataFrame]) -> None:
    for s, f in frames.items():
        f.to_parquet(d / f"gnn_predictions__m_t_s{s}.parquet", index=False)


def test_merges_three_seeds(tmp_path):
    write(tmp_path, {s: frame(s) for s in (0, 1, 2)})
    r = merge_one(tmp_path, "m", "t", [0, 1, 2], dry=False)
    assert r["상태"] == "합침" and r["행"] == 9 and r["시드"] == 3
    got = pd.read_parquet(tmp_path / "gnn_predictions__m_t.parquet")
    assert sorted(got.seed.unique()) == [0, 1, 2]
    assert got.model.unique().tolist() == ["m_t"]      # _s0 가 떨어졌다


def test_missing_file_reported_not_raised(tmp_path):
    write(tmp_path, {s: frame(s) for s in (0, 1)})
    r = merge_one(tmp_path, "m", "t", [0, 1, 2], dry=True)
    assert r["상태"].startswith("없음")


def test_duplicate_seed_fails(tmp_path):
    # ★ 같은 시드를 두 번 세면 시드폭이 0 이 되어 "안정적" 으로 보인다
    write(tmp_path, {0: frame(0), 1: frame(0), 2: frame(2)})
    with pytest.raises(SystemExit, match="seed"):
        merge_one(tmp_path, "m", "t", [0, 1, 2], dry=True)


def test_different_cohort_fails(tmp_path):
    write(tmp_path, {0: frame(0), 1: frame(1, ids=("a", "b", "d")), 2: frame(2)})
    with pytest.raises(SystemExit, match="시스템 집합"):
        merge_one(tmp_path, "m", "t", [0, 1, 2], dry=True)


def test_label_mismatch_fails(tmp_path):
    write(tmp_path, {0: frame(0), 1: frame(1, y=(1.0, 2.0, 9.9)), 2: frame(2)})
    with pytest.raises(SystemExit, match="라벨"):
        merge_one(tmp_path, "m", "t", [0, 1, 2], dry=True)
