"""시간 분할 — 군집이 fold 를 가로지르지 않고, 연도 규칙을 어기지 않는지.

★ 시간 분할에서 조용히 틀리는 두 가지:
  1. "컷오프 이후"로 자르면 시간은 떨어지지만 **같은 단백질**이 양쪽에 남는다.
     그러면 "미래 구조에서도 된다"가 아니라 "같은 표적의 새 구조에서도 된다"가 된다.
  2. 예약셋(external)을 **system_id 로만** 빼면 그 단백질의 **다른 구조**가 학습에
     들어간다. 모델이 좋아 보이는 이유가 모델이 아니게 된다 — 실제로 이 저장소의
     external MAE 가 1.2366 → 1.0560 으로 움직였다.
"""
from __future__ import annotations

import pathlib
import sys

import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from make_time_split import build_time_split  # noqa: E402


def frames(rows):
    """rows: (system_id, year, protein_group)"""
    sys_df = pd.DataFrame([(a, b) for a, b, _ in rows], columns=["system_id", "release_year"])
    reg = pd.DataFrame([(a, c) for a, _, c in rows], columns=["system_id", "protein_group"])
    return sys_df, reg


def test_only_fully_new_clusters_go_to_test():
    """군집에 옛 구조가 하나라도 있으면 test 에 보내지 않는다."""
    rows = [
        ("old1", 2010, "gA"), ("old2", 2011, "gA"),          # 옛 군집
        ("mix1", 2010, "gB"), ("mix2", 2018, "gB"),          # 섞인 군집 → test 불가
        ("new1", 2016, "gC"), ("new2", 2018, "gC"),          # 완전 새 군집 → test
    ]
    s, r = frames(rows)
    split, info = build_time_split(s, r, external=set(), cutoff=2014, val_cluster_frac=0.0)
    assert set(split.test) == {"new1", "new2"}
    assert "mix2" in split.discarded, "옛 군집의 새 구조는 버려야 한다"
    assert set(split.train) >= {"old1", "old2", "mix1"}
    assert info["n_new_clusters"] == 1


def test_clusters_never_cross_folds():
    rows = [(f"s{i}", 2010 + (i % 3), f"g{i // 3}") for i in range(30)]
    rows += [(f"n{i}", 2018, f"ng{i // 2}") for i in range(10)]
    s, r = frames(rows)
    split, _ = build_time_split(s, r, external=set(), cutoff=2014, val_cluster_frac=0.3, seed=1)
    grp = dict(zip(r.system_id, r.protein_group))
    tr = {grp[x] for x in split.train}
    va = {grp[x] for x in split.val}
    te = {grp[x] for x in split.test}
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert split.val, "val 이 비어 있다 — 군집 비율이 적용되지 않았다"


def test_test_never_contains_pre_cutoff_structures():
    rows = [("a", 2010, "g1"), ("b", 2018, "g2"), ("c", 2019, "g2")]
    s, r = frames(rows)
    split, _ = build_time_split(s, r, external=set(), cutoff=2014, val_cluster_frac=0.0)
    years = dict(zip(s.system_id, s.release_year))
    assert all(years[x] > 2014 for x in split.test)


def test_external_contamination_is_measured_not_assumed(capsys):
    """★ 예약셋의 **다른 구조**가 학습에 들어가면 그 수가 보고돼야 한다.

    여기서는 external 이 gX 인데 gX 의 옛 구조가 train 에 남는다 → 오염 1건.
    """
    rows = [
        ("ext1", 2018, "gX"),      # 예약된 external
        ("sib1", 2010, "gX"),      # 같은 군집의 옛 구조 → train 으로 간다
        ("new1", 2016, "gN"), ("new2", 2017, "gN"),
    ]
    s, r = frames(rows)
    split, info = build_time_split(s, r, external={"ext1"}, cutoff=2014, val_cluster_frac=0.0)
    assert "sib1" in split.train
    assert info["external_systems_contaminated"] == 1
    assert info["external_protein_clusters_shared_with_train"] == 1
    assert "ext1" not in split.test and "ext1" not in split.train


def test_clean_external_reports_zero_contamination():
    """음성 대조: 예약 군집에 옛 구조가 없으면 오염 0 이어야 한다."""
    rows = [("ext1", 2018, "gX"), ("old1", 2010, "gA"), ("new1", 2016, "gN")]
    s, r = frames(rows)
    _, info = build_time_split(s, r, external={"ext1"}, cutoff=2014, val_cluster_frac=0.0)
    assert info["external_systems_contaminated"] == 0


def test_missing_cluster_is_refused():
    s = pd.DataFrame({"system_id": ["a"], "release_year": [2010]})
    r = pd.DataFrame({"system_id": ["b"], "protein_group": ["g"]})
    with pytest.raises(ValueError, match="군집이 없는"):
        build_time_split(s, r, external=set(), cutoff=2014)
