"""distill 배선: 동적 블록이 실제로 모델 입력에 들어가는가, 학생은 못 보는가.

★ 배선 전에는 ``build_dynamic_graph`` 가 테스트에서만 호출되고 있었다.
``distill.py`` 는 정적 그래프 store 하나만 열고 ``n_energy_features`` 를 설정하지
않아 기본값 0 이었다. 그 상태로 돌리면 동역학도 에너지도 못 보는 교사가 나오고,
결과 파일에는 "SED-GNN" 이라고 찍힌다. 여기서 검사하는 것은 그 침묵이다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sedgnn.common.io import write_npz
from sedgnn.features.dynamic_nodes import DYNAMIC_NODE_COLUMNS
from sedgnn.training.distill import (
    DEFAULT_VARIANTS,
    DynamicNodeStore,
    energy_source,
)

N_STATIC_NODE_FEATURES = 6
N_DYN = len(DYNAMIC_NODE_COLUMNS)


def _dirs(tmp_path, *, n_nodes=5, system="SYS", write_dynamic=True):
    gdir = tmp_path / "graphs"
    ddir = tmp_path / "dynamic_nodes"
    gdir.mkdir(exist_ok=True)
    ddir.mkdir(exist_ok=True)
    role = np.array([0, 0, 1, 1, 1], dtype=np.int64)[:n_nodes]
    write_npz(
        gdir / f"{system}.npz",
        node_features=np.arange(n_nodes * N_STATIC_NODE_FEATURES, dtype=np.float32).reshape(
            n_nodes, N_STATIC_NODE_FEATURES
        ),
        node_mask=np.ones((n_nodes, N_STATIC_NODE_FEATURES), dtype=bool),
        node_role=role,
        node_atom_index=np.arange(n_nodes, dtype=np.int64),
        edge_index=np.array([[0, 1], [2, 3]], dtype=np.int64),
        edge_features=np.ones((2, 3), dtype=np.float32),
        edge_is_interface=np.array([True, True]),
    )
    if write_dynamic:
        values = np.tile(np.arange(n_nodes, dtype=np.float32)[:, None], (1, N_DYN))
        mask = np.zeros((n_nodes, N_DYN), dtype=bool)
        mask[role == 1] = True
        write_npz(
            ddir / f"{system}.npz",
            values=values,
            mask=mask,
            columns=np.array(list(DYNAMIC_NODE_COLUMNS), dtype="U32"),
        )
    return gdir, ddir


def test_dynamic_store_widens_features_and_mask(tmp_path):
    gdir, ddir = _dirs(tmp_path)
    static = DynamicNodeStore(gdir, ddir, enabled=False).get("SYS")
    dyn = DynamicNodeStore(gdir, ddir, enabled=True).get("SYS")
    assert static["node_features"].shape[1] == N_STATIC_NODE_FEATURES
    assert dyn["node_features"].shape[1] == N_STATIC_NODE_FEATURES + N_DYN
    assert dyn["node_mask"].shape == dyn["node_features"].shape
    # 정적 부분은 그대로여야 한다
    assert np.array_equal(
        dyn["node_features"][:, :N_STATIC_NODE_FEATURES], static["node_features"]
    )
    # 단백질 노드의 동적 블록은 미관측
    role = dyn["node_role"]
    assert not dyn["node_mask"][role == 0, N_STATIC_NODE_FEATURES:].any()
    assert dyn["node_mask"][role == 1, N_STATIC_NODE_FEATURES:].all()


def test_object_dtype_columns_would_break_reading(tmp_path):
    """★ 실제로 났던 실패. columns 를 object 로 쓰면 다시 못 읽는다."""
    gdir, ddir = _dirs(tmp_path, write_dynamic=False)
    np.savez(
        ddir / "SYS.npz",
        values=np.zeros((5, N_DYN), dtype=np.float32),
        mask=np.zeros((5, N_DYN), dtype=bool),
        columns=np.array(list(DYNAMIC_NODE_COLUMNS), dtype=object),
    )
    with pytest.raises(ValueError, match="allow_pickle"):
        DynamicNodeStore(gdir, ddir, enabled=True).get("SYS")


def test_missing_dynamic_file_is_counted_not_fatal(tmp_path):
    gdir, ddir = _dirs(tmp_path, write_dynamic=False)
    store = DynamicNodeStore(gdir, ddir, enabled=True)
    g = store.get("SYS")
    assert g["node_features"].shape[1] == N_STATIC_NODE_FEATURES + N_DYN
    assert not g["node_mask"][:, N_STATIC_NODE_FEATURES:].any()
    assert store.stats["missing_file"] == 1
    assert store.stats["with_dynamic"] == 0


def test_node_count_mismatch_is_counted_not_misaligned(tmp_path):
    """노드 수가 다르면 붙이지 않는다. 억지로 맞추면 엉뚱한 노드에 들어간다."""
    gdir, ddir = _dirs(tmp_path)
    write_npz(
        ddir / "SYS.npz",
        values=np.zeros((3, N_DYN), dtype=np.float32),      # 그래프는 5노드
        mask=np.ones((3, N_DYN), dtype=bool),
        columns=np.array(list(DYNAMIC_NODE_COLUMNS), dtype="U32"),
    )
    store = DynamicNodeStore(gdir, ddir, enabled=True)
    g = store.get("SYS")
    assert not g["node_mask"][:, N_STATIC_NODE_FEATURES:].any()
    assert store.stats["node_count_mismatch"] == 1


def test_shuffle_permutes_ligand_rows_only_and_preserves_multiset(tmp_path):
    gdir, ddir = _dirs(tmp_path)
    plain = DynamicNodeStore(gdir, ddir, enabled=True).get("SYS")
    shuf = DynamicNodeStore(gdir, ddir, enabled=True, shuffle_seed=7).get("SYS")
    role = plain["node_role"]
    pd_block = plain["node_features"][:, N_STATIC_NODE_FEATURES:]
    sh_block = shuf["node_features"][:, N_STATIC_NODE_FEATURES:]
    # 단백질 행은 손대지 않는다
    assert np.array_equal(pd_block[role == 0], sh_block[role == 0])
    # 리간드 행은 같은 값들의 순서만 바뀐다 (분포 유지, 대응 파괴)
    assert sorted(pd_block[role == 1, 0].tolist()) == sorted(sh_block[role == 1, 0].tolist())
    # 정적 부분은 절대 섞이지 않는다
    assert np.array_equal(
        plain["node_features"][:, :N_STATIC_NODE_FEATURES],
        shuf["node_features"][:, :N_STATIC_NODE_FEATURES],
    )


def test_energy_source_uses_train_only_statistics_and_keeps_missingness():
    feat = pd.DataFrame(
        {"en_e_vdw_mean": [1.0, 3.0, np.nan, 100.0], "other": [0, 0, 0, 0]},
        index=["a", "b", "c", "d"],
    )
    vals, mask, cols = energy_source(feat, ["en_e_vdw_mean", "missing_col"], ["a", "b"])
    assert cols == ["en_e_vdw_mean"]
    # 중앙값/표준편차는 train(a,b)만으로: med=2, std=sqrt(2)
    assert np.isclose(vals.loc["a", "en_e_vdw_mean"], (1.0 - 2.0) / np.sqrt(2))
    # 결측은 마스크로 남는다. 값은 중앙값으로 채워져 0 이 되지만 마스크가 0 이다.
    assert mask.loc["c", "en_e_vdw_mean"] == 0.0
    assert mask.loc["d", "en_e_vdw_mean"] == 1.0
    assert np.isfinite(vals.to_numpy()).all()


def test_energy_shuffle_touches_train_rows_only():
    feat = pd.DataFrame(
        {"en_e_vdw_mean": [1.0, 2.0, 3.0, 4.0, 5.0]},
        index=["a", "b", "c", "d", "e"],
    )
    train = ["a", "b", "c", "d"]
    plain, _m, _c = energy_source(feat, ["en_e_vdw_mean"], train)
    shuf, _m2, _c2 = energy_source(feat, ["en_e_vdw_mean"], train, shuffle_seed=1)
    assert plain.loc["e", "en_e_vdw_mean"] == shuf.loc["e", "en_e_vdw_mean"]
    assert sorted(plain.loc[train, "en_e_vdw_mean"]) == pytest.approx(
        sorted(shuf.loc[train, "en_e_vdw_mean"])
    )


def test_variant_roster_covers_the_four_required_runs():
    names = [v.name for v in DEFAULT_VARIANTS]
    assert names == [
        "teacher_static", "teacher_dynamic", "teacher_sed", "teacher_sed_SHUFFLED"
    ]
    by = {v.name: v for v in DEFAULT_VARIANTS}
    # 구조 대조: 동적도 에너지도 없다 -> 동적 블록 효과를 분리할 수 있다
    assert not by["teacher_static"].dynamic and not by["teacher_static"].energy
    assert by["teacher_dynamic"].dynamic and not by["teacher_dynamic"].energy
    assert by["teacher_sed"].dynamic and by["teacher_sed"].energy
    assert by["teacher_sed_SHUFFLED"].shuffle
    # 학생은 SED 변형에서만 돌린다
    assert [v.name for v in DEFAULT_VARIANTS if v.students] == ["teacher_sed"]


# --------------------------------------------------------------- 진행 표시 (ETA)

def test_plan_total_epochs_counts_every_run():
    """ETA 의 분모. 교사 1 + inner fold k + 학생 2 를 변형마다 센다."""
    from sedgnn.training.distill import DistillConfig, VariantSpec, plan_total_epochs

    cfg = DistillConfig(
        inner_folds=3, teacher_epochs=40, student_epochs=60, seeds=(0,),
        variants=(
            VariantSpec("a"),                                   # 교사만: 40
            VariantSpec("b", students=True),                     # 40 + 3*40 + 2*60 = 280
        ),
    )
    assert plan_total_epochs(cfg) == 40 + 280

    # 시드를 늘리면 비례한다
    cfg2 = DistillConfig(**{**cfg.__dict__, "seeds": (0, 1)})
    assert plan_total_epochs(cfg2) == 2 * (40 + 280)


def test_heartbeat_writes_eta_from_measured_speed(tmp_path):
    """★ 남은 시간은 **실측 평균**으로만 낸다. 계획값으로 내면 환경이 바뀌었을 때
    (CPU/GPU) 거짓 ETA 가 나온다 — 실제로 417초/epoch 를 18.6초로 착각한 적이 있다."""
    import json
    import time as _time
    from sedgnn.training.distill import Heartbeat

    path = tmp_path / "run_progress.json"
    hb = Heartbeat(path, total_epochs=10)
    hb.start_unit("teacher_sed 전체교사", 4)
    hb.t0 = _time.time() - 20.0          # 2 epoch 에 20초 걸린 셈으로 만든다
    hb.tick()
    hb.tick()

    d = json.loads(path.read_text())
    assert d["unit"] == "teacher_sed 전체교사"
    assert d["unit_epoch"] == 2 and d["unit_epochs"] == 4
    assert d["epochs_done"] == 2 and d["epochs_total"] == 10
    assert 9.0 <= d["seconds_per_epoch"] <= 11.0
    # 남은 8 epoch × 약 10초
    assert 70 <= d["eta_seconds"] <= 90


def test_heartbeat_never_kills_the_run(tmp_path):
    """진행 표시가 실행을 죽이면 안 된다. 쓸 수 없는 경로여도 통과해야 한다."""
    from sedgnn.training.distill import Heartbeat

    hb = Heartbeat(tmp_path / "없는폴더" / "x.json", total_epochs=3)
    hb.start_unit("u", 3)
    hb.tick()          # 예외가 나면 이 시험이 실패한다
    assert hb.done == 1
