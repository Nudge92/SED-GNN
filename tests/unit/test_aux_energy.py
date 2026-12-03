"""에너지 보조 학습 — 정답이 입력으로 새지 않는지, 결측을 0 으로 가르치지 않는지.

★ 보조 학습에서 조용히 틀릴 수 있는 것:
  1. 보조 **정답** 열을 입력에도 넣으면 "정답 보고 정답 맞히기"가 된다. 그래도
     성적은 좋아지므로 표만 보면 성공처럼 보인다.
  2. 결측 에너지를 0 으로 채우면 표준화 후 0 = **평균값**이라서 "이 복합체의
     에너지는 평균"이라는 거짓을 정답으로 가르친다.
  3. 보조 전용 시스템(pKd 없음)을 train 밖에서 가져오면 **평가 누출**이다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sedgnn.training.gnn_trainer import _aux_for, aux_target_frame


def features(n: int = 6) -> pd.DataFrame:
    idx = [f"s{i}" for i in range(n)]
    return pd.DataFrame(
        {
            "en_e_vdw_mean": [-10.0, -20.0, -30.0, np.nan, -50.0, -60.0],
            "en_total_score_mean": [1.0, 2.0, 3.0, 4.0, np.nan, 6.0],
            "other": np.arange(n, dtype=float),
        },
        index=idx,
    )


def test_standardisation_uses_train_rows_only():
    """★ val/test 통계가 섞이면 전처리 누출이다."""
    f = features()
    train = ["s0", "s1", "s2"]            # 평균 -20, 표준편차 10 (vdw)
    out = aux_target_frame(f, ["en_e_vdw_mean"], train)
    # train 중앙값 -20 · std 10 → s0 = (-10+20)/10 = +1.0
    assert out.loc["s0", "en_e_vdw_mean"] == pytest.approx(1.0)
    assert out.loc["s1", "en_e_vdw_mean"] == pytest.approx(0.0)
    assert out.loc["s2", "en_e_vdw_mean"] == pytest.approx(-1.0)
    # train 밖 행도 **같은 train 통계**로 변환된다
    assert out.loc["s5", "en_e_vdw_mean"] == pytest.approx(-4.0)


def test_missing_stays_missing_and_is_masked_out():
    """결측은 NaN 으로 남고 마스크 0 이 되어야 한다 (0 으로 채우면 거짓을 가르친다)."""
    f = features()
    out = aux_target_frame(f, ["en_e_vdw_mean", "en_total_score_mean"], ["s0", "s1", "s2"])
    assert np.isnan(out.loc["s3", "en_e_vdw_mean"])
    import torch

    v, m = _aux_for(["s3", "s0"], out, torch.device("cpu"))
    assert m[0, 0].item() == 0.0, "결측인데 마스크가 1 이다"
    assert v[0, 0].item() == 0.0, "마스크 0 자리의 값은 손실에 안 쓰이므로 0 이어야 한다"
    assert m[1, 0].item() == 1.0


def test_shuffle_keeps_the_distribution_but_breaks_the_mapping():
    """음성 대조: 섞어도 값의 집합은 같고 대응만 망가져야 한다."""
    f = features()
    cols = ["en_e_vdw_mean"]
    real = aux_target_frame(f, cols, ["s0", "s1", "s2"])
    shuf = aux_target_frame(f, cols, ["s0", "s1", "s2"], shuffle_seed=7)
    a = np.sort(real.en_e_vdw_mean.dropna().to_numpy())
    b = np.sort(shuf.en_e_vdw_mean.dropna().to_numpy())
    assert np.allclose(a, b), "섞기가 값 자체를 바꿨다 — 분포가 달라지면 대조가 아니다"
    assert not np.allclose(
        real.en_e_vdw_mean.to_numpy(dtype=float)[~np.isnan(real.en_e_vdw_mean.to_numpy(dtype=float))],
        shuf.en_e_vdw_mean.to_numpy(dtype=float)[~np.isnan(shuf.en_e_vdw_mean.to_numpy(dtype=float))],
    ), "섞었는데 대응이 그대로다"


def test_unknown_column_is_refused():
    with pytest.raises(KeyError, match="보조 정답 열"):
        aux_target_frame(features(), ["en_does_not_exist"], ["s0"])


def _tiny_training_inputs(tmp_path, n: int = 24):
    """최소 학습 입력. 실제 `train_static_gnn` 을 호출하기 위한 것."""
    from sedgnn.common.io import safe_name, write_npz
    from sedgnn.data.splits import Split

    rng = np.random.default_rng(0)
    ids = [f"sys{i}" for i in range(n)]
    gdir = tmp_path / "graphs"
    gdir.mkdir()
    for s in ids:
        nn, ne = 8, 16
        write_npz(
            gdir / f"{safe_name(s)}.npz",
            node_features=rng.normal(size=(nn, 5)).astype(np.float32),
            node_role=(rng.random(nn) < 0.4).astype(np.int64),
            node_mask=np.ones((nn, 5), dtype=bool),
            edge_index=rng.integers(0, nn, size=(2, ne)).astype(np.int64),
            edge_features=rng.normal(size=(ne, 3)).astype(np.float32),
            edge_is_interface=(rng.random(ne) < 0.3),
            edge_is_covalent=(rng.random(ne) < 0.2),
        )
    feats = pd.DataFrame(
        {
            "en_e_vdw_mean": rng.normal(-20, 5, size=n),
            "st_dummy": rng.normal(size=n),
        },
        index=ids,
    )
    folds = {}
    for i, s in enumerate(ids):
        folds[s] = "train" if i < n - 8 else ("val" if i < n - 4 else "test")
    split = Split(
        scheme="cold_protein",
        train=sorted(s for s in ids if folds[s] == "train"),
        val=sorted(s for s in ids if folds[s] == "val"),
        test=sorted(s for s in ids if folds[s] == "test"),
    )
    return feats, split, gdir, ids


def test_aux_target_in_inputs_is_refused(tmp_path):
    """★ 양성 대조: 같은 열을 입력과 정답에 동시에 주면 **학습기가** 멈춰야 한다.

    테스트가 자기 오류를 자기가 잡으면 아무것도 증명하지 못한다. 그래서 실제
    `train_static_gnn` 을 호출한다.
    """
    from sedgnn.data.targets import TargetSet
    from sedgnn.training.gnn_trainer import GnnTrainConfig, train_static_gnn

    feats, split, gdir, ids = _tiny_training_inputs(tmp_path)
    tgt = pd.DataFrame({"value": np.linspace(4, 9, len(ids))}, index=ids)
    empty = pd.DataFrame(columns=["value"])
    targets = TargetSet(endpoint="pKd", frame=tgt, censored=empty, excluded=empty, stats={})
    cfg = GnnTrainConfig(
        epochs=1, seeds=(0,), batch_size=4, prefer_cuda=False, mixed_precision=False,
        aux_energy_columns=("en_e_vdw_mean",), aux_weight=0.1,
    )
    with pytest.raises(ValueError, match="보조 정답 열이 입력에도"):
        train_static_gnn(
            feats, targets, split, graph_dir=gdir, out_dir=tmp_path / "out", cfg=cfg,
            global_columns=["en_e_vdw_mean"], model_name="m", is_synthetic=True,
        )


def test_aux_loss_runs_end_to_end_and_writes_an_aux_head(tmp_path):
    """음성 대조 겸 통합 점검: 겹치지 않으면 끝까지 돌고 보조 헤드가 생겨야 한다.

    위 테스트가 '거부'를 확인하므로, 이 테스트는 **거부가 아무 때나 나는 게 아님**을
    확인한다. 둘이 짝이다.
    """
    from sedgnn.data.targets import TargetSet
    from sedgnn.training.gnn_trainer import GnnTrainConfig, train_static_gnn

    feats, split, gdir, ids = _tiny_training_inputs(tmp_path)
    tgt = pd.DataFrame({"value": np.linspace(4, 9, len(ids))}, index=ids)
    empty = pd.DataFrame(columns=["value"])
    targets = TargetSet(endpoint="pKd", frame=tgt, censored=empty, excluded=empty, stats={})
    cfg = GnnTrainConfig(
        epochs=1, seeds=(0,), batch_size=4, prefer_cuda=False, mixed_precision=False,
        rank_weight=0.0, aux_energy_columns=("en_e_vdw_mean",), aux_weight=0.1,
    )
    summary = train_static_gnn(
        feats, targets, split, graph_dir=gdir, out_dir=tmp_path / "out", cfg=cfg,
        global_columns=[], model_name="aux_on", is_synthetic=True,
    )
    assert summary["aux_energy_columns"] == ["en_e_vdw_mean"]
    assert summary["aux_weight"] == pytest.approx(0.1)
    assert summary["aux_shuffled"] is False
    # 보조 헤드가 파라미터에 실제로 들어갔는지: 같은 설정에서 λ만 0 인 모델보다 크다
    cfg0 = GnnTrainConfig(
        epochs=1, seeds=(0,), batch_size=4, prefer_cuda=False, mixed_precision=False,
        rank_weight=0.0,
    )
    plain = train_static_gnn(
        feats, targets, split, graph_dir=gdir, out_dir=tmp_path / "out0", cfg=cfg0,
        global_columns=[], model_name="aux_off", is_synthetic=True,
    )
    assert summary["n_parameters"] > plain["n_parameters"], "보조 헤드가 안 생겼다"
    preds = pd.read_parquet(tmp_path / "out" / "gnn_predictions__aux_on.parquet")
    assert len(preds) and set(preds.fold) <= {"train", "val", "test", "external_test"}


def test_unlabelled_aux_only_systems_do_not_break_prediction_writing(tmp_path):
    """★ 실제로 터졌던 버그: 라벨 없는 시스템의 예측 행을 쓰려다 KeyError.

    보조 학습 전용 시스템은 pKd 가 없다. 학습에는 쓰이지만(마스크 0) 예측 표에는
    y_true 를 쓸 수 없으므로 건너뛰어야 한다. 23 epoch 을 다 학습한 뒤 저장 직전에
    죽었기 때문에, 이 테스트는 **낭비된 1회 학습**을 막는다.
    """
    from sedgnn.data.targets import TargetSet
    from sedgnn.training.gnn_trainer import GnnTrainConfig, train_static_gnn

    feats, split, gdir, ids = _tiny_training_inputs(tmp_path)
    # train 16개 중 앞 12개만 라벨이 있다 → train 안에 라벨 없는 4개가 남는다.
    # (학습기는 라벨 있는 train 이 10개 미만이면 학습을 거부한다 — 그 문턱을 넘긴다)
    labelled = ids[:12] + ids[16:]
    tgt = pd.DataFrame({"value": np.linspace(4, 9, len(labelled))}, index=labelled)
    empty = pd.DataFrame(columns=["value"])
    targets = TargetSet(endpoint="pKd", frame=tgt, censored=empty, excluded=empty, stats={})
    cfg = GnnTrainConfig(
        epochs=1, seeds=(0,), batch_size=4, prefer_cuda=False, mixed_precision=False,
        rank_weight=0.0, aux_energy_columns=("en_e_vdw_mean",), aux_weight=0.1,
        include_aux_only_train=True,
    )
    summary = train_static_gnn(
        feats, targets, split, graph_dir=gdir, out_dir=tmp_path / "out", cfg=cfg,
        global_columns=[], model_name="aux_extra", is_synthetic=True,
    )
    assert summary["n_aux_only_train_systems"] > 0, "보조 전용 시스템이 안 추가됐다"
    assert summary["n_unlabelled_prediction_rows_skipped"] > 0, "건너뛴 행이 세어지지 않았다"
    preds = pd.read_parquet(tmp_path / "out" / "gnn_predictions__aux_extra.parquet")
    assert set(preds.system_id) <= set(labelled), "라벨 없는 시스템이 예측 표에 들어갔다"
    assert preds.y_true.notna().all()
