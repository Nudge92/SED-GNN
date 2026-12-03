"""distill 경로의 val 감시·조기 종료가 실제로 작동하는가.

★ 왜 필요한가: 정적 GNN 경로(`gnn_trainer`)는 처음부터 val MAE 로 조기 종료하고
best 가중치를 되살렸는데, distill 경로는 `for epoch in range(epochs)` 를 끝까지
돌고 **마지막 epoch 모델**을 그대로 썼다. 그래서 헤드라인 비교
(`teacher_sed` vs `static_ligand`)의 두 팔이 다른 모델 선택 절차를 썼고,
발산한 seed(train fold 예측 표준편차 0.0000)가 걸러지지 않고 결론에 들어갔다.

여기서 검사하는 것:
  1. patience=0 이면 옛 동작이 그대로다 (val 열이 없고 epoch 를 다 돈다).
  2. patience>0 이면 val MAE 가 기록되고, 개선이 멈추면 끊고, **best 가중치가
     되살려진다**.
  3. 되살리기가 실제로 가중치를 바꾼다 — 기능이 죽어 있으면 이 시험이 실패한다
     (양성 대조: 일부러 마지막 epoch 를 나쁘게 만든다).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from sedgnn.training.distill import _train_one
from sedgnn.training.gnn_trainer import GnnTrainConfig


class _Store:
    """노드 1개·에지 0개인 최소 그래프 store."""

    def __init__(self, ids):
        self._ids = list(ids)

    def get(self, sid):
        i = self._ids.index(sid)
        return {
            "node_features": np.array([[float(i), 1.0]], dtype=np.float32),
            "node_mask": np.ones((1, 2), dtype=bool),
            "node_role": np.array([1], dtype=np.int64),
            "node_atom_index": np.array([0], dtype=np.int64),
            "edge_index": np.zeros((0, 2), dtype=np.int64),
            "edge_features": np.zeros((0, 1), dtype=np.float32),
        }

    def n_nodes(self, sid):
        return 1


class _Tiny(torch.nn.Module):
    """예측이 학습 가능한 스칼라 하나인 모형. epoch 마다 val MAE 가 달라진다."""

    def __init__(self, endpoint="pKd"):
        super().__init__()
        self.b = torch.nn.Parameter(torch.zeros(1))
        self.endpoint = endpoint

    def forward(self, batch, **kw):
        n = int(batch.node_features.shape[0])
        return {self.endpoint: self.b.expand(n)}


class _Targets:
    endpoint = "pKd"

    def __init__(self, ids, values):
        self.frame = pd.DataFrame({"value": values}, index=list(ids))


def _run(patience, epochs=8, lr=0.5):
    ids = [f"S{i}" for i in range(4)]
    val = [f"V{i}" for i in range(4)]
    store = _Store(ids + val)
    tg = _Targets(ids + val, [5.0] * 4 + [5.0] * 4)
    cfg = GnnTrainConfig(batch_size=4, max_nodes_per_batch=100, lr=lr,
                         mixed_precision=False, prefer_cuda=False)
    model = _Tiny()
    hist = _train_one(
        model, store, ids, tg, None, cfg, torch.device("cpu"), epochs,
        is_teacher=False, seed=0, val_ids=val if patience else None, patience=patience,
    )
    return model, hist


def test_patience_zero_keeps_old_behaviour():
    _, hist = _run(patience=0, epochs=5)
    assert len(hist) == 5
    assert all("val_mae" not in r for r in hist)
    assert all(r["epoch"] == i for i, r in enumerate(hist))


def test_patience_records_val_error_and_prediction_spread():
    _, hist = _run(patience=99, epochs=5)
    done = [r for r in hist if r["epoch"] >= 0]
    assert len(done) == 5
    for r in done:
        assert np.isfinite(r["val_mae"])
        assert "val_pred_sd" in r


def test_early_stop_cuts_the_run_short():
    # 개선이 멈추면 patience epoch 뒤에 끊는다.
    _, hist = _run(patience=1, epochs=50, lr=1e-9)  # lr 이 0 에 가까워 개선 없음
    done = [r for r in hist if r["epoch"] >= 0]
    assert len(done) < 50, "조기 종료가 전혀 걸리지 않았다"


def test_best_weights_are_restored_not_last_epoch():
    """양성 대조: 마지막 epoch 가 best 보다 나쁘면 best 로 되살려야 한다."""
    ids = [f"S{i}" for i in range(4)]
    val = [f"V{i}" for i in range(4)]
    store = _Store(ids + val)
    # train 라벨과 val 라벨을 어긋나게 둔다 → 학습이 진행되면 val 은 나빠진다.
    tg = _Targets(ids + val, [10.0] * 4 + [0.0] * 4)
    cfg = GnnTrainConfig(batch_size=4, max_nodes_per_batch=100, lr=1.0,
                         mixed_precision=False, prefer_cuda=False)
    model = _Tiny()
    hist = _train_one(
        model, store, ids, tg, None, cfg, torch.device("cpu"), 10,
        is_teacher=False, seed=0, val_ids=val, patience=2,
    )
    restored = [r for r in hist if r.get("epoch", 0) == -1]
    assert restored, "best 되살리기 기록이 없다"
    best_epoch = int(restored[-1]["restored_best_epoch"])
    done = [r for r in hist if r["epoch"] >= 0]
    best_val = min(r["val_mae"] for r in done)
    last_val = done[-1]["val_mae"]
    assert best_val < last_val, "이 시험 설정이 틀렸다 — 마지막이 best 와 같다"
    # 되살린 가중치로 val 을 다시 재면 best 값이어야 한다 (마지막 값이 아니라).
    with torch.no_grad():
        pred = float(model.b.item())
    err = abs(pred - 0.0)
    assert err == pytest.approx(best_val, abs=1e-4), (
        f"되살리기가 작동하지 않았다: 현재 가중치 val MAE {err:.4f}, "
        f"best {best_val:.4f}, 마지막 {last_val:.4f}, best_epoch {best_epoch}")


def test_history_has_no_val_column_when_val_ids_empty():
    # val fold 가 비면 감시를 켜도 옛 동작으로 떨어진다 (조용히 죽지 않는다).
    ids = [f"S{i}" for i in range(4)]
    store = _Store(ids)
    tg = _Targets(ids, [5.0] * 4)
    cfg = GnnTrainConfig(batch_size=4, max_nodes_per_batch=100,
                         mixed_precision=False, prefer_cuda=False)
    hist = _train_one(_Tiny(), store, ids, tg, None, cfg, torch.device("cpu"), 3,
                      is_teacher=False, seed=0, val_ids=[], patience=5)
    assert len(hist) == 3
    assert all("val_mae" not in r for r in hist)
