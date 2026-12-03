"""기울기 누적 — 유효 배치가 커지는 것이 맞는지, 학습률을 바꾼 것과 다른지.

★ 흔한 실수: 누적할 때 손실을 누적 수로 **나누지 않으면** 기울기가 accum 배로
커진다. 그러면 "유효 배치를 키웠다"가 아니라 "학습률을 accum 배로 올렸다"가 되고,
배치 효과와 학습률 효과가 섞여 비교가 오염된다. 수치로 확인한다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from sedgnn.models.gnn import GnnConfig, StaticGNN, collate_graphs
from sedgnn.training.losses import masked_huber

N_NODE_F, N_EDGE_F = 6, 4


def graph(seed: int, n_nodes: int = 9, n_edges: int = 20) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "node_features": rng.normal(size=(n_nodes, N_NODE_F)).astype(np.float32),
        "node_role": (rng.random(n_nodes) < 0.4).astype(np.int64),
        "node_mask": np.ones((n_nodes, N_NODE_F), dtype=bool),
        "edge_index": rng.integers(0, n_nodes, size=(2, n_edges)).astype(np.int64),
        "edge_features": rng.normal(size=(n_edges, N_EDGE_F)).astype(np.float32),
        "edge_is_interface": (rng.random(n_edges) < 0.3),
        "edge_is_covalent": (rng.random(n_edges) < 0.2),
    }


def _grads(chunks: list[list[int]], y_all: dict[int, float], *, divide: bool) -> np.ndarray:
    """주어진 묶음 구성으로 한 번 갱신할 때의 누적 기울기를 돌려준다."""
    torch.manual_seed(0)
    m = StaticGNN(N_NODE_F, N_EDGE_F,
                  GnnConfig(hidden=16, n_layers=2, dropout=0.0, endpoints=("pKd",)))
    m.train()
    m.zero_grad(set_to_none=True)
    n = len(chunks)
    for ch in chunks:
        batch = collate_graphs([graph(s) for s in ch], system_ids=[str(s) for s in ch])
        y = torch.tensor([y_all[s] for s in ch], dtype=torch.float32)
        loss = masked_huber(m(batch)["pKd"], y, torch.ones_like(y), delta=1.0)
        (loss / (n if divide else 1)).backward()
    return np.concatenate([p.grad.detach().numpy().ravel() for p in m.parameters()
                           if p.grad is not None])


def test_accumulation_matches_one_big_batch_when_loss_is_divided():
    """★ 핵심: 4개씩 2번 누적(나눔) ≈ 8개 한 배치. 누적이 유효 배치를 키우는 것이 맞다."""
    y = {s: float(s) * 0.5 for s in range(8)}
    big = _grads([[0, 1, 2, 3, 4, 5, 6, 7]], y, divide=False)
    acc = _grads([[0, 1, 2, 3], [4, 5, 6, 7]], y, divide=True)
    # 두 묶음의 표본 수가 같으므로 평균 손실의 기울기가 일치해야 한다
    assert np.allclose(big, acc, atol=1e-5), (
        f"누적 기울기가 큰 배치와 다르다 (최대차 {np.abs(big-acc).max():.2e})")


def test_not_dividing_scales_the_gradient_and_is_wrong():
    """음성 대조: 나누지 않으면 기울기가 누적 수만큼 커진다 = 학습률을 바꾼 것."""
    y = {s: float(s) * 0.5 for s in range(8)}
    big = _grads([[0, 1, 2, 3, 4, 5, 6, 7]], y, divide=False)
    bad = _grads([[0, 1, 2, 3], [4, 5, 6, 7]], y, divide=False)
    ratio = np.linalg.norm(bad) / np.linalg.norm(big)
    assert ratio > 1.5, f"나누지 않았는데 기울기가 안 커졌다 (비 {ratio:.2f})"


def test_config_reports_effective_batch(tmp_path):
    """요약에 유효 배치가 적혀야 한다 — 설정만 보고 비교 조건을 알 수 있어야 한다."""
    from sedgnn.data.targets import TargetSet
    from sedgnn.training.gnn_trainer import GnnTrainConfig, train_static_gnn
    from tests.unit.test_aux_energy import _tiny_training_inputs

    feats, split, gdir, ids = _tiny_training_inputs(tmp_path)
    tgt = pd.DataFrame({"value": np.linspace(4, 9, len(ids))}, index=ids)
    empty = pd.DataFrame(columns=["value"])
    targets = TargetSet(endpoint="pKd", frame=tgt, censored=empty, excluded=empty, stats={})
    cfg = GnnTrainConfig(epochs=1, seeds=(0,), batch_size=4, accum_steps=8,
                         prefer_cuda=False, mixed_precision=False, rank_weight=0.0)
    s = train_static_gnn(feats, targets, split, graph_dir=gdir, out_dir=tmp_path / "o",
                         cfg=cfg, model_name="m", is_synthetic=True)
    assert s["accum_steps"] == 8
    assert s["effective_batch_size"] == 32
