"""프레임 인코더 + 평균 풀링이 **실제로 프레임을 쓰는지** 확인한다.

★ 이 모델에서 조용히 틀릴 수 있는 것 두 가지:
  1. 소유자 벡터가 어긋나면 한 복합체의 예측에 **남의 프레임**이 섞인다.
     모양은 맞으므로 학습은 그냥 돌아간다.
  2. 프레임이 전부 같으면 평균 풀링은 비싼 무작업이고, 그 상태로 "프레임은
     도움이 안 된다"고 결론내면 **쓰지도 않은 것을 평가한** 것이 된다.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sedgnn.models.frame_gnn import FrameGNN
from sedgnn.models.gnn import GnnConfig, StaticGNN, collate_graphs

N_NODE_F, N_EDGE_F = 6, 4


def graph(n_nodes: int = 9, n_edges: int = 20, seed: int = 0) -> dict[str, np.ndarray]:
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


def cfg() -> GnnConfig:
    return GnnConfig(hidden=16, n_layers=2, dropout=0.0, endpoints=("pKd",))


def model() -> FrameGNN:
    torch.manual_seed(0)
    m = FrameGNN(N_NODE_F, N_EDGE_F, cfg())
    m.eval()
    return m


def test_frame_order_does_not_change_the_prediction():
    """평균 풀링은 대칭이다 — 프레임 순서를 바꿔도 같은 값이 나와야 한다."""
    m = model()
    frames = [graph(seed=s) for s in (1, 2, 3)]
    a = collate_graphs(frames, system_ids=["x"], frame_owner=[0, 0, 0])
    order = [2, 0, 1]
    b = collate_graphs([frames[i] for i in order], system_ids=["x"], frame_owner=[0, 0, 0])
    with torch.no_grad():
        pa = m(a)["pKd"]
        pb = m(b)["pKd"]
    assert torch.allclose(pa, pb, atol=1e-6), f"순서에 따라 값이 바뀐다: {pa} vs {pb}"


def test_one_frame_reduces_to_the_static_embedding():
    """★ 1프레임이면 정적 경로와 같아야 한다. 아니면 '1 vs 6 프레임' 비교가
    프레임 수만 분리하지 못한다."""
    m = model()
    g = graph(seed=7)
    batch = collate_graphs([g], system_ids=["x"], frame_owner=[0])
    with torch.no_grad():
        pooled = m.pooled_embedding(batch)
        direct = m.encoder.embedding(batch)
    assert torch.allclose(pooled, direct, atol=1e-6)


def test_frames_of_different_complexes_do_not_mix():
    """★ 양성 대조: 복합체 2개를 따로 넣은 결과와 같이 넣은 결과가 같아야 한다.

    소유자 벡터가 어긋나면 평균에 남의 프레임이 섞여 값이 달라진다.
    """
    m = model()
    fa = [graph(seed=s) for s in (11, 12)]
    fb = [graph(seed=s) for s in (21, 22, 23)]
    with torch.no_grad():
        alone_a = m(collate_graphs(fa, system_ids=["a"], frame_owner=[0, 0]))["pKd"]
        alone_b = m(collate_graphs(fb, system_ids=["b"], frame_owner=[0, 0, 0]))["pKd"]
        together = m(collate_graphs(fa + fb, system_ids=["a", "b"],
                                    frame_owner=[0, 0, 1, 1, 1]))["pKd"]
    assert together.shape == (2,)
    assert torch.allclose(together[0], alone_a[0], atol=1e-6), "a 의 예측에 b 가 섞였다"
    assert torch.allclose(together[1], alone_b[0], atol=1e-6), "b 의 예측에 a 가 섞였다"


def test_mismatched_owner_length_is_refused():
    with pytest.raises(ValueError, match="frame_owner 길이"):
        collate_graphs([graph(), graph()], system_ids=["x"], frame_owner=[0])


def test_averaging_identical_frames_equals_one_frame():
    """★ 음성 대조: 같은 프레임을 6번 넣으면 1번 넣은 것과 같아야 한다.

    같다는 것은 **평균이 제대로 작동한다**는 뜻이고, 동시에 프레임이 전부 같을 때
    프레임 모델이 정적 모델과 구분될 수 없음을 보여 준다. 그래서 빌더가 '프레임이
    전부 동일'한 시스템을 거부한다.
    """
    m = model()
    g = graph(seed=5)
    one = m(collate_graphs([g], system_ids=["x"], frame_owner=[0]))["pKd"]
    six = m(collate_graphs([g] * 6, system_ids=["x"], frame_owner=[0] * 6))["pKd"]
    assert torch.allclose(one, six, atol=1e-6)


def test_frame_model_has_same_encoder_size_as_static():
    """같은 인코더를 쓴다 — 파라미터 차이는 헤드뿐이어야 한다(용량 혼입 방지)."""
    fm = FrameGNN(N_NODE_F, N_EDGE_F, cfg())
    sm = StaticGNN(N_NODE_F, N_EDGE_F, cfg())
    enc = sum(p.numel() for p in fm.encoder.parameters())
    assert enc == sm.n_parameters(), "인코더 크기가 다르다 — 비교가 용량 차이에 오염된다"


# ------------------------------------------------- FrameGraphStore (중첩 선택)


def test_frame_store_selection_is_nested(tmp_path):
    """★ f1 은 f6 의 **부분집합**이어야 한다.

    그러지 않으면 "프레임 1개 vs 6개" 차이에 '다른 프레임을 뽑았다'가 섞여서
    프레임 수 효과를 분리할 수 없다.
    """
    from sedgnn.training.gnn_trainer import FrameGraphStore

    sid = "pdbbind:1abc:LIG"
    from sedgnn.common.io import safe_name, write_npz

    for i in (0, 8, 16, 23, 31, 39):
        write_npz(tmp_path / f"{safe_name(sid)}__f{i:03d}.npz", **{
            k: v for k, v in graph(seed=i).items()
        })
    six = FrameGraphStore(tmp_path, n_frames=6, n_frames_on_disk=6)
    one = FrameGraphStore(tmp_path, n_frames=1, n_frames_on_disk=6)
    three = FrameGraphStore(tmp_path, n_frames=3, n_frames_on_disk=6)
    p6 = [p.name for p in six.paths_for(sid)]
    p1 = [p.name for p in one.paths_for(sid)]
    p3 = [p.name for p in three.paths_for(sid)]
    assert len(p6) == 6 and len(p1) == 1 and len(p3) == 3
    assert set(p1) <= set(p6) and set(p3) <= set(p6), "중첩이 아니다"
    assert set(p1) <= set(p3), "f1 이 f3 의 부분집합이 아니다"
    assert six.available([sid]) == [sid] and one.available([sid]) == [sid]


def test_frame_store_rejects_systems_with_wrong_frame_count(tmp_path):
    """프레임이 모자란 시스템을 섞으면 복합체마다 평균의 분모가 달라진다."""
    from sedgnn.common.io import safe_name, write_npz
    from sedgnn.training.gnn_trainer import FrameGraphStore

    good, bad = "s:1:A", "s:2:B"
    for i in (0, 8, 16, 23, 31, 39):
        write_npz(tmp_path / f"{safe_name(good)}__f{i:03d}.npz", **graph(seed=i))
    for i in (0, 8):
        write_npz(tmp_path / f"{safe_name(bad)}__f{i:03d}.npz", **graph(seed=i))
    store = FrameGraphStore(tmp_path, n_frames=6, n_frames_on_disk=6)
    assert store.available([good, bad]) == [good]
    assert store.wrong_frame_count == {bad: 2}


def test_frame_store_counts_nodes_across_all_used_frames(tmp_path):
    """배치 상한이 실제 메모리를 반영해야 한다 — 프레임 1개 기준으로 세면 터진다."""
    from sedgnn.common.io import safe_name, write_npz
    from sedgnn.training.gnn_trainer import FrameGraphStore

    sid = "s:1:A"
    for i in (0, 8, 16, 23, 31, 39):
        write_npz(tmp_path / f"{safe_name(sid)}__f{i:03d}.npz", **graph(n_nodes=10, seed=i))
    six = FrameGraphStore(tmp_path, n_frames=6, n_frames_on_disk=6)
    one = FrameGraphStore(tmp_path, n_frames=1, n_frames_on_disk=6)
    assert six.n_nodes(sid) == 60
    assert one.n_nodes(sid) == 10
