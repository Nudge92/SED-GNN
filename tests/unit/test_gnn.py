"""Static GNN: invariance, batching, masking.

These are the properties AGENTS.md section 7B asks to be tested before the
model is used: atom permutation invariance, rigid transformation invariance and
batching. None of them is about accuracy.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sedgnn.features.md import Topology
from sedgnn.features.static import build_graph
from sedgnn.models.gnn import (
    BatchedGraph,
    GnnConfig,
    StaticGNN,
    collate_graphs,
    permute_graph,
)


def _topology(seed: int = 0, n_res: int = 6) -> Topology:
    """A small synthetic complex: protein shell around a 5-atom ligand."""
    rng = np.random.default_rng(seed)
    lig = rng.normal(scale=1.2, size=(5, 3))
    prot_coords = []
    res_index, res_name, backbone = [], [], []
    for r in range(n_res):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        ca = lig.mean(axis=0) + float(rng.uniform(4.0, 7.0)) * direction
        for k, name in enumerate(("N", "CA", "C", "CB")):
            prot_coords.append(ca + 0.1 * k * rng.normal(size=3))
            res_index.append(r)
            res_name.append("ALA")
            backbone.append(name != "CB")
    prot = np.vstack(prot_coords)
    n_prot = prot.shape[0]
    return Topology(
        elements=np.array(["N", "C", "C", "C"] * n_res + ["C", "N", "O", "C", "C"], dtype=str),
        n_protein=n_prot,
        n_ligand=5,
        residue_index=np.asarray(res_index, dtype=np.int32),
        residue_name=np.asarray(res_name, dtype=str),
        protein_is_donor=np.tile([True, False, False, False], n_res),
        protein_is_acceptor=np.tile([False, False, False, True], n_res),
        protein_is_backbone=np.asarray(backbone, dtype=bool),
        ligand_is_donor=np.array([False, True, False, False, False]),
        ligand_is_acceptor=np.array([False, True, True, False, False]),
        ligand_bond_index=np.array([[0, 1], [1, 2], [2, 3], [3, 4]], dtype=np.int32),
        ligand_partial_charge=np.linspace(-0.3, 0.3, 5),
        charges_verified=True,
        reference_coords=np.vstack([prot, lig]),
    )


def _graph_dict(topo: Topology) -> dict[str, np.ndarray]:
    g = build_graph(topo, spatial_cutoff=6.0, max_neighbors=12, rbf_centers=8)
    return {
        "node_features": g.node_features,
        "node_mask": g.node_mask,
        "node_role": g.node_role,
        "edge_index": g.edge_index,
        "edge_features": g.edge_features,
        "edge_is_interface": g.edge_is_interface,
    }


def _model(graph: dict[str, np.ndarray], **kw) -> StaticGNN:
    torch.manual_seed(0)
    cfg = GnnConfig(hidden=32, n_layers=2, dropout=0.0, **kw)
    model = StaticGNN(graph["node_features"].shape[1], graph["edge_features"].shape[1], cfg)
    model.eval()
    return model


def _random_rotation(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def test_graph_builder_produces_intermolecular_edges():
    g = _graph_dict(_topology())
    assert g["edge_index"].shape[0] == 2
    assert bool(np.asarray(g["edge_is_interface"]).any()), "without interface edges the model is blind"
    assert g["edge_features"].shape[0] == g["edge_index"].shape[1]


def test_prediction_is_invariant_to_rigid_transformation():
    topo = _topology(1)
    rot = _random_rotation(7)
    shift = np.array([25.0, -13.0, 4.0])
    moved = Topology(**{**topo.__dict__, "reference_coords": topo.reference_coords @ rot.T + shift})

    g0, g1 = _graph_dict(topo), _graph_dict(moved)
    assert np.allclose(g0["edge_features"], g1["edge_features"], atol=1e-6), (
        "edge features are built from distances, so they must not move"
    )
    model = _model(g0)
    with torch.no_grad():
        a = model(collate_graphs([g0]))["pKd"]
        b = model(collate_graphs([g1]))["pKd"]
    assert torch.allclose(a, b, atol=1e-5)


def test_prediction_is_invariant_to_atom_permutation():
    topo = _topology(2)
    g = _graph_dict(topo)
    n = g["node_features"].shape[0]
    perm = np.random.default_rng(3).permutation(n)
    g_perm = permute_graph(g, perm)

    model = _model(g)
    with torch.no_grad():
        a = model(collate_graphs([g]))["pKd"]
        b = model(collate_graphs([g_perm]))["pKd"]
    assert torch.allclose(a, b, atol=1e-5)


def test_permute_graph_preserves_the_edge_set():
    g = _graph_dict(_topology(4))
    n = g["node_features"].shape[0]
    perm = np.random.default_rng(5).permutation(n)
    g_perm = permute_graph(g, perm)
    before = {(int(a), int(b)) for a, b in zip(*g["edge_index"])}
    after = {(int(perm[a]), int(perm[b])) for a, b in zip(*g_perm["edge_index"])}
    assert before == after


def test_batching_matches_single_graph_predictions():
    graphs = [_graph_dict(_topology(s, n_res=4 + s)) for s in range(3)]
    model = _model(graphs[0])
    with torch.no_grad():
        batched = model(collate_graphs(graphs))["pKd"]
        single = torch.cat([model(collate_graphs([g]))["pKd"] for g in graphs])
    assert batched.shape == (3,)
    assert torch.allclose(batched, single, atol=1e-5)


def test_batching_offsets_edge_index_without_crossing_graphs():
    graphs = [_graph_dict(_topology(s)) for s in range(3)]
    batch = collate_graphs(graphs)
    src_graph = batch.batch[batch.edge_index[0]]
    dst_graph = batch.batch[batch.edge_index[1]]
    assert torch.equal(src_graph, dst_graph), "an edge must never join two different complexes"
    assert batch.n_graphs == 3
    assert batch.node_features.shape[0] == sum(g["node_features"].shape[0] for g in graphs)


def test_masked_features_are_distinguishable_from_real_zeros():
    g = _graph_dict(_topology(6))
    model = _model(g)
    masked = dict(g)
    masked["node_features"] = g["node_features"].copy()
    masked["node_mask"] = np.asarray(g["node_mask"]).copy()
    # set the last feature to zero and mark it unobserved
    masked["node_features"][:, -1] = 0.0
    masked["node_mask"][:, -1] = False

    zeroed = dict(g)
    zeroed["node_features"] = g["node_features"].copy()
    zeroed["node_features"][:, -1] = 0.0  # genuinely zero, still observed

    with torch.no_grad():
        a = model(collate_graphs([masked]))["pKd"]
        b = model(collate_graphs([zeroed]))["pKd"]
    assert not torch.allclose(a, b, atol=1e-6), (
        "a masked feature and an observed zero must not look the same to the model"
    )


def test_all_endpoint_heads_and_optional_outputs_are_produced():
    g = _graph_dict(_topology(8))
    model = _model(g, predict_log_variance=True, n_aux_energy=5, n_aux_dynamics=3)
    with torch.no_grad():
        out = model(collate_graphs([g, g]))
    for ep in ("pKd", "pKi", "pIC50"):
        assert out[ep].shape == (2,)
        assert out[f"{ep}_log_var"].shape == (2,)
    assert out["aux_energy"].shape == (2, 5)
    assert out["aux_dynamics"].shape == (2, 3)
    assert out["embedding"].shape[0] == 2


def test_global_features_reach_the_head():
    g = _graph_dict(_topology(9))
    model = _model(g, n_global_features=4)
    batch = collate_graphs([g, g])
    batch.global_features = torch.zeros(2, 4)
    with torch.no_grad():
        base = model(batch)["pKd"].clone()
    batch.global_features = torch.ones(2, 4) * 3.0
    with torch.no_grad():
        changed = model(batch)["pKd"]
    assert not torch.allclose(base, changed), "global features must influence the prediction"


def test_nonfinite_global_features_are_neutralised_at_collate():
    g = _graph_dict(_topology(10))
    batch = collate_graphs([g], global_features=np.array([[np.nan, np.inf, -np.inf, 1.0]]))
    assert torch.isfinite(batch.global_features).all()


def test_gradients_flow_and_the_model_is_small_enough_for_8gb():
    g = _graph_dict(_topology(11))
    torch.manual_seed(0)
    model = StaticGNN(
        g["node_features"].shape[1],
        g["edge_features"].shape[1],
        GnnConfig(hidden=128, n_layers=4, dropout=0.0),
    )
    out = model(collate_graphs([g, g]))["pKd"]
    loss = out.pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(gr).all() for gr in grads)
    # a sanity bound, not a tuned target: the width-128/4-layer model is small
    assert model.n_parameters() < 2_000_000, model.n_parameters()


def test_dropout_is_off_in_eval_so_predictions_are_deterministic():
    g = _graph_dict(_topology(12))
    torch.manual_seed(0)
    model = StaticGNN(
        g["node_features"].shape[1], g["edge_features"].shape[1], GnnConfig(hidden=32, n_layers=2, dropout=0.5)
    )
    model.eval()
    batch = collate_graphs([g])
    with torch.no_grad():
        assert torch.allclose(model(batch)["pKd"], model(batch)["pKd"])
    model.train()
    with torch.no_grad():
        a, b = model(batch)["pKd"], model(batch)["pKd"]
    assert not torch.allclose(a, b), "dropout should perturb predictions in train mode"


def test_training_set_subsamples_are_nested_across_the_ladder():
    """25% must be a subset of 50% must be a subset of 100%.

    The ladder exists to answer "is the GNN starved or wrong?", and that only
    works if the rungs differ by the extra data rather than by which systems
    happened to be drawn. One permutation per seed, truncated, gives that;
    drawing independently at each fraction would not.
    """
    import numpy as np

    ids = [f"S{i:04d}" for i in range(400)]

    def rung(fraction: float) -> set[str]:
        keep = max(10, int(round(len(ids) * fraction)))
        rng = np.random.default_rng(0)       # the trainer's train_subsample_seed
        return set(np.asarray(ids, dtype=object)[rng.permutation(len(ids))[:keep]].tolist())

    q, h, full = rung(0.25), rung(0.50), rung(1.0)
    assert len(q) == 100 and len(h) == 200 and len(full) == 400
    assert q < h < full, "the rungs must be nested, not independent draws"


def test_message_passing_accumulator_follows_the_message_dtype():
    """★ GPU 에서만 터지던 dtype 불일치를 CPU 에서 결정적으로 재현한다.

    실제 버그: 혼합정밀도에서 메시지 MLP 는 bfloat16 을 내는데 누산기를
    `torch.zeros_like(h)`(float32)로 만들어
    "index_add_(): self (Float) and source (BFloat16) must have the same scalar type"
    로 죽었다.

    ★★ 이건 **CUDA 전용**이다. CUDA autocast 는 LayerNorm 을 float32 로 승격시켜
    2번째 층부터 h 가 float32 로 들어오지만, CPU autocast 는 bf16 을 그대로 둔다.
    그래서 "CPU 에서 모델 전체를 autocast 로 돌리는" 테스트는 h 까지 bf16 이 되어
    **버그를 되돌려도 통과했다.** (그렇게 썼다가 고친 것을 되돌려 보고 알았다.)

    여기서는 autocast 를 켜되 **h 를 float32 로 직접 넘겨** CUDA 상황을 그대로 만든다.
    autocast 가 메시지 MLP 출력을 bf16 으로 만들고 h 는 float32 로 남는다.
    GPU 없이 돌면서 "누산기는 h 가 아니라 메시지의 dtype 을 따른다" 는 계약을 고정한다.
    """
    from sedgnn.models.gnn import InteractionLayer

    layer = InteractionLayer(16, 4, dropout=0.0, layer_norm=True)
    layer.eval()
    h = torch.randn(5, 16)                       # float32 — CUDA 의 LayerNorm 출력에 해당
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]])
    edge_attr = torch.randn(3, 4)

    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        msg_probe = layer.message(torch.cat([h[edge_index[0]], h[edge_index[1]], edge_attr], dim=-1))
        assert msg_probe.dtype is torch.bfloat16 and h.dtype is torch.float32, (
            "이 테스트는 h 와 메시지의 dtype 이 달라야 의미가 있다"
        )
        out = layer(h, edge_index, edge_attr)    # 고치기 전에는 여기서 RuntimeError
    assert out.shape == h.shape
    assert torch.isfinite(out.float()).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA 없음")
def test_forward_runs_under_cuda_autocast():
    """진짜 경로: CUDA + bfloat16 autocast. GPU 있는 환경에서만 돈다."""
    from sedgnn.models.gnn import autocast_context, collate_graphs

    graphs = [_graph_dict(_topology(s, n_res=5 + s)) for s in range(2)]
    device = torch.device("cuda")
    batch = collate_graphs(graphs).to(device)
    model = _model(graphs[0]).to(device)
    with torch.no_grad(), autocast_context(device, enabled=True):
        out = model(batch)["pKd"]
    assert out.shape == (2,)
    assert torch.isfinite(out).all()
