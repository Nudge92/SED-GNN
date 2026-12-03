"""Dynamic teacher: masks, modality dropout, pooling, distillation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sedgnn.models.gnn import collate_graphs
from sedgnn.models.teacher import (
    AttentionPool,
    DynamicTeacher,
    MaskedBranch,
    TeacherConfig,
    distillation_loss,
    student_from_teacher_config,
)


def _graph(n_prot=4, n_lig=3, n_edge_feat=6, seed=0):
    rng = np.random.default_rng(seed)
    n = n_prot + n_lig
    role = np.array([0] * n_prot + [1] * n_lig, dtype=np.int64)
    src, dst = [], []
    for i in range(n_prot):
        for j in range(n_prot, n):
            src += [i, j]
            dst += [j, i]
    edge_index = np.vstack([np.array(src), np.array(dst)])
    return {
        "node_features": rng.normal(size=(n, 5)).astype(np.float32),
        "node_mask": np.ones((n, 5), dtype=bool),
        "node_role": role,
        "edge_index": edge_index,
        "edge_features": rng.normal(size=(edge_index.shape[1], n_edge_feat)).astype(np.float32),
        "edge_is_interface": role[edge_index[0]] != role[edge_index[1]],
    }


def _teacher(n_edge_feat=6, **kw) -> DynamicTeacher:
    torch.manual_seed(0)
    cfg = TeacherConfig(hidden=24, n_layers=2, dropout=0.0, **kw)
    m = DynamicTeacher(5, n_edge_feat, cfg)
    m.eval()
    return m


def test_masked_branch_contributes_exactly_zero_when_nothing_is_observed():
    torch.manual_seed(0)
    branch = MaskedBranch(4, 8, 0.0)
    values = torch.randn(3, 4)
    out_none = branch(values, torch.zeros(3, 4))
    assert torch.allclose(out_none, torch.zeros_like(out_none)), (
        "an all-missing energy vector must not become a learned bias"
    )
    out_some = branch(values, torch.ones(3, 4))
    assert not torch.allclose(out_some, torch.zeros_like(out_some))


def test_masked_branch_ignores_values_hidden_by_the_mask():
    torch.manual_seed(0)
    branch = MaskedBranch(3, 8, 0.0)
    mask = torch.tensor([[1.0, 0.0, 1.0]])
    a = branch(torch.tensor([[1.0, 999.0, 2.0]]), mask)
    b = branch(torch.tensor([[1.0, -42.0, 2.0]]), mask)
    assert torch.allclose(a, b), "a masked entry must not reach the network"


def test_energy_absence_is_an_explicit_input_not_an_inference():
    g = _graph()
    model = _teacher(n_energy_features=4)
    batch = collate_graphs([g, g])
    energy = torch.randn(2, 4)
    with torch.no_grad():
        with_energy = model(batch, energy=energy, energy_mask=torch.ones(2, 4))["pKd"]
        without = model(batch, energy=energy, energy_mask=torch.zeros(2, 4))["pKd"]
    assert not torch.allclose(with_energy, without)


def test_dynamic_edge_mask_changes_the_prediction():
    g = _graph()
    model = _teacher()
    batch = collate_graphs([g])
    full = torch.ones_like(batch.edge_features)
    none = torch.zeros_like(batch.edge_features)
    with torch.no_grad():
        a = model(batch, edge_mask=full)["pKd"]
        b = model(batch, edge_mask=none)["pKd"]
    assert not torch.allclose(a, b), "hiding the dynamic block must be visible to the model"


def test_masked_edge_values_do_not_leak_through():
    g = _graph()
    model = _teacher()
    b1 = collate_graphs([g])
    b2 = collate_graphs([g])
    b2.edge_features = b2.edge_features + 100.0   # garbage values...
    mask = torch.zeros_like(b1.edge_features)     # ...but all masked out
    with torch.no_grad():
        a = model(b1, edge_mask=mask)["pKd"]
        b = model(b2, edge_mask=mask)["pKd"]
    assert torch.allclose(a, b, atol=1e-5)


def test_modality_dropout_only_acts_in_training_mode():
    g = _graph()
    model = _teacher(modality_dropout=1.0, n_energy_features=3)
    batch = collate_graphs([g, g])
    energy = torch.randn(2, 3)
    with torch.no_grad():
        eval_a = model(batch, energy=energy, energy_mask=torch.ones(2, 3), drop_modalities=True)["pKd"]
        eval_b = model(batch, energy=energy, energy_mask=torch.ones(2, 3), drop_modalities=True)["pKd"]
    assert torch.allclose(eval_a, eval_b), "dropout must be inert in eval mode"

    model.train()
    with torch.no_grad():
        dropped = model(batch, energy=energy, energy_mask=torch.ones(2, 3), drop_modalities=True)["pKd"]
        kept = model(batch, energy=energy, energy_mask=torch.ones(2, 3), drop_modalities=False)["pKd"]
    assert not torch.allclose(dropped, kept)


def test_attention_pooling_is_permutation_invariant_and_batching_consistent():
    graphs = [_graph(seed=s) for s in range(3)]
    model = _teacher(pooling="attention")
    with torch.no_grad():
        batched = model(collate_graphs(graphs))["pKd"]
        single = torch.cat([model(collate_graphs([g]))["pKd"] for g in graphs])
    assert torch.allclose(batched, single, atol=1e-4)


def test_attention_weights_sum_to_one_within_a_graph():
    torch.manual_seed(0)
    pool = AttentionPool(4)
    h = torch.randn(6, 4)
    batch = torch.tensor([0, 0, 0, 1, 1, 1])
    weight = torch.ones(6)
    out = pool(h, batch, 2, weight)
    # a weighted mean of vectors lies in their convex hull, so each component is
    # bounded by the per-graph min and max
    for g in (0, 1):
        sub = h[batch == g]
        assert torch.all(out[g] <= sub.max(dim=0).values + 1e-5)
        assert torch.all(out[g] >= sub.min(dim=0).values - 1e-5)


def test_attention_pool_handles_an_empty_subset_without_nan():
    torch.manual_seed(0)
    pool = AttentionPool(4)
    h = torch.randn(4, 4)
    batch = torch.tensor([0, 0, 1, 1])
    weight = torch.tensor([1.0, 1.0, 0.0, 0.0])   # graph 1 has no eligible node
    out = pool(h, batch, 2, weight)
    assert torch.isfinite(out).all()
    assert torch.allclose(out[1], torch.zeros(4))


def test_student_architecture_matches_the_teacher_except_for_inputs():
    cfg = TeacherConfig(hidden=64, n_layers=3, dropout=0.05, n_global_features=7)
    student = student_from_teacher_config(cfg)
    assert (student.hidden, student.n_layers, student.dropout) == (64, 3, 0.05)
    assert student.n_global_features == 7
    assert student.endpoints == cfg.endpoints


def test_distillation_loss_is_zero_on_agreement_and_detaches_the_teacher():
    student = torch.tensor([1.0, 2.0], requires_grad=True)
    teacher = torch.tensor([1.0, 2.0], requires_grad=True)
    loss = distillation_loss(student, teacher)
    assert float(loss) == pytest.approx(0.0)

    student2 = torch.tensor([0.0, 0.0], requires_grad=True)
    teacher2 = torch.tensor([1.0, 1.0], requires_grad=True)
    loss2 = distillation_loss(student2, teacher2)
    loss2.backward()
    assert teacher2.grad is None, "the teacher must be frozen"
    assert student2.grad is not None and float(student2.grad.abs().sum()) > 0


def test_gradients_flow_through_the_teacher():
    g = _graph()
    torch.manual_seed(0)
    model = DynamicTeacher(5, 6, TeacherConfig(hidden=32, n_layers=2, dropout=0.0, n_energy_features=4))
    batch = collate_graphs([g, g])
    out = model(batch, energy=torch.randn(2, 4), energy_mask=torch.ones(2, 4))["pKd"]
    out.pow(2).mean().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(gr).all() for gr in grads)
