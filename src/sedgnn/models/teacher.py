"""Dynamic teacher: dynamic summary graph + energy branch, with modality masks.

Structure (AGENTS.md section 7C, MVP variant):

    dynamic summary graph  ->  shared interaction layers  ->  pooling
    energy summary vector  ->  masked MLP branch         ->  concat
    ligand / static tabular features                      ->  concat
                                                          ->  MLP -> heads

Three things this module is careful about.

**Masks, not zeros.** Both the dynamic edge block and the energy vector carry
observation masks, and both are concatenated with their mask before entering a
layer. An edge with no MD evidence and an edge with a measured occupancy of zero
are different inputs.

**Modality dropout.** During training the dynamic block and the energy branch
are each randomly marked unobserved. Without it the teacher learns to depend on
modalities that a real system may not have, and its predictions on a static-only
system become extrapolation.

**Pooling is aggregation, not thermodynamics.** Attention pooling here is a
learned weighted mean. It is not a partition function, the weights are not
Boltzmann factors, and MM-PBSA scores are not reweighted by default. Calling
attention weights "populations" would be a physical claim this architecture
cannot support.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from .gnn import BatchedGraph, GnnConfig, InteractionLayer, _mlp


@dataclass
class TeacherConfig:
    hidden: int = 128
    n_layers: int = 4
    dropout: float = 0.1
    layer_norm: bool = True
    endpoints: tuple[str, ...] = ("pKd", "pKi", "pIC50")
    predict_log_variance: bool = False
    #: length of the per-system energy summary vector (component means etc.)
    n_energy_features: int = 0
    #: length of the tabular block (ligand descriptors, static scalars)
    n_global_features: int = 0
    pooling: str = "mean"        # mean | attention
    #: probability of marking a modality unobserved during training
    modality_dropout: float = 0.2
    pool_parts: tuple[str, ...] = ("protein", "ligand", "interface")


class MaskedBranch(nn.Module):
    """MLP over [values, mask], returning zeros when nothing is observed.

    Returning a learned bias for an all-missing input would let the model treat
    "no energy data" as a particular energy value. The gate makes the branch's
    contribution exactly zero instead, and the availability flag is passed on
    separately so the head can still condition on it.
    """

    def __init__(self, n_features: int, hidden: int, dropout: float):
        super().__init__()
        self.n_features = n_features
        self.net = _mlp([2 * n_features, hidden, hidden], dropout, final_act=True) if n_features else None

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.net is None:
            return values.new_zeros((values.shape[0], 0))
        safe = torch.where(mask.bool(), values, torch.zeros_like(values))
        out = self.net(torch.cat([safe, mask.to(values.dtype)], dim=-1))
        # the gate follows the OUTPUT dtype: under autocast `out` is bfloat16
        # while `values` is still float32 (see InteractionLayer for the same trap)
        any_observed = (mask.sum(dim=-1, keepdim=True) > 0).to(out.dtype)
        return out * any_observed


class AttentionPool(nn.Module):
    """Learned weighted mean over a node subset. Not a partition function."""

    def __init__(self, hidden: int):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(
        self, h: torch.Tensor, batch: torch.Tensor, n_graphs: int, weight: torch.Tensor
    ) -> torch.Tensor:
        logits = self.score(h).squeeze(-1)
        # mask out nodes outside the subset by pushing their logit to -inf
        logits = logits.masked_fill(weight <= 0, float("-inf"))
        # per-graph softmax via a scatter max/sum, done in float32 for stability
        logits32 = logits.float()
        max_per = torch.full((n_graphs,), float("-inf"), device=h.device)
        max_per = max_per.index_reduce(0, batch, logits32, "amax", include_self=True)
        shifted = torch.exp(logits32 - max_per[batch].clamp(min=-1e30))
        shifted = torch.nan_to_num(shifted, nan=0.0, posinf=0.0, neginf=0.0)
        denom = torch.zeros(n_graphs, device=h.device).index_add_(0, batch, shifted)
        alpha = (shifted / denom.clamp(min=1e-12)[batch]).to(h.dtype)
        out = torch.zeros(n_graphs, h.shape[-1], device=h.device, dtype=h.dtype)
        return out.index_add_(0, batch, h * alpha.unsqueeze(-1))


class DynamicTeacher(nn.Module):
    """Teacher over a dynamic summary graph plus an energy summary branch."""

    def __init__(
        self,
        n_node_features: int,
        n_edge_features: int,
        cfg: TeacherConfig | None = None,
    ):
        super().__init__()
        self.cfg = cfg or TeacherConfig()
        c = self.cfg
        # nodes and edges are both concatenated with their masks
        self.node_embed = _mlp([2 * n_node_features, c.hidden, c.hidden], c.dropout, final_act=True)
        self.edge_in = 2 * n_edge_features
        self.layers = nn.ModuleList(
            InteractionLayer(c.hidden, self.edge_in, c.dropout, c.layer_norm) for _ in range(c.n_layers)
        )
        self.attention = (
            nn.ModuleList(AttentionPool(c.hidden) for _ in c.pool_parts)
            if c.pooling == "attention"
            else None
        )
        self.energy_branch = MaskedBranch(c.n_energy_features, c.hidden, c.dropout)
        n_energy_out = c.hidden if c.n_energy_features else 0
        pooled = len(c.pool_parts) * c.hidden + n_energy_out + c.n_global_features + 2
        self.trunk = _mlp([pooled, c.hidden, c.hidden], c.dropout, final_act=True)
        self.heads = nn.ModuleDict({ep: nn.Linear(c.hidden, 1) for ep in c.endpoints})
        self.log_var_heads = (
            nn.ModuleDict({ep: nn.Linear(c.hidden, 1) for ep in c.endpoints})
            if c.predict_log_variance
            else None
        )

    # -------------------------------------------------------------- utilities
    def _pool_part(
        self, h: torch.Tensor, batch: torch.Tensor, n_graphs: int, weight: torch.Tensor, index: int
    ) -> torch.Tensor:
        if self.attention is not None:
            return self.attention[index](h, batch, n_graphs, weight)
        x = h * weight.unsqueeze(-1)
        out = torch.zeros(n_graphs, h.shape[-1], device=h.device, dtype=h.dtype)
        out.index_add_(0, batch, x)
        denom = torch.zeros(n_graphs, device=h.device, dtype=h.dtype).index_add_(0, batch, weight)
        return out / denom.clamp(min=1e-6).unsqueeze(-1)

    def forward(
        self,
        graph: BatchedGraph,
        *,
        edge_mask: torch.Tensor | None = None,
        energy: torch.Tensor | None = None,
        energy_mask: torch.Tensor | None = None,
        drop_modalities: bool = False,
    ) -> dict[str, torch.Tensor]:
        c = self.cfg
        n_graphs = graph.n_graphs
        em = torch.ones_like(graph.edge_features) if edge_mask is None else edge_mask.to(graph.edge_features.dtype)

        if energy is None or c.n_energy_features == 0:
            energy = graph.node_features.new_zeros((n_graphs, c.n_energy_features))
            energy_mask = torch.zeros_like(energy)
        if energy_mask is None:
            energy_mask = torch.ones_like(energy)

        dynamic_available = (em.sum(dim=-1) > 0).to(em.dtype)
        if drop_modalities and self.training and c.modality_dropout > 0:
            # per-graph modality dropout: whole graphs lose their dynamic block
            keep_dyn = (torch.rand(n_graphs, device=em.device) >= c.modality_dropout).to(em.dtype)
            # an edge belongs to the graph of its endpoints, so look the keep
            # flag up through the batch vector of the edge's source node
            edge_graph = graph.batch[graph.edge_index[0]]
            em = em * keep_dyn[edge_graph].unsqueeze(-1)
            keep_en = (torch.rand(n_graphs, device=em.device) >= c.modality_dropout).to(energy_mask.dtype)
            energy_mask = energy_mask * keep_en.unsqueeze(-1)

        h = self.node_embed(torch.cat([graph.node_features, graph.node_mask.to(graph.node_features.dtype)], dim=-1))
        edge_attr = torch.cat([graph.edge_features * em, em], dim=-1)
        for layer in self.layers:
            h = layer(h, graph.edge_index, edge_attr)

        is_lig = graph.node_role.to(h.dtype)
        weights = {
            "protein": 1.0 - is_lig,
            "ligand": is_lig,
            "interface": graph.node_is_interface.to(h.dtype),
        }
        pooled = [
            self._pool_part(h, graph.batch, n_graphs, weights[part], i)
            for i, part in enumerate(c.pool_parts)
        ]
        parts = pooled + [self.energy_branch(energy, energy_mask)]
        if graph.global_features is not None and c.n_global_features:
            parts.append(graph.global_features)
        # explicit availability flags, so "modality absent" is an input, not an inference
        parts.append(
            torch.stack(
                [
                    (energy_mask.sum(dim=-1) > 0).to(h.dtype),
                    torch.zeros(n_graphs, device=h.device, dtype=h.dtype).index_add_(
                        0, graph.batch[graph.edge_index[0]], dynamic_available.to(h.dtype)
                    ).clamp(max=1.0),
                ],
                dim=-1,
            )
        )
        z = self.trunk(torch.cat(parts, dim=-1))

        out: dict[str, torch.Tensor] = {"embedding": z}
        for ep, head in self.heads.items():
            out[ep] = head(z).squeeze(-1)
        if self.log_var_heads is not None:
            for ep, head in self.log_var_heads.items():
                out[f"{ep}_log_var"] = head(z).squeeze(-1)
        return out

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def student_from_teacher_config(cfg: TeacherConfig) -> GnnConfig:
    """Matching static-student architecture for a like-for-like comparison.

    The student must differ from the teacher only in what it can see, not in
    width or depth; otherwise a distillation result is confounded by capacity.
    """
    return GnnConfig(
        hidden=cfg.hidden,
        n_layers=cfg.n_layers,
        dropout=cfg.dropout,
        n_global_features=cfg.n_global_features,
        endpoints=cfg.endpoints,
        predict_log_variance=cfg.predict_log_variance,
        layer_norm=cfg.layer_norm,
    )


def distillation_loss(
    student_pred: torch.Tensor,
    teacher_pred: torch.Tensor,
    *,
    student_embedding: torch.Tensor | None = None,
    teacher_embedding: torch.Tensor | None = None,
    projection: nn.Module | None = None,
    weight_prediction: float = 1.0,
    weight_embedding: float = 0.0,
) -> torch.Tensor:
    """Teacher-prediction distillation, with optional projected embedding match.

    The teacher is frozen by the caller and should supply out-of-fold
    predictions for labelled training systems; using in-fold teacher
    predictions lets the student inherit the teacher's memorisation.
    """
    loss = weight_prediction * torch.nn.functional.huber_loss(
        student_pred, teacher_pred.detach(), delta=1.0
    )
    if (
        weight_embedding > 0
        and student_embedding is not None
        and teacher_embedding is not None
        and projection is not None
    ):
        loss = loss + weight_embedding * torch.nn.functional.mse_loss(
            projection(student_embedding), teacher_embedding.detach()
        )
    return loss
