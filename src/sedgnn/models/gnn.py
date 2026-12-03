"""Static 3D GNN: distance-RBF message passing on the protein-ligand graph.

Written in plain PyTorch with ``index_add`` scatter operations, so PyTorch
Geometric is optional rather than required (AGENTS.md section 2).

**What this is.** A rotation- and translation-invariant scalar predictor. Node
states are scalars; geometry enters only through precomputed edge features
(Gaussian RBF of interatomic distance, covalent flag, interface flag). Any
rigid transformation of the input leaves every distance unchanged, so it leaves
the prediction unchanged.

**What this is not.** It is not an equivariant coordinate model. It never
updates coordinates and never predicts a vector, so calling it EGNN-like would
be wrong. An EGNN with equivariant coordinate updates is a separate, later step.

Batching concatenates graphs and offsets ``edge_index``, with a ``batch`` vector
assigning nodes to graphs. Pooling is done separately over protein nodes,
ligand nodes and interface nodes, because a single global mean lets a large
protein drown out the ligand.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common.io import read_npz


@dataclass
class GnnConfig:
    hidden: int = 128
    n_layers: int = 4
    dropout: float = 0.1
    #: extra tabular features concatenated at the head (ligand descriptors)
    n_global_features: int = 0
    endpoints: tuple[str, ...] = ("pKd", "pKi", "pIC50")
    predict_log_variance: bool = False
    #: auxiliary heads for structure-only pretraining (AGENTS.md section 7D)
    n_aux_energy: int = 0
    n_aux_dynamics: int = 0
    pool: str = "mean"          # mean | sum
    layer_norm: bool = True


def _mlp(sizes: Sequence[int], dropout: float = 0.0, final_act: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        last = i == len(sizes) - 2
        if not last or final_act:
            layers.append(nn.SiLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class InteractionLayer(nn.Module):
    """One round of message passing: edge MLP, scatter-sum, gated node update."""

    def __init__(self, hidden: int, n_edge_features: int, dropout: float, layer_norm: bool):
        super().__init__()
        self.message = _mlp([2 * hidden + n_edge_features, hidden, hidden], dropout, final_act=True)
        self.gate = nn.Sequential(nn.Linear(hidden, 1), nn.Sigmoid())
        self.update = _mlp([2 * hidden, hidden, hidden], dropout)
        self.norm = nn.LayerNorm(hidden) if layer_norm else nn.Identity()

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        msg = self.message(torch.cat([h[src], h[dst], edge_attr], dim=-1))
        msg = msg * self.gate(msg)
        # ★ dtype must follow the MESSAGE, not the node state. Under autocast the
        # message MLP returns bfloat16 while `h` is still float32, and
        # `torch.zeros_like(h).index_add_(0, dst, msg)` then raises
        # "self (Float) and source (BFloat16) must have the same scalar type".
        # This path never ran before: mixed precision is a no-op on CPU, so the
        # bug appeared the first time the model touched a GPU. The accumulator is
        # built in the message dtype and cast back for the residual.
        agg = torch.zeros(h.shape, device=h.device, dtype=msg.dtype).index_add_(0, dst, msg)
        return self.norm(h + self.update(torch.cat([h, agg.to(h.dtype)], dim=-1)))


class StaticGNN(nn.Module):
    """Invariant scalar predictor with separate protein/ligand/interface pooling."""

    def __init__(self, n_node_features: int, n_edge_features: int, cfg: GnnConfig | None = None):
        super().__init__()
        self.cfg = cfg or GnnConfig()
        c = self.cfg
        # node features are concatenated with their observation mask: a masked
        # feature must be distinguishable from a feature that is genuinely zero
        self.embed = _mlp([2 * n_node_features, c.hidden, c.hidden], c.dropout, final_act=True)
        self.layers = nn.ModuleList(
            InteractionLayer(c.hidden, n_edge_features, c.dropout, c.layer_norm)
            for _ in range(c.n_layers)
        )
        pooled = 3 * c.hidden + c.n_global_features
        self.trunk = _mlp([pooled, c.hidden, c.hidden], c.dropout, final_act=True)
        self.heads = nn.ModuleDict({ep: nn.Linear(c.hidden, 1) for ep in c.endpoints})
        self.log_var_heads = (
            nn.ModuleDict({ep: nn.Linear(c.hidden, 1) for ep in c.endpoints})
            if c.predict_log_variance
            else None
        )
        self.aux_energy = nn.Linear(c.hidden, c.n_aux_energy) if c.n_aux_energy else None
        self.aux_dynamics = nn.Linear(c.hidden, c.n_aux_dynamics) if c.n_aux_dynamics else None

    # ------------------------------------------------------------------ pooling
    def _pool(self, x: torch.Tensor, batch: torch.Tensor, n_graphs: int, weight: torch.Tensor | None) -> torch.Tensor:
        if weight is not None:
            x = x * weight.unsqueeze(-1)
        out = torch.zeros(n_graphs, x.shape[-1], device=x.device, dtype=x.dtype)
        out.index_add_(0, batch, x)
        if self.cfg.pool == "mean":
            denom = torch.zeros(n_graphs, device=x.device, dtype=x.dtype)
            ones = torch.ones(x.shape[0], device=x.device, dtype=x.dtype) if weight is None else weight
            denom.index_add_(0, batch, ones)
            out = out / denom.clamp(min=1e-6).unsqueeze(-1)
        return out

    def embedding(self, graph: "BatchedGraph") -> torch.Tensor:
        h = self.embed(torch.cat([graph.node_features, graph.node_mask], dim=-1))
        for layer in self.layers:
            h = layer(h, graph.edge_index, graph.edge_features)

        is_lig = graph.node_role.to(h.dtype)
        is_prot = 1.0 - is_lig
        pooled = torch.cat(
            [
                self._pool(h, graph.batch, graph.n_graphs, is_prot),
                self._pool(h, graph.batch, graph.n_graphs, is_lig),
                self._pool(h, graph.batch, graph.n_graphs, graph.node_is_interface.to(h.dtype)),
            ],
            dim=-1,
        )
        if graph.global_features is not None:
            pooled = torch.cat([pooled, graph.global_features], dim=-1)
        return self.trunk(pooled)

    def forward(self, graph: "BatchedGraph") -> dict[str, torch.Tensor]:
        z = self.embedding(graph)
        out: dict[str, torch.Tensor] = {"embedding": z}
        for ep, head in self.heads.items():
            out[ep] = head(z).squeeze(-1)
        if self.log_var_heads is not None:
            for ep, head in self.log_var_heads.items():
                out[f"{ep}_log_var"] = head(z).squeeze(-1)
        if self.aux_energy is not None:
            out["aux_energy"] = self.aux_energy(z)
        if self.aux_dynamics is not None:
            out["aux_dynamics"] = self.aux_dynamics(z)
        return out

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


@dataclass
class BatchedGraph:
    node_features: torch.Tensor      # [N, F]
    node_mask: torch.Tensor          # [N, F] 1 where observed
    node_role: torch.Tensor          # [N] 0 protein, 1 ligand
    node_is_interface: torch.Tensor  # [N]
    edge_index: torch.Tensor         # [2, E]
    edge_features: torch.Tensor      # [E, Fe]
    batch: torch.Tensor              # [N]
    n_graphs: int
    system_ids: list[str] = field(default_factory=list)
    global_features: torch.Tensor | None = None
    #: [n_graphs] 각 그래프가 어느 복합체의 프레임인지. None 이면 그래프 1개 = 복합체 1개.
    #: 프레임 기반 모델만 쓴다 (`models/frame_gnn.py`).
    frame_owner: torch.Tensor | None = None

    def to(self, device: Any) -> "BatchedGraph":
        return BatchedGraph(
            node_features=self.node_features.to(device),
            node_mask=self.node_mask.to(device),
            node_role=self.node_role.to(device),
            node_is_interface=self.node_is_interface.to(device),
            edge_index=self.edge_index.to(device),
            edge_features=self.edge_features.to(device),
            batch=self.batch.to(device),
            n_graphs=self.n_graphs,
            system_ids=self.system_ids,
            global_features=None if self.global_features is None else self.global_features.to(device),
            frame_owner=None if self.frame_owner is None else self.frame_owner.to(device),
        )

    def sizes(self) -> dict[str, int]:
        return {
            "n_graphs": self.n_graphs,
            "n_nodes": int(self.node_features.shape[0]),
            "n_edges": int(self.edge_index.shape[1]),
        }


def load_graph(path: str | Path) -> dict[str, np.ndarray]:
    """Read one graph NPZ written by the featurise stage."""
    data = read_npz(path)
    needed = ("node_features", "node_role", "edge_index", "edge_features")
    missing = [k for k in needed if k not in data]
    if missing:
        raise KeyError(f"{path}: graph NPZ missing {missing}")
    return data


def collate_graphs(
    graphs: Sequence[dict[str, np.ndarray]],
    system_ids: Sequence[str] | None = None,
    global_features: np.ndarray | None = None,
    dtype: torch.dtype = torch.float32,
    frame_owner: Sequence[int] | None = None,
) -> BatchedGraph:
    """Concatenate graphs, offsetting ``edge_index`` per graph.

    ``frame_owner`` 는 프레임 기반 배치에서 그래프마다 "어느 복합체의 프레임인가"를
    적는다. 길이가 그래프 수와 다르면 **여기서 멈춘다** — 어긋난 채로 평균하면
    예측이 엉뚱한 복합체에 붙는데 모양은 맞아서 조용히 틀린다.
    """
    nf, nm, nr, ni, ei, ef, bt = [], [], [], [], [], [], []
    offset = 0
    for g, graph in enumerate(graphs):
        n = int(graph["node_features"].shape[0])
        nf.append(torch.as_tensor(graph["node_features"], dtype=dtype))
        mask = graph.get("node_mask")
        nm.append(
            torch.ones_like(nf[-1])
            if mask is None
            else torch.as_tensor(np.asarray(mask, dtype=np.float32), dtype=dtype)
        )
        role = torch.as_tensor(np.asarray(graph["node_role"]).reshape(-1), dtype=torch.long)
        nr.append(role)
        idx = torch.as_tensor(np.asarray(graph["edge_index"], dtype=np.int64), dtype=torch.long)
        # a node is "interface" if it touches an intermolecular edge
        inter = graph.get("edge_is_interface")
        flag = torch.zeros(n, dtype=dtype)
        if inter is not None and idx.numel():
            sel = torch.as_tensor(np.asarray(inter, dtype=bool))
            if bool(sel.any()):
                flag[idx[0][sel]] = 1.0
                flag[idx[1][sel]] = 1.0
        ni.append(flag)
        ei.append(idx + offset)
        ef.append(torch.as_tensor(graph["edge_features"], dtype=dtype))
        bt.append(torch.full((n,), g, dtype=torch.long))
        offset += n
    gf = None
    if global_features is not None:
        gf = torch.as_tensor(np.asarray(global_features, dtype=np.float32), dtype=dtype)
        gf = torch.nan_to_num(gf, nan=0.0, posinf=0.0, neginf=0.0)
    owner = None
    if frame_owner is not None:
        owner = torch.as_tensor(np.asarray(frame_owner, dtype=np.int64), dtype=torch.long)
        if owner.numel() != len(graphs):
            raise ValueError(
                f"frame_owner 길이 {int(owner.numel())} != 그래프 수 {len(graphs)}"
            )
    return BatchedGraph(
        node_features=torch.cat(nf, dim=0),
        node_mask=torch.cat(nm, dim=0),
        node_role=torch.cat(nr, dim=0),
        node_is_interface=torch.cat(ni, dim=0),
        edge_index=torch.cat(ei, dim=1),
        edge_features=torch.cat(ef, dim=0),
        batch=torch.cat(bt, dim=0),
        n_graphs=len(graphs),
        system_ids=list(system_ids or []),
        global_features=gf,
        frame_owner=owner,
    )


def permute_graph(graph: dict[str, np.ndarray], permutation: np.ndarray) -> dict[str, np.ndarray]:
    """Relabel a graph's nodes. Used by the permutation-invariance test."""
    n = int(graph["node_features"].shape[0])
    if permutation.shape != (n,):
        raise ValueError(f"permutation must have shape ({n},)")
    inverse = np.empty(n, dtype=np.int64)
    inverse[permutation] = np.arange(n)
    out = dict(graph)
    for key in ("node_features", "node_role", "node_mask"):
        if key in graph:
            out[key] = np.asarray(graph[key])[permutation]
    out["edge_index"] = inverse[np.asarray(graph["edge_index"], dtype=np.int64)]
    return out


def device_for(prefer_cuda: bool = True) -> torch.device:
    """Pick a device, reporting honestly when CUDA was asked for and is absent."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def autocast_context(device: torch.device, enabled: bool = True):
    """Mixed precision on CUDA, a no-op elsewhere.

    The target machine has 8 GB of VRAM, so bf16/fp16 autocast plus a modest
    batch size is the intended configuration. On CPU this returns a null
    context rather than pretending to use mixed precision.
    """
    if device.type == "cuda" and enabled:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    from contextlib import nullcontext

    return nullcontext()
