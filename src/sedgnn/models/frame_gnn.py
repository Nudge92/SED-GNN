"""Frame encoder + mean pooling: the second option AGENTS §7C allows.

One encoder, many frames
------------------------
Every frame of a complex goes through the **same** `StaticGNN` encoder, which
produces one vector per frame. Those vectors are averaged (mean pooling) and the
prediction heads read the average. So the model sees "what this complex looks
like, averaged over several snapshots" instead of "one crystal snapshot" or
"frame-averaged numbers attached to one graph".

Why mean pooling first: it has no parameters, so a difference against the static
model cannot come from extra capacity. Attention pooling over frames would add
parameters and confound the comparison -- and attention pooling over *nodes* was
already measured on this data and changed nothing (16/16 not distinguishable,
`MODEL_COMPARISON.md` §4).

Two properties the tests pin down
---------------------------------
1. **Frame order must not matter.** Mean pooling is symmetric, so shuffling the
   frames of a complex must give a bit-identical prediction. If it does not, the
   owner vector is wired wrong.
2. **With one frame it must reduce to the static path.** The pooled embedding of
   a single-frame complex has to equal `StaticGNN.embedding` on that graph,
   otherwise the frame wrapper is doing something extra and the comparison
   "1 frame vs 6 frames" no longer isolates the number of frames.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from .gnn import GnnConfig, StaticGNN

if TYPE_CHECKING:  # pragma: no cover
    from .gnn import BatchedGraph


class FrameGNN(nn.Module):
    """StaticGNN encoder applied per frame, then mean-pooled over frames."""

    def __init__(self, n_node_features: int, n_edge_features: int, cfg: GnnConfig | None = None):
        super().__init__()
        self.cfg = cfg or GnnConfig()
        c = self.cfg
        self.encoder = StaticGNN(n_node_features, n_edge_features, c)
        self.heads = nn.ModuleDict({ep: nn.Linear(c.hidden, 1) for ep in c.endpoints})
        self.log_var_heads = (
            nn.ModuleDict({ep: nn.Linear(c.hidden, 1) for ep in c.endpoints})
            if c.predict_log_variance
            else None
        )
        self.aux_energy = nn.Linear(c.hidden, c.n_aux_energy) if c.n_aux_energy else None
        self.aux_dynamics = nn.Linear(c.hidden, c.n_aux_dynamics) if c.n_aux_dynamics else None

    @staticmethod
    def _owner_of(graph: "BatchedGraph") -> torch.Tensor:
        owner = getattr(graph, "frame_owner", None)
        if owner is None:
            # 프레임 정보가 없으면 그래프 1개 = 복합체 1개로 본다. 조용히 전부를
            # 한 복합체로 평균해 버리면 예측 개수가 맞지 않아 뒤에서 터지므로,
            # 여기서 명시적으로 '1:1' 을 만든다.
            return torch.arange(graph.n_graphs, device=graph.node_features.device)
        return owner.to(graph.node_features.device)

    def pooled_embedding(self, graph: "BatchedGraph") -> torch.Tensor:
        z = self.encoder.embedding(graph)             # [n_graphs, hidden]
        owner = self._owner_of(graph)
        if owner.numel() != z.shape[0]:
            raise ValueError(
                f"frame_owner 길이 {int(owner.numel())} != 그래프 수 {int(z.shape[0])} — "
                "배치를 짤 때 프레임과 소유자가 어긋났다"
            )
        n_complex = int(owner.max().item()) + 1 if owner.numel() else 0
        summed = torch.zeros(n_complex, z.shape[-1], device=z.device, dtype=z.dtype)
        summed.index_add_(0, owner, z)
        count = torch.zeros(n_complex, device=z.device, dtype=z.dtype)
        count.index_add_(0, owner, torch.ones_like(owner, dtype=z.dtype))
        return summed / count.clamp(min=1.0).unsqueeze(-1)

    def forward(self, graph: "BatchedGraph") -> dict[str, torch.Tensor]:
        z = self.pooled_embedding(graph)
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
