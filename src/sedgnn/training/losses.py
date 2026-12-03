"""Masked multi-task objective (AGENTS.md section 8).

Three properties the tests pin down:

* a task with no observed labels in a batch contributes exactly zero and no NaN;
* every term is normalised by its own valid count, so a rare endpoint is not
  silently down-weighted by batch composition;
* the ranking term only pairs systems measured on the *same target with the
  same assay type*, because a cross-assay pair is not a comparable ordering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F

#: starting weights from AGENTS.md section 8; tuned on validation only
DEFAULT_WEIGHTS = {"affinity": 1.0, "energy": 0.2, "dynamics": 0.2, "rank": 0.1}


def masked_huber(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, delta: float = 1.0
) -> torch.Tensor:
    """Huber loss over observed entries only; 0.0 when nothing is observed."""
    mask = mask.to(pred.dtype)
    n = mask.sum()
    if float(n) == 0.0:
        return pred.sum() * 0.0  # keeps the graph, contributes nothing
    safe_target = torch.where(mask.bool(), target, torch.zeros_like(target))
    per = F.huber_loss(pred, safe_target, reduction="none", delta=delta)
    return (per * mask).sum() / n


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(pred.dtype)
    n = mask.sum()
    if float(n) == 0.0:
        return pred.sum() * 0.0
    safe_target = torch.where(mask.bool(), target, torch.zeros_like(target))
    return (((pred - safe_target) ** 2) * mask).sum() / n


def gaussian_nll(
    pred: torch.Tensor,
    target: torch.Tensor,
    log_var: torch.Tensor,
    mask: torch.Tensor,
    log_var_min: float = -6.0,
    log_var_max: float = 4.0,
) -> torch.Tensor:
    """Heteroscedastic NLL with a bounded log variance.

    The bound matters: an unbounded log variance lets the model drive the
    variance to zero on easy systems and claim arbitrary confidence.
    """
    mask = mask.to(pred.dtype)
    n = mask.sum()
    if float(n) == 0.0:
        return pred.sum() * 0.0
    lv = log_var.clamp(log_var_min, log_var_max)
    safe_target = torch.where(mask.bool(), target, torch.zeros_like(target))
    per = 0.5 * (lv + (pred - safe_target) ** 2 / lv.exp())
    return (per * mask).sum() / n


def within_target_ranking_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    target_group: Sequence[str],
    assay_group: Sequence[str],
    margin_scale: float = 1.0,
    max_pairs: int = 4096,
) -> torch.Tensor:
    """Margin ranking over pairs sharing a target *and* an assay type.

    A pair contributes only if both labels are observed, the systems share a
    protein target and share an assay type, and their measured values differ.
    """
    device = pred.device
    obs = mask.bool()
    idx = torch.nonzero(obs, as_tuple=False).flatten()
    if idx.numel() < 2:
        return pred.sum() * 0.0
    groups = [f"{target_group[i]}||{assay_group[i]}" for i in idx.tolist()]
    pairs_i: list[int] = []
    pairs_j: list[int] = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            if groups[a] != groups[b]:
                continue
            pairs_i.append(int(idx[a]))
            pairs_j.append(int(idx[b]))
            if len(pairs_i) >= max_pairs:
                break
        if len(pairs_i) >= max_pairs:
            break
    if not pairs_i:
        return pred.sum() * 0.0
    i = torch.tensor(pairs_i, device=device, dtype=torch.long)
    j = torch.tensor(pairs_j, device=device, dtype=torch.long)
    dy = target[i] - target[j]
    keep = dy.abs() > 1e-8
    if not bool(keep.any()):
        return pred.sum() * 0.0
    i, j, dy = i[keep], j[keep], dy[keep]
    sign = torch.sign(dy)
    dp = pred[i] - pred[j]
    margin = margin_scale * dy.abs()
    return F.relu(margin - sign * dp).mean()


@dataclass
class LossTerms:
    total: torch.Tensor
    parts: dict[str, torch.Tensor]
    counts: dict[str, int]

    def item_parts(self) -> dict[str, float]:
        return {k: float(v.detach()) for k, v in self.parts.items()}


def multitask_loss(
    affinity_pred: Mapping[str, torch.Tensor],
    affinity_target: Mapping[str, torch.Tensor],
    affinity_mask: Mapping[str, torch.Tensor],
    *,
    energy_pred: torch.Tensor | None = None,
    energy_target: torch.Tensor | None = None,
    energy_mask: torch.Tensor | None = None,
    dynamics_pred: torch.Tensor | None = None,
    dynamics_target: torch.Tensor | None = None,
    dynamics_mask: torch.Tensor | None = None,
    rank_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, Sequence[str], Sequence[str]] | None = None,
    weights: Mapping[str, float] | None = None,
    huber_delta: float = 1.0,
) -> LossTerms:
    w = dict(DEFAULT_WEIGHTS)
    w.update(weights or {})
    parts: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}

    any_pred = next(iter(affinity_pred.values()))
    affinity_total = any_pred.sum() * 0.0
    for endpoint, pred in affinity_pred.items():
        m = affinity_mask[endpoint]
        term = masked_huber(pred, affinity_target[endpoint], m, delta=huber_delta)
        parts[f"affinity_{endpoint}"] = term
        counts[f"affinity_{endpoint}"] = int(m.sum())
        affinity_total = affinity_total + term
    parts["affinity"] = affinity_total

    total = w["affinity"] * affinity_total
    if energy_pred is not None and energy_target is not None and energy_mask is not None:
        term = masked_huber(energy_pred, energy_target, energy_mask, delta=huber_delta)
        parts["energy"] = term
        counts["energy"] = int(energy_mask.sum())
        total = total + w["energy"] * term
    if dynamics_pred is not None and dynamics_target is not None and dynamics_mask is not None:
        term = masked_huber(dynamics_pred, dynamics_target, dynamics_mask, delta=huber_delta)
        parts["dynamics"] = term
        counts["dynamics"] = int(dynamics_mask.sum())
        total = total + w["dynamics"] * term
    if rank_inputs is not None:
        pred, target, mask, tgroup, agroup = rank_inputs
        term = within_target_ranking_loss(pred, target, mask, tgroup, agroup)
        parts["rank"] = term
        total = total + w["rank"] * term
    parts["total"] = total
    return LossTerms(total=total, parts=parts, counts=counts)
