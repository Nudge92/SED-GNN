"""Target construction from the affinity table.

Endpoints stay separate: pKd, pKi and pIC50 are different measurements and are
never averaged together. Within one endpoint, repeated measurements of the same
system are aggregated robustly (median) and carry their count and dispersion, so
a system measured once and a system measured five times are distinguishable and
neither inflates the independent sample count.

Censored records are excluded from the training target by default and kept in a
separate table for an optional censored likelihood. Their ``relation`` is in
**p-value space**, which is the opposite of the concentration inequality the
source wrote: ``Kd > 10 mM`` is a weak binder and becomes ``pKd < 2``. The
``relation_space`` column records which quantity the relation is about.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .schema import ENDPOINTS


@dataclass
class TargetSet:
    endpoint: str
    frame: pd.DataFrame          # index system_id; columns value, n, dispersion
    censored: pd.DataFrame
    excluded: pd.DataFrame
    stats: dict[str, Any]

    @property
    def system_ids(self) -> list[str]:
        return [str(s) for s in self.frame.index]

    def y(self, system_ids: list[str]) -> np.ndarray:
        return self.frame.loc[system_ids, "value"].to_numpy(dtype=float)


def build_targets(
    affinity: pd.DataFrame,
    endpoint: str = "pKd",
    *,
    max_dispersion: float | None = 1.0,
    include_censored: bool = False,
) -> TargetSet:
    if endpoint not in ENDPOINTS:
        raise ValueError(f"unknown endpoint {endpoint!r}; allowed {ENDPOINTS}")
    df = affinity[affinity["endpoint"].astype(str) == endpoint].copy()
    stats: dict[str, Any] = {
        "endpoint": endpoint,
        "n_affinity_rows_all_endpoints": int(len(affinity)),
        "n_rows_this_endpoint": int(len(df)),
    }
    censored = df[df["relation"].astype(str) != "="].copy()
    exact = df[df["relation"].astype(str) == "="].copy()
    stats["n_censored_rows"] = int(len(censored))
    if include_censored:
        exact = df.copy()
        stats["censored_included"] = True

    excluded_rows: list[dict[str, Any]] = []
    grouped = exact.groupby(exact["system_id"].astype(str))["value"].agg(
        value="median", n="count", dispersion=lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0
    )
    if max_dispersion is not None and len(grouped):
        bad = grouped[grouped["dispersion"] > max_dispersion]
        for sid, row in bad.iterrows():
            excluded_rows.append(
                {
                    "system_id": sid,
                    "reason": "replicate_dispersion_too_large",
                    "detail": f"sd={row['dispersion']:.2f} > {max_dispersion}",
                }
            )
        grouped = grouped.drop(index=bad.index)
    grouped = grouped.sort_index()
    stats["n_systems"] = int(len(grouped))
    stats["n_systems_multi_measurement"] = int((grouped["n"] > 1).sum())
    stats["n_excluded"] = len(excluded_rows)
    if len(grouped):
        stats["value_range"] = [float(grouped["value"].min()), float(grouped["value"].max())]
        stats["value_mean"] = float(grouped["value"].mean())
        stats["value_std"] = float(grouped["value"].std(ddof=1)) if len(grouped) > 1 else 0.0
    return TargetSet(
        endpoint=endpoint,
        frame=grouped,
        censored=censored,
        excluded=pd.DataFrame(excluded_rows) if excluded_rows else pd.DataFrame(columns=["system_id", "reason", "detail"]),
        stats=stats,
    )


def endpoint_availability(affinity: pd.DataFrame) -> pd.DataFrame:
    """How many systems each endpoint has; the basis for the masked heads."""
    rows = []
    for ep in ENDPOINTS:
        sub = affinity[affinity["endpoint"].astype(str) == ep]
        rows.append(
            {
                "endpoint": ep,
                "n_rows": int(len(sub)),
                "n_systems": int(sub["system_id"].nunique()),
                "n_exact": int((sub["relation"].astype(str) == "=").sum()),
            }
        )
    return pd.DataFrame(rows)
