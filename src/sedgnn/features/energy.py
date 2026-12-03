"""Computed-energy features (AGENTS.md section 6.3).

These are *computed* quantities. MM-PBSA-style scores are proxies, not
experimental free energies, and the feature registry marks every column here
``measured=False``. Three rules are enforced in code:

1. A replica- or system-level mean can never produce a variance, a quantile or
   a per-frame value. Those columns come back as NaN with the mask column set,
   not as zeros.
2. Component means are used as means, with a level column recording what they
   are. Nothing is broadcast onto frames.
3. Per-atom / per-contact / per-buried-SASA normalisations guard the
   denominator; a zero denominator yields NaN, never ``inf``.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from ..common.units import energy_to_kcal_per_mol
from ..data.schema import ENERGY_COMPONENTS
from . import geometry as geo

DERIVED = ("net_polar", "net_nonpolar")


class EnergyJoinError(ValueError):
    pass


def normalize_units(df: pd.DataFrame) -> pd.DataFrame:
    """Convert every component column to kcal/mol using the row's units_raw."""
    out = df.copy()
    if "units_raw" not in out.columns:
        raise EnergyJoinError("energy table must carry units_raw; unit guessing is not allowed")
    factors = []
    for u in out["units_raw"].astype(str):
        factors.append(energy_to_kcal_per_mol(1.0, u))
    f = np.asarray(factors, dtype=float)
    for col in ENERGY_COMPONENTS:
        if col in out.columns:
            out[col] = out[col].astype(float) * f
    out["units"] = "kcal/mol"
    return out


def _series_summary(values: np.ndarray, prefix: str, *, allow_distribution: bool) -> dict[str, float]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {f"{prefix}_mean": np.nan, f"{prefix}_n": 0.0}
    if not allow_distribution:
        # mean-only input: a std or a quantile here would be invented
        return {f"{prefix}_mean": float(np.mean(v)), f"{prefix}_n": float(v.size)}
    out = geo.quantile_summary(v, prefix)
    if v.size >= 8:
        out[f"{prefix}_skew"] = float(_skew(v))
        out[f"{prefix}_kurtosis"] = float(_kurtosis(v))
    return out


def _skew(v: np.ndarray) -> float:
    m = v.mean()
    s = v.std(ddof=1)
    if s == 0:
        return np.nan
    return float(np.mean(((v - m) / s) ** 3))


def _kurtosis(v: np.ndarray) -> float:
    m = v.mean()
    s = v.std(ddof=1)
    if s == 0:
        return np.nan
    return float(np.mean(((v - m) / s) ** 4) - 3.0)


def replica_energy_features(
    rows: pd.DataFrame,
    *,
    frame_uids_in_use: Sequence[str] | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Energy features for one (system, trajectory, replica).

    ``rows`` must already be restricted to a single traj_id. When
    ``frame_uids_in_use`` is given, only frame-level rows whose frame_uid is in
    that set are used: this is what keeps the energy series aligned to the very
    frames the MD features were computed on.
    """
    if rows.empty:
        return {}, {"level": "absent", "n_rows": 0}
    levels = sorted(set(rows["level"].astype(str)))
    if len(levels) > 1:
        raise EnergyJoinError(
            f"one replica carries energies at several levels {levels}; "
            "mixing frame-level and mean-only records is not allowed"
        )
    level = levels[0]
    protocols = sorted(set(rows["protocol"].astype(str)))
    rows = normalize_units(rows)

    meta: dict[str, Any] = {
        "level": level,
        "protocols": protocols,
        "n_rows": int(len(rows)),
        "n_rows_used": int(len(rows)),
        "aligned_to_md_frames": False,
        "has_frame_series": level == "frame",
    }

    if level == "frame":
        if frame_uids_in_use is not None:
            keep = rows["frame_uid"].astype(str).isin(set(map(str, frame_uids_in_use)))
            rows = rows[keep]
            meta["n_rows_used"] = int(len(rows))
            meta["aligned_to_md_frames"] = True
            if rows.empty:
                raise EnergyJoinError(
                    "frame-level energies exist but none of their frame_uids match the frames "
                    "the MD features used; joining them by index or by time is forbidden"
                )
            rows = rows.sort_values("frame_index")
    allow_dist = level == "frame"

    feats: dict[str, float] = {}
    comp: dict[str, np.ndarray] = {}
    for col in ENERGY_COMPONENTS:
        vals = rows[col].astype(float).to_numpy() if col in rows.columns else np.array([])
        comp[col] = vals
        feats.update(_series_summary(vals, f"en_{col}", allow_distribution=allow_dist))

    # derived combinations, computed element-wise where a series exists
    if comp["e_elec"].size and comp["g_polar"].size == comp["e_elec"].size:
        feats.update(
            _series_summary(comp["e_elec"] + comp["g_polar"], "en_net_polar", allow_distribution=allow_dist)
        )
    if comp["e_vdw"].size and comp["g_nonpolar"].size == comp["e_vdw"].size:
        feats.update(
            _series_summary(
                comp["e_vdw"] + comp["g_nonpolar"], "en_net_nonpolar", allow_distribution=allow_dist
            )
        )

    # component covariance only when the series are genuinely frame-aligned
    if allow_dist and comp["e_vdw"].size >= 3:
        names = [c for c in ENERGY_COMPONENTS if comp[c].size == comp["e_vdw"].size]
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = comp[names[i]], comp[names[j]]
                if np.std(a) > 0 and np.std(b) > 0:
                    feats[f"en_corr_{names[i]}_{names[j]}"] = float(np.corrcoef(a, b)[0, 1])
    feats["en_level_is_frame"] = float(level == "frame")
    feats["en_n_records"] = float(meta["n_rows_used"])
    return feats, meta


def normalize_by_size(
    feats: dict[str, float],
    *,
    n_heavy_atoms: float | None,
    n_contacts: float | None,
    buried_sasa: float | None,
) -> dict[str, float]:
    """Add per-heavy-atom / per-contact / per-buried-SASA energies.

    A nonpositive or missing denominator gives NaN, so a divide-by-zero can
    never enter the design matrix as a large finite number.
    """
    out: dict[str, float] = {}
    denoms = {
        "per_heavy_atom": n_heavy_atoms,
        "per_contact": n_contacts,
        "per_buried_sasa": buried_sasa,
    }
    for col in ENERGY_COMPONENTS:
        key = f"en_{col}_mean"
        if key not in feats or not np.isfinite(feats.get(key, np.nan)):
            continue
        for suffix, denom in denoms.items():
            if denom is None or not np.isfinite(denom) or denom <= 0:
                out[f"en_{col}_{suffix}"] = np.nan
            else:
                out[f"en_{col}_{suffix}"] = float(feats[key] / denom)
    return out


def aggregate_replica_energies(per_replica: Sequence[dict[str, float]]) -> dict[str, float]:
    """Mean across replicas plus the between-replica spread."""
    if not per_replica:
        return {}
    keys = sorted({k for d in per_replica for k in d})
    out: dict[str, float] = {}
    for k in keys:
        vals = np.asarray([d.get(k, np.nan) for d in per_replica], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            out[k] = np.nan
            continue
        out[k] = float(np.mean(vals))
        out[f"{k}__between_replica_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else np.nan
    out["en_n_replicas"] = float(len(per_replica))
    return out


def shuffle_energy_control(
    energy_frame: pd.DataFrame, train_system_ids: Sequence[str], seed: int
) -> pd.DataFrame:
    """Permute energy feature rows among TRAIN systems only.

    This is the negative control required by AGENTS.md section 8: if a model's
    energy contribution survives this shuffle, the contribution was not coming
    from the energies.
    """
    rng = np.random.default_rng(seed)
    out = energy_frame.copy()
    mask = out["system_id"].isin(set(map(str, train_system_ids))).to_numpy()
    idx = np.where(mask)[0]
    if idx.size < 2:
        return out
    perm = rng.permutation(idx)
    energy_cols = [c for c in out.columns if c.startswith("en_")]
    out.loc[out.index[idx], energy_cols] = out.iloc[perm][energy_cols].to_numpy()
    return out
