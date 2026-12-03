"""Structure-energy fusion features (AGENTS.md section 6.4).

Correlations between a per-frame structural series and a per-frame energy
series, computed **only** when both series come from the same frames of the
same replica. Enforcement is by frame_uid, not by position: concatenating two
series of equal length is exactly the mistake this module exists to prevent.

These are descriptors. A contact-count/vdW correlation near -1 is mechanically
expected and is not a discovery.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

#: (structural series name, energy component) pairs worth correlating
FUSION_PAIRS: tuple[tuple[str, str], ...] = (
    ("ligand_pose_rmsd", "total_score"),
    ("n_contacts", "e_vdw"),
    ("n_hbonds", "e_elec"),
    ("buried_sasa", "g_nonpolar"),
    ("min_interface_distance", "e_vdw"),
)

MIN_FRAMES_FOR_CORRELATION = 5


class FusionAlignmentError(ValueError):
    pass


def correlate_aligned(
    structural: Mapping[str, np.ndarray],
    frame_uids_structural: Sequence[str],
    energy_rows: pd.DataFrame,
    *,
    pairs: Sequence[tuple[str, str]] = FUSION_PAIRS,
    min_frames: int = MIN_FRAMES_FOR_CORRELATION,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Correlate structural and energy series for one replica.

    ``energy_rows`` must be frame-level rows with a frame_uid. The two series
    are matched on frame_uid and nothing else; frames present in only one of
    them are dropped and counted.
    """
    meta: dict[str, Any] = {"status": "ok", "n_matched_frames": 0, "skipped": []}
    if energy_rows.empty:
        meta["status"] = "no_energy_rows"
        return {}, meta
    if (energy_rows["level"].astype(str) != "frame").any():
        meta["status"] = "energy_not_frame_level"
        return {}, meta
    if energy_rows["frame_uid"].isna().any():
        raise FusionAlignmentError("frame-level energy rows without a frame_uid cannot be correlated")

    s_index = {str(u): i for i, u in enumerate(frame_uids_structural)}
    e_uids = energy_rows["frame_uid"].astype(str).tolist()
    common = [u for u in e_uids if u in s_index]
    if len(common) < min_frames:
        meta["status"] = f"too_few_matched_frames:{len(common)}"
        meta["n_matched_frames"] = len(common)
        return {}, meta
    meta["n_matched_frames"] = len(common)

    s_pos = np.asarray([s_index[u] for u in common], dtype=int)
    e_pos = np.asarray([e_uids.index(u) for u in common], dtype=int)

    out: dict[str, float] = {}
    for struct_name, energy_name in pairs:
        s_series = structural.get(struct_name)
        if s_series is None or energy_name not in energy_rows.columns:
            meta["skipped"].append(f"{struct_name}~{energy_name}:absent")
            continue
        x = np.asarray(s_series, dtype=float)[s_pos]
        y = energy_rows[energy_name].astype(float).to_numpy()[e_pos]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < min_frames:
            meta["skipped"].append(f"{struct_name}~{energy_name}:too_few_finite")
            continue
        xs, ys = x[ok], y[ok]
        if np.std(xs) == 0 or np.std(ys) == 0:
            # a constant series has no correlation; missing, not zero
            out[f"fus_pearson_{struct_name}__{energy_name}"] = np.nan
            out[f"fus_spearman_{struct_name}__{energy_name}"] = np.nan
            meta["skipped"].append(f"{struct_name}~{energy_name}:constant_series")
            continue
        out[f"fus_pearson_{struct_name}__{energy_name}"] = float(np.corrcoef(xs, ys)[0, 1])
        out[f"fus_spearman_{struct_name}__{energy_name}"] = float(
            stats.spearmanr(xs, ys).statistic
        )
    out["fus_n_matched_frames"] = float(len(common))
    return out, meta


def aggregate_fusion(per_replica: Sequence[dict[str, float]]) -> dict[str, float]:
    """Within-replica correlations summarised across replicas."""
    if not per_replica:
        return {}
    keys = sorted({k for d in per_replica for k in d})
    out: dict[str, float] = {}
    for k in keys:
        vals = np.asarray([d.get(k, np.nan) for d in per_replica], dtype=float)
        vals = vals[np.isfinite(vals)]
        out[k] = float(np.mean(vals)) if vals.size else np.nan
        if vals.size > 1:
            out[f"{k}__between_replica_std"] = float(np.std(vals, ddof=1))
    return out
