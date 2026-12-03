"""Join audit: what may be paired with what, and why a pairing was refused.

The rule being audited (AGENTS.md section 4): frame-level quantities may be
paired only when source, system, trajectory, replica, frame and atom mapping all
agree. In this schema that is exactly "the same frame_uid", so the audit's job
is to prove that every frame-level energy row points at a frame that exists, and
to record every case where two sources describe the same PDB ID -- which is two
different ensembles, never one.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from . import schema


def audit_joins(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    systems = tables["systems"]
    trajs = tables.get("trajectories", schema.empty_table("trajectories"))
    frames = tables.get("frames", schema.empty_table("frames"))
    energies = tables.get("frame_energies", schema.empty_table("frame_energies"))

    rows: list[dict[str, Any]] = []
    known_frames = set(frames["frame_uid"].astype(str)) if len(frames) else set()

    # 1. frame-level energies must point at frames that exist
    frame_level = energies[energies["level"].astype(str) == "frame"] if len(energies) else energies
    for sid, sub in (frame_level.groupby(frame_level["system_id"].astype(str)) if len(frame_level) else []):
        uids = set(sub["frame_uid"].astype(str))
        matched = uids & known_frames
        missing = uids - known_frames
        rows.append(
            {
                "system_id": sid,
                "left_source": str(sub["source"].iloc[0]),
                "right_source": str(sub["source"].iloc[0]),
                "relation": "frame_energy_to_frame",
                "status": "ok" if not missing else "rejected",
                "reason": (
                    "every frame_uid resolves to a frame"
                    if not missing
                    else f"{len(missing)} frame_uid(s) absent from the frames table; "
                    "index- or time-based fallback is forbidden"
                ),
                "n_left": len(uids),
                "n_right": len(known_frames),
                "n_joined": len(matched),
            }
        )

    # 2. replica/system-level energies are stored at their own level, not broadcast
    mean_level = energies[energies["level"].astype(str) != "frame"] if len(energies) else energies
    for sid, sub in (mean_level.groupby(mean_level["system_id"].astype(str)) if len(mean_level) else []):
        n_frames_sys = int((frames["system_id"].astype(str) == sid).sum()) if len(frames) else 0
        rows.append(
            {
                "system_id": sid,
                "left_source": str(sub["source"].iloc[0]),
                "right_source": str(sub["source"].iloc[0]),
                "relation": "mean_energy_to_frame",
                "status": "not_joined_by_design",
                "reason": (
                    "component means are kept at replica/system level; broadcasting them "
                    "onto frames would fabricate per-frame values and a variance"
                ),
                "n_left": int(len(sub)),
                "n_right": n_frames_sys,
                "n_joined": 0,
            }
        )

    # 3. the same PDB ID described by two sources: two ensembles, never one
    if len(trajs):
        key = systems[["system_id", "pdb_id"]].copy()
        key["system_id"] = key["system_id"].astype(str)
        merged = trajs.merge(key, on="system_id", how="left")
        for pdb_id, sub in merged.dropna(subset=["pdb_id"]).groupby(merged["pdb_id"].astype(str)):
            sources = sorted(set(sub["source"].astype(str)))
            if len(sources) > 1:
                for i in range(len(sources)):
                    for j in range(i + 1, len(sources)):
                        rows.append(
                            {
                                "system_id": f"pdb:{pdb_id}",
                                "left_source": sources[i],
                                "right_source": sources[j],
                                "relation": "cross_source_trajectory",
                                "status": "not_joined_by_design",
                                "reason": (
                                    "different simulation protocols produce different ensembles; "
                                    "their frames share no frame_uid and are summarised separately"
                                ),
                                "n_left": int((sub["source"] == sources[i]).sum()),
                                "n_right": int((sub["source"] == sources[j]).sum()),
                                "n_joined": 0,
                            }
                        )

    # 4. topology agreement between a trajectory and its system
    if len(trajs):
        topo = dict(zip(systems["system_id"].astype(str), systems["topology_sha256"].astype(str)))
        for row in trajs.itertuples(index=False):
            sid = str(row.system_id)
            t_sys = topo.get(sid)
            t_traj = str(row.topology_sha256) if row.topology_sha256 is not None else None
            if t_sys and t_traj and t_sys not in ("None", "<NA>") and t_traj not in ("None", "<NA>"):
                agree = t_sys == t_traj
                rows.append(
                    {
                        "system_id": sid,
                        "left_source": str(row.source),
                        "right_source": str(systems.loc[systems["system_id"].astype(str) == sid, "source"].iloc[0]),
                        "relation": "trajectory_to_system_topology",
                        "status": "ok" if agree else "rejected",
                        "reason": (
                            "topology hash matches"
                            if agree
                            else "topology hash differs: atom order or composition is not the same, "
                            "so per-atom features cannot be mapped between them"
                        ),
                        "n_left": int(row.n_frames) if row.n_frames is not None else None,
                        "n_right": None,
                        "n_joined": int(row.n_frames) if agree and row.n_frames is not None else 0,
                    }
                )

    table = schema.conform(
        pd.DataFrame(rows) if rows else schema.empty_table("join_audit"), "join_audit"
    )
    summary = {
        "n_audit_rows": int(len(table)),
        "status_counts": table["status"].value_counts().to_dict() if len(table) else {},
        "n_rejected": int((table["status"] == "rejected").sum()) if len(table) else 0,
        "n_systems_with_trajectories": int(trajs["system_id"].nunique()) if len(trajs) else 0,
        "n_systems_with_frame_energies": int(frame_level["system_id"].nunique()) if len(frame_level) else 0,
        "n_systems_with_mean_only_energies": int(mean_level["system_id"].nunique()) if len(mean_level) else 0,
    }
    return {"table": table, "summary": summary}
