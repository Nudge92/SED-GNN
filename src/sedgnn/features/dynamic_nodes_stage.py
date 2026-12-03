"""동적 노드 블록을 전 시스템에 대해 만들어 캐시한다.

featurize 와 분리한 이유: featurize 는 2시간 22분이 걸리고 이미 끝났다. 동적
노드 블록은 그 산출물(쌍표 + 정적 그래프)에서만 만들어지므로 다시 돌릴 필요가
없다. 실측 0.13초/시스템이라 2,580개가 6분이다.

산출물: ``<features>/dynamic_nodes/<system>.npz`` (values, mask, columns)
       ``<features>/dynamic_nodes_report.json``
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..common.io import ensure_dir, read_npz, safe_name, write_json, write_npz
from ..common.runctx import get_logger
from .dynamic_graph import pair_table_paths_for
from .dynamic_nodes import DYNAMIC_NODE_COLUMNS, ligand_dynamic_nodes
from .ligand_atom_map import match_heavy_ligand, self_match_control

log = get_logger("sedgnn.dynamic-nodes")


def build_dynamic_nodes(
    tables: dict[str, pd.DataFrame],
    adapter: Any,
    features_dir: str | Path,
    *,
    force: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    feat = Path(features_dir)
    out_dir = ensure_dir(feat / "dynamic_nodes")
    graphs = feat / "graphs"
    md_pairs = feat / "md_pairs"

    traj = tables.get("trajectories")
    if traj is None or not len(traj):
        raise RuntimeError("궤적 표가 비었다. attach-trajectories 를 먼저 돌려야 한다")

    systems = tables["systems"].set_index("system_id")
    side = tables.get("systems_side")
    side = side.set_index("system_id") if side is not None and len(side) else None

    t0 = time.time()
    rows: list[dict[str, Any]] = []
    control: dict[str, Any] | None = None
    groups = list(traj.groupby("system_id", sort=True))
    if limit:
        groups = groups[:limit]

    for n, (sid, grp) in enumerate(groups, 1):
        rec: dict[str, Any] = {"system_id": sid, "status": "", "n_replicas": int(len(grp))}
        gpath = graphs / f"{safe_name(sid)}.npz"
        opath = out_dir / f"{safe_name(sid)}.npz"
        if not gpath.exists():
            rec["status"] = "no_static_graph"
            rows.append(rec)
            continue
        if opath.exists() and not force and opath.stat().st_mtime >= gpath.stat().st_mtime:
            rec["status"] = "cached"
            rows.append(rec)
            continue
        try:
            srow = systems.loc[sid]
            merged = pd.concat(
                [pd.Series({"system_id": sid}), srow]
                + (
                    [side.loc[sid][[c for c in side.columns if c not in srow.index]]]
                    if side is not None and sid in side.index
                    else []
                )
            )
            ptopo = adapter.load_topology(merged)
            if control is None:
                control = self_match_control(ptopo)   # ★ 양성 대조. 실패하면 예외로 멈춘다
                log.info("양성 대조 통과: %s", control)
            atopo = adapter.topology_for_trajectory(sid, grp["traj_id"].iloc[0], None)
            if atopo is None:
                from ..data.ai3_traj import build_topology

                atopo, _atoms, _order = build_topology(grp["path"].iloc[0])
        except Exception as exc:                      # noqa: BLE001
            rec["status"] = f"load_failed: {type(exc).__name__}"
            rec["detail"] = str(exc)[:200]
            rows.append(rec)
            continue

        amap = match_heavy_ligand(ptopo, atopo)
        rec.update(amap.as_dict())
        mapping = (
            {int(a): int(p) for a, p in zip(amap.ai3_global, amap.pdbbind_global)}
            if amap.ok
            else {}
        )
        g = read_npz(gpath)
        values, mask, meta = ligand_dynamic_nodes(
            pair_table_paths_for(md_pairs, grp["traj_id"].astype(str).tolist()),
            ai3_to_pdbbind=mapping,
            node_atom_index=g["node_atom_index"],
            node_role=g["node_role"],
        )
        write_npz(
            opath,
            values=values.astype(np.float32),
            mask=mask,
            # ★ dtype=object 로 쓰면 allow_pickle=False 로는 다시 읽을 수 없다.
            #   읽는 쪽이 전체 키를 훑으므로 values/mask 만 쓰려 해도 터진다.
            columns=np.array(list(DYNAMIC_NODE_COLUMNS), dtype="U32"),
        )
        rec["node_status"] = meta["status"]
        for k in (
            "n_ligand_nodes",
            "n_ligand_nodes_mapped",
            "n_ligand_nodes_with_contact",
            "n_pair_rows",
            "n_pair_rows_unmapped",
        ):
            rec[k] = meta.get(k)
        rec["observed_fraction_ligand"] = float(
            mask[np.asarray(g["node_role"]).reshape(-1) == 1].mean()
        ) if meta["n_ligand_nodes"] else 0.0
        rows.append(rec)
        if n % 250 == 0:
            log.info("동적 노드 %d/%d (%.0f초)", n, len(groups), time.time() - t0)

    df = pd.DataFrame(rows)
    ok = df[df.get("status") == "ok"] if "status" in df else df.iloc[:0]
    summary: dict[str, Any] = {
        "n_systems": int(len(df)),
        "status_counts": df["status"].value_counts().to_dict() if len(df) else {},
        "n_columns": len(DYNAMIC_NODE_COLUMNS),
        "columns": list(DYNAMIC_NODE_COLUMNS),
        "positive_control": control,
        "wall_seconds": float(time.time() - t0),
    }
    if len(ok):
        summary.update(
            {
                "rmsd_internal_median": float(ok["rmsd_internal"].median()),
                "rmsd_internal_p90": float(ok["rmsd_internal"].quantile(0.9)),
                "rmsd_internal_max": float(ok["rmsd_internal"].max()),
                "n_unique_correspondence": int((ok["n_matches"] == 1).sum()),
                "n_ambiguous": int((ok["n_matches"] > 1).sum()),
                "n_ambiguous_physically_equivalent": int(
                    ok["ambiguity_physically_equivalent"].fillna(False).sum()
                ),
                "identity_order_count": int(ok["identity_order"].fillna(False).sum()),
                "observed_fraction_ligand_median": float(
                    ok["observed_fraction_ligand"].median()
                ),
                "n_pair_rows_unmapped_total": int(ok["n_pair_rows_unmapped"].sum()),
            }
        )
    summary["notes"] = [
        "리간드 중원자만 잇는다. 단백질 원자는 두 계의 색인이 달라 이을 수 없고, "
        "정적 그래프에 잔기 색인이 없어 잔기 수준 대응도 만들 수 없다.",
        "색인 순서가 그대로 맞는 경우는 거의 없다(identity_order_count). 색인으로 "
        "이으면 엉뚱한 원자에 붙는다.",
        "단백질 노드의 동적 블록은 전부 미관측이다. 0 이 아니라 '모른다'다.",
    ]
    df.to_csv(feat / "dynamic_nodes_audit.csv", index=False)
    write_json(summary, feat / "dynamic_nodes_report.json")
    return summary
