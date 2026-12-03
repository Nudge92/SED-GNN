"""Featurisation orchestrator: per-system, resumable, cached.

Per system the pipeline computes, in this order:

ligand descriptors + ECFP4  ->  static structure scalars  ->  optional graph NPZ
  ->  per-replica MD summaries (streamed, one frame at a time)
  ->  per-replica energy features (frame-aligned by frame_uid only)
  ->  structure-energy fusion correlations (same frames only)
  ->  replica aggregation to system level

Each system's result is cached under ``artifacts/features/cache`` keyed by a
hash of its inputs (file sizes and mtimes, plus the feature config), so a rerun
recomputes nothing and an interrupted run resumes. Failures are recorded per
system in ``errors.jsonl`` and do not abort the run.
"""

from __future__ import annotations

import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from ..common.hashing import sha256_obj
from ..common.io import append_jsonl, ensure_dir, read_json, safe_name, write_json, write_npz, write_parquet
from ..common.runctx import get_logger
from . import energy as energy_mod
from . import fusion as fusion_mod
from . import ligand as ligand_mod
from . import protein as protein_mod
from . import static as static_mod
from .md import MdConfig, ReplicaSummary, Topology, aggregate_replicas, summarize_replica

log = get_logger("sedgnn.featurize")

MODALITY_PREFIX = {
    "lig_": "ligand",
    "st_": "static",
    "md_": "md",
    "en_": "energy",
    "fus_": "fusion",
    "prot_": "protein",
}


@dataclass
class FeatureConfig:
    md: MdConfig = field(default_factory=MdConfig)
    contact_cutoffs: tuple[float, ...] = (4.0, 4.5, 5.0)
    pocket_cutoff: float = 8.0
    compute_sasa: bool = True
    ecfp_bits: int = 2048
    write_graphs: bool = True
    write_md_pairs: bool = False
    graph_spatial_cutoff: float = 6.0
    graph_max_neighbors: int = 24
    graph_rbf_centers: int = 16

    def key(self) -> dict[str, Any]:
        d = asdict(self)
        d["md"] = asdict(self.md)
        return d


def _file_stamp(path: str | Path | None) -> Any:
    if path is None:
        return None
    p = Path(str(path))
    if not p.exists():
        return {"path": str(p), "exists": False}
    st = p.stat()
    return {"path": str(p), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _energy_stamp(energies: pd.DataFrame, system_id: str) -> Any:
    """Fingerprint of this system's energy rows, for the feature cache key.

    The cache key covered structures, trajectory files and the config but NOT
    the energy table. Attaching AI3 energies to an already-featurised dataset
    therefore returned the old, energy-free rows from cache with nothing
    failing. Counting the rows and summing the totals is enough to notice that
    energies appeared, changed or vanished.
    """
    if energies is None or not len(energies):
        return {"n": 0}
    sel = energies[energies["system_id"] == system_id]
    if not len(sel):
        return {"n": 0}
    total = pd.to_numeric(sel["total_score"], errors="coerce").to_numpy(dtype=float)
    return {
        "n": int(len(sel)),
        "levels": sorted(set(sel["level"].astype(str))),
        "trajs": sorted(set(sel["traj_id"].astype(str))),
        "sum": round(float(np.nansum(total)), 6),
    }


def _input_hash(
    system_row: pd.Series,
    traj_paths: Sequence[Any],
    cfg: FeatureConfig,
    energy_stamp: Any = None,
) -> str:
    return sha256_obj(
        {
            "system": {
                k: (None if pd.isna(v) else str(v))
                for k, v in system_row.items()
                if k
                in (
                    "system_id",
                    "source",
                    "source_version",
                    "ligand_smiles",
                    "topology_sha256",
                    "structure_pocket_path",
                    "structure_ligand_path",
                )
            },
            "pocket": _file_stamp(system_row.get("structure_pocket_path")),
            "ligand": _file_stamp(system_row.get("structure_ligand_path")),
            "trajectories": [_file_stamp(p) for p in traj_paths],
            "config": cfg.key(),
            "energies": energy_stamp,
            "code_version": 4,
        }
    )


def featurize_system(
    system_row: pd.Series,
    adapter: Any,
    tables: dict[str, pd.DataFrame],
    cfg: FeatureConfig,
    out_dir: Path,
) -> dict[str, Any]:
    """Compute every feature block for one system. Returns a flat dict."""
    sid = str(system_row["system_id"])
    t0 = time.time()
    row: dict[str, Any] = {"system_id": sid, "source": str(system_row["source"])}
    meta: dict[str, Any] = {"notes": [], "blocks": {}}

    # ---- ligand ----
    desc, fp = ligand_mod.ligand_feature_row(str(system_row["ligand_smiles"]), cfg.ecfp_bits)
    row.update(desc)
    row["has_ligand"] = True
    meta["blocks"]["ligand"] = "ok"

    # ---- protein sequence composition ----
    side = tables.get("systems_side")
    sequence = None
    if side is not None and len(side) and "sequence" in side.columns:
        hit = side.loc[side["system_id"].astype(str) == sid, "sequence"]
        if len(hit):
            sequence = str(hit.iloc[0])
    if sequence:
        row.update(protein_mod.sequence_features(sequence))
        row["has_protein_sequence"] = True
        meta["blocks"]["protein"] = {"length": len(sequence)}
    else:
        row["has_protein_sequence"] = False
        meta["blocks"]["protein"] = "absent"
        meta["notes"].append("protein_sequence_absent")

    # ---- static ----
    topo: Topology = adapter.load_topology(system_row)
    st_feats, st_meta = static_mod.static_features(
        topo,
        contact_cutoffs=cfg.contact_cutoffs,
        pocket_cutoff=cfg.pocket_cutoff,
        compute_sasa=cfg.compute_sasa,
    )
    row.update(st_feats)
    row["has_static"] = True
    meta["blocks"]["static"] = st_meta
    meta["notes"].extend(st_meta.get("notes", []))

    if cfg.write_graphs:
        graph = static_mod.build_graph(
            topo,
            spatial_cutoff=cfg.graph_spatial_cutoff,
            max_neighbors=cfg.graph_max_neighbors,
            rbf_centers=cfg.graph_rbf_centers,
            pocket_cutoff=cfg.pocket_cutoff,
        )
        gpath = ensure_dir(out_dir / "graphs") / f"{safe_name(sid)}.npz"
        write_npz(
            gpath,
            node_features=graph.node_features,
            node_role=graph.node_role,
            node_atom_index=graph.node_atom_index,
            node_mask=graph.node_mask,
            edge_index=graph.edge_index,
            edge_features=graph.edge_features,
            edge_is_covalent=graph.edge_is_covalent,
            edge_is_interface=graph.edge_is_interface,
        )
        meta["blocks"]["graph"] = {**graph.sizes(), **graph.meta}
        row["graph_path"] = str(gpath.relative_to(out_dir))
        row["graph_n_nodes"] = float(graph.sizes()["n_nodes"])
        row["graph_n_edges"] = float(graph.sizes()["n_edges"])

    # ---- MD ----
    trajs = tables.get("trajectories", pd.DataFrame())
    frames = tables.get("frames", pd.DataFrame())
    energies = tables.get("frame_energies", pd.DataFrame())
    my_trajs = trajs[trajs["system_id"] == sid] if len(trajs) else trajs

    replica_summaries: list[ReplicaSummary] = []
    replica_energy_feats: list[dict[str, float]] = []
    replica_fusion_feats: list[dict[str, float]] = []
    energy_meta: list[dict[str, Any]] = []
    fusion_meta: list[dict[str, Any]] = []
    aligned_uids: dict[str, list[str]] = {}

    if len(my_trajs):
        for traj_id, replica_id, reader in adapter.trajectory_readers(sid, my_trajs):
            # MD 계는 정적 구조와 원자 집합이 다를 수 있다(AI3 는 AMBER 로 준비돼
            # 수소가 전부 있고 순서도 다르다). 어댑터가 궤적별 topology 를 주면 그걸 쓴다.
            md_topo = getattr(adapter, "topology_for_trajectory", None)
            topo_md = md_topo(sid, traj_id, topo) if md_topo is not None else topo
            summary = summarize_replica(
                reader,
                topo_md,
                traj_id=traj_id,
                replica_id=replica_id,
                system_id=sid,
                source=str(system_row["source"]),
                cfg=cfg.md,
            )
            replica_summaries.append(summary)

            # frame_uids of exactly the frames the MD features used
            used_uids: list[str] = []
            if len(frames):
                fsel = frames[(frames["traj_id"] == traj_id)]
                by_index = dict(zip(fsel["frame_index"].astype(int), fsel["frame_uid"].astype(str)))
                used_uids = [by_index[i] for i in summary.frame_indices if i in by_index]

            # ★ 이 궤적이 실제로 쓴 frame_uid 를 기록해 둔다. 에너지 요약은 아래에서
            #   **모든 복제본에 대해** 한 번에 한다 — 여기서 하면 궤적이 있는 복제본
            #   하나만 쓰게 되어, 에너지 5개 복제본이 1개로 줄어든다(구조는 1개뿐이지만
            #   에너지는 5개를 다 갖고 있다).
            aligned_uids[str(traj_id)] = used_uids

            e_rows = (
                energies[energies["traj_id"] == traj_id] if len(energies) else pd.DataFrame()
            )
            if len(e_rows):
                level = sorted(set(e_rows["level"].astype(str)))
                if level == ["frame"]:
                    structural = {
                        "ligand_pose_rmsd": summary.per_frame["ligand_pose_rmsd"],
                        "n_contacts": summary.per_frame.get(
                            f"n_contacts_{cfg.md.contact_cutoffs[1]}",
                            summary.per_frame.get(f"n_contacts_{cfg.md.contact_cutoffs[0]}"),
                        ),
                        "n_hbonds": summary.per_frame["n_hbonds"],
                        "min_interface_distance": summary.per_frame["min_interface_distance"],
                    }
                    f_feats, f_meta = fusion_mod.correlate_aligned(
                        structural,
                        used_uids,
                        e_rows[e_rows["level"] == "frame"].sort_values("frame_index"),
                    )
                    if f_feats:
                        replica_fusion_feats.append(f_feats)
                    fusion_meta.append({"traj_id": traj_id, **f_meta})

            if cfg.write_md_pairs:
                ppath = ensure_dir(out_dir / "md_pairs") / f"{safe_name(traj_id)}.npz"
                write_npz(ppath, **{k: np.asarray(v) for k, v in summary.pair_table.items()})

    if replica_summaries:
        row.update(aggregate_replicas(replica_summaries))
        row["has_md"] = True
        meta["blocks"]["md"] = {
            "n_replicas": len(replica_summaries),
            "notes": sorted({n for s in replica_summaries for n in s.notes}),
            "frames_used": {s.replica_id: s.n_frames_used for s in replica_summaries},
        }
    else:
        row["has_md"] = False
        meta["blocks"]["md"] = "absent"

    # ---- energies without trajectories ----
    # AI3/PLAS ships the MM-PBSA component series separately from the coordinate
    # archives, so a system can have real per-frame energies and no trajectory at
    # all. The energy block used to live inside the trajectory loop, which
    # silently dropped every one of those rows: with 7,278 energy-bearing systems
    # and zero trajectories the whole energy axis would have come out empty, and
    # the E4 experiment would have been a copy of E2 without anything failing.
    # Here the series are summarised on their own and `aligned_to_md_frames`
    # stays False, because there are no MD frames to align to.
    #
    # ★ 궤적이 있든 없든 **모든 복제본의 에너지**를 요약한다. 궤적이 있는 복제본은
    #   그 궤적이 실제로 쓴 frame_uid 로 정렬하고(aligned_to_md_frames=True),
    #   나머지는 정렬을 주장하지 않는다. 우리는 복제본 1개의 구조와 5개의 에너지를
    #   갖고 있으므로 이 비대칭을 그대로 반영한다.
    if len(energies):
        my_e = energies[energies["system_id"] == sid]
        for traj_id, e_rows in my_e.groupby("traj_id", sort=True):
            uids = aligned_uids.get(str(traj_id))
            level = sorted(set(e_rows["level"].astype(str)))
            e_feats, e_meta = energy_mod.replica_energy_features(
                e_rows, frame_uids_in_use=uids if (uids and level == ["frame"]) else None
            )
            replica_energy_feats.append(e_feats)
            energy_meta.append(
                {"traj_id": str(traj_id), "has_trajectory": bool(uids), **e_meta}
            )

    if replica_energy_feats:
        agg = energy_mod.aggregate_replica_energies(replica_energy_feats)
        row.update(agg)
        row.update(
            energy_mod.normalize_by_size(
                agg,
                n_heavy_atoms=row.get("lig_n_heavy_atoms"),
                n_contacts=row.get(f"md_n_contacts_{cfg.contact_cutoffs[1]}_mean"),
                buried_sasa=row.get("md_buried_sasa_mean", row.get("st_buried_sasa")),
            )
        )
        row["has_energy"] = True
        row["energy_level_frame"] = float(
            all(m.get("level") == "frame" for m in energy_meta)
        )
        meta["blocks"]["energy"] = energy_meta
    else:
        row["has_energy"] = False
        meta["blocks"]["energy"] = "absent"

    if replica_fusion_feats:
        row.update(fusion_mod.aggregate_fusion(replica_fusion_feats))
        row["has_fusion"] = True
    else:
        row["has_fusion"] = False
    meta["blocks"]["fusion"] = fusion_meta or "absent"

    row["featurize_seconds"] = float(time.time() - t0)
    return {"row": row, "fingerprint": fp, "meta": meta}


def featurize(
    tables: dict[str, pd.DataFrame],
    adapter: Any,
    out_dir: str | Path,
    cfg: FeatureConfig | None = None,
    system_ids: Iterable[str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Featurise every system, caching per system. Returns a summary dict."""
    cfg = cfg or FeatureConfig()
    out = ensure_dir(out_dir)
    cache_dir = ensure_dir(out / "cache")
    errors_path = out / "errors.jsonl"

    systems = tables["systems"]
    if system_ids is not None:
        keep = set(map(str, system_ids))
        systems = systems[systems["system_id"].isin(keep)]
    trajs = tables.get("trajectories", pd.DataFrame())

    # ★ 캐시 파일명은 safe_name(system_id) 이고 safe_name 은 단사가 아니다
    #   ('A&B' 와 'A B' 가 둘 다 'A_B' 가 된다). 충돌하면 한 시스템의 캐시가
    #   다른 시스템의 것을 조용히 덮어쓴다 — 오류도 로그도 남지 않는다.
    #   PDBbind v2020 18,308개에서는 충돌 0건이지만 그건 이 데이터의 성질일 뿐이다.
    _names = [safe_name(str(s)) for s in systems["system_id"]]
    if len(set(_names)) != len(_names):
        import collections

        dup = [n for n, c in collections.Counter(_names).items() if c > 1]
        raise ValueError(
            f"캐시 파일명이 충돌한다({len(dup)}건, 예: {dup[:3]}). "
            "system_id 가 다른데 safe_name 이 같으면 캐시가 서로를 덮어쓴다"
        )

    rows: list[dict[str, Any]] = []
    fps: list[np.ndarray] = []
    fp_ids: list[str] = []
    metas: dict[str, Any] = {}
    n_cached = 0
    n_failed = 0

    for _, system_row in systems.iterrows():
        sid = str(system_row["system_id"])
        traj_paths = (
            trajs[trajs["system_id"] == sid]["path"].tolist() if len(trajs) else []
        )
        ihash = _input_hash(
            system_row, traj_paths, cfg, _energy_stamp(tables.get("frame_energies"), sid)
        )
        cache_file = cache_dir / f"{safe_name(sid)}.json"
        fp_file = cache_dir / f"{safe_name(sid)}_ecfp.npz"
        if cache_file.exists() and fp_file.exists() and not force:
            try:
                cached = read_json(cache_file)
                if cached.get("input_hash") == ihash:
                    rows.append(cached["row"])
                    metas[sid] = cached["meta"]
                    from ..common.io import read_npz

                    fps.append(read_npz(fp_file)["bits"])
                    fp_ids.append(sid)
                    n_cached += 1
                    continue
            except Exception:
                pass  # a corrupt cache entry is recomputed, never trusted

        try:
            result = featurize_system(system_row, adapter, tables, cfg, out)
        except Exception as exc:  # per-system failure must not abort the run
            n_failed += 1
            append_jsonl(
                {
                    "system_id": sid,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=6),
                },
                errors_path,
            )
            log.warning("featurize failed for %s: %s", sid, exc)
            continue

        write_json({"input_hash": ihash, "row": result["row"], "meta": result["meta"]}, cache_file)
        write_npz(fp_file, bits=result["fingerprint"])
        rows.append(result["row"])
        metas[sid] = result["meta"]
        fps.append(result["fingerprint"])
        fp_ids.append(sid)

    if not rows:
        raise RuntimeError("featurize produced no rows; see errors.jsonl")

    frame = pd.DataFrame(rows).set_index("system_id").sort_index()
    for col in (
        "has_ligand",
        "has_static",
        "has_md",
        "has_energy",
        "has_fusion",
        "has_protein_sequence",
    ):
        if col in frame.columns:
            frame[col] = frame[col].fillna(False).astype(bool)
    write_parquet(frame.reset_index(), out / "features.parquet")
    order = {s: i for i, s in enumerate(fp_ids)}
    fp_matrix = np.vstack([fps[order[s]] for s in frame.index if s in order])
    write_npz(
        out / "ecfp4.npz",
        system_id=np.asarray([s for s in frame.index if s in order], dtype=object).astype("U"),
        bits=fp_matrix,
    )
    write_json(metas, out / "featurize_meta.json")

    coverage = {
        "n_systems": int(len(frame)),
        "n_cached_reused": n_cached,
        "n_failed": n_failed,
        "modality_counts": {
            col: int(frame[col].sum()) for col in frame.columns if col.startswith("has_")
        },
        "n_feature_columns": int(frame.shape[1]),
        "wall_seconds_total": float(frame.get("featurize_seconds", pd.Series(dtype=float)).sum()),
    }
    write_json(coverage, out / "coverage.json")
    write_json(build_feature_registry(frame), out / "feature_registry.json")
    return coverage


DEFINITIONS: dict[str, dict[str, str]] = {
    "protein": {
        "units": "fraction, residues, Kyte-Doolittle units",
        "definition": "amino-acid composition and length of the full protein chain(s)",
        "measured": "no (computed from a measured sequence)",
    },
    "ligand": {
        "units": "mixed (count, Da, logP, A^2)",
        "definition": "RDKit descriptors and ECFP4 bits from the canonical ligand SMILES",
        "measured": "no (computed)",
    },
    "static": {
        "units": "A, A^2, counts",
        "definition": "orientation-invariant scalars of the single reference structure",
        "measured": "no (derived from a measured structure)",
    },
    "md": {
        "units": "A, A^2, counts, occupancy in [0,1]",
        "definition": "per-replica trajectory summaries, averaged over replicas; "
        "occupancy is the fraction of used frames satisfying the criterion",
        "measured": "no (computed from a simulated ensemble)",
    },
    "energy": {
        "units": "kcal/mol (and kcal/mol per heavy atom / contact / A^2)",
        "definition": "statistics of computed interaction-energy components; "
        "a replica-mean-only source yields the mean and nothing else",
        "measured": "no (computed proxy, not an experimental free energy)",
    },
    "fusion": {
        "units": "dimensionless correlation",
        "definition": "within-replica Pearson/Spearman between a structural and an "
        "energy series on identical frames, matched by frame_uid",
        "measured": "no (descriptor; may be mechanically redundant)",
    },
}


def build_feature_registry(frame: pd.DataFrame) -> dict[str, Any]:
    cols: dict[str, Any] = {}
    for col in frame.columns:
        modality = "meta"
        for prefix, mod in MODALITY_PREFIX.items():
            if col.startswith(prefix):
                modality = mod
                break
        if col.startswith("has_") or col in ("source", "graph_path"):
            modality = "mask" if col.startswith("has_") else "meta"
        entry = {
            "modality": modality,
            "dtype": str(frame[col].dtype),
            "n_missing": int(frame[col].isna().sum()) if frame[col].dtype.kind in "fcib" else 0,
            "is_between_replica_spread": col.endswith("__between_replica_std"),
        }
        entry.update(DEFINITIONS.get(modality, {}))
        cols[col] = entry
    return {
        "n_columns": len(cols),
        "modalities": sorted({v["modality"] for v in cols.values()}),
        "columns": cols,
        "notes": [
            "A missing value is missing, not zero. Models use native missing support "
            "or train-fitted imputation plus an explicit mask.",
            "Coordinates never enter the tabular matrix; only invariant scalars do.",
        ],
    }
