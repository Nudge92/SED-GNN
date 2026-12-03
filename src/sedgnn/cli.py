"""``python -m sedgnn <command> --config <file>``.

Every command opens a :class:`RunContext`, which seeds the RNGs and writes a
provenance manifest (config hash, git revision, package versions, hardware)
next to its outputs.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common.config import Config, load_config
from .common.io import ensure_dir, read_parquet, safe_name, write_json, write_parquet
from .common.runctx import RunContext, get_logger, hardware_info, package_versions

log = get_logger("sedgnn.cli")

TABLE_NAMES = ("systems", "affinity", "trajectories", "frames", "frame_energies")


# --------------------------------------------------------------------------- helpers
def _adapter_from_config(cfg: Config):
    from .data.adapters import get_adapter

    source = cfg.require("dataset.source")
    kwargs = dict(cfg.get("dataset.adapter_args", {}) or {})
    kwargs.setdefault("root", str(cfg.path("dataset.root")))
    return get_adapter(source, **kwargs)


def _processed_dir(cfg: Config) -> Path:
    return cfg.path("paths.processed", f"data/processed/{cfg.require('dataset.name')}")


def _features_dir(cfg: Config) -> Path:
    return cfg.path("paths.features", f"artifacts/features/{cfg.require('dataset.name')}")


def _splits_dir(cfg: Config) -> Path:
    return cfg.path("paths.splits", "artifacts/splits")


def _models_dir(cfg: Config) -> Path:
    return cfg.path("paths.models", f"artifacts/models/{cfg.require('dataset.name')}")


def _reports_dir(cfg: Config) -> Path:
    return cfg.path("paths.reports", f"artifacts/reports/{cfg.require('dataset.name')}")


def _load_tables(cfg: Config) -> dict[str, pd.DataFrame]:
    d = _processed_dir(cfg)
    tables: dict[str, pd.DataFrame] = {}
    for name in TABLE_NAMES:
        p = d / f"{name}.parquet"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing; run `prepare` first")
        tables[name] = read_parquet(p)
    side = d / "systems_side.parquet"
    if side.exists():
        tables["systems_side"] = read_parquet(side)
    return tables


def _feature_config(cfg: Config):
    from .features.md import MdConfig
    from .features.pipeline import FeatureConfig

    f = cfg.get("features", {}) or {}
    md = f.get("md", {}) or {}
    md_cfg = MdConfig(
        candidate_cutoff=float(md.get("candidate_cutoff", 6.0)),
        contact_cutoffs=tuple(float(x) for x in md.get("contact_cutoffs", (4.0, 4.5, 5.0))),
        hbond_max_da=float(md.get("hbond_max_da", 3.5)),
        hbond_min_angle=float(md.get("hbond_min_angle", 150.0)),
        max_candidate_pairs=int(md.get("max_candidate_pairs", 2000)),
        max_frames_per_replica=int(md.get("max_frames_per_replica", 32)),
        stride=int(md.get("stride", 1)),
        rbf_centers=int(md.get("rbf_centers", 8)),
        rbf_max=float(md.get("rbf_max", 8.0)),
        sasa_frames=int(md.get("sasa_frames", 4)),
        compute_sasa=bool(md.get("compute_sasa", True)),
        n_torsions=int(md.get("n_torsions", 4)),
    )
    return FeatureConfig(
        md=md_cfg,
        contact_cutoffs=tuple(float(x) for x in f.get("contact_cutoffs", (4.0, 4.5, 5.0))),
        pocket_cutoff=float(f.get("pocket_cutoff", 8.0)),
        compute_sasa=bool(f.get("compute_sasa", True)),
        ecfp_bits=int(f.get("ecfp_bits", 2048)),
        write_graphs=bool(f.get("write_graphs", True)),
        write_md_pairs=bool(f.get("write_md_pairs", False)),
        graph_spatial_cutoff=float(f.get("graph_spatial_cutoff", 6.0)),
        graph_max_neighbors=int(f.get("graph_max_neighbors", 24)),
        graph_rbf_centers=int(f.get("graph_rbf_centers", 16)),
    )


def _measured_blast_recall(cfg: Config) -> float | None:
    """Recall of the blast prefilter, read from the validation artifact.

    The number is not hard-coded here: ``scripts/validate_blast_prefilter.py``
    measures it against a complete all-pairs alignment and writes the JSON, and
    this reads it so the split report carries the measurement rather than a
    claim. No artifact means no number, and the clustering records that it is
    running an unmeasured prefilter.
    """
    override = (cfg.get("split", {}) or {}).get("blast_measured_recall")
    if override is not None:
        return float(override)
    path = _reports_dir(cfg).parent / "blast_prefilter_validation.json"
    try:
        value = json.loads(path.read_text()).get("recall")
        return float(value) if value is not None else None
    except Exception:
        return None


def _build_registry(cfg: Config, tables: dict[str, pd.DataFrame]):
    """Build the identity/similarity registry, reusing a cached alignment."""
    from .data.registry import build_registry

    from .data.protein_clusters import ProteinClusterConfig

    side = tables.get("systems_side")
    sequences: dict[str, Any] | None = None
    if side is not None and len(side):
        if "chain_sequences" in side.columns:
            sequences = {}
            for sid, raw in zip(side["system_id"].astype(str), side["chain_sequences"]):
                try:
                    sequences[sid] = json.loads(str(raw))
                except Exception:
                    sequences[sid] = {}
        elif "sequence" in side.columns:
            sequences = dict(zip(side["system_id"].astype(str), side["sequence"].astype(str)))
    s = cfg.get("split", {}) or {}
    pc = ProteinClusterConfig(
        identity_threshold=float(s.get("identity_threshold", 0.30)),
        coverage_threshold=float(s.get("coverage_threshold", 0.50)),
        mode=str(s.get("alignment_mode", "local")),
        prefilter_k=int(s.get("prefilter_k", 3)),
        prefilter_jaccard=s.get("prefilter_jaccard", None),
        prefilter_recall_floor=float(s.get("prefilter_recall_floor", 0.95)),
        calibration_pairs=int(s.get("calibration_pairs", 1500)),
        max_alignments=int(s.get("max_alignments", 3_000_000)),
        n_workers=int(s.get("n_workers", 0)),
        seed=int(cfg.get("run.seed", 0)),
        prefilter_backend=str(s.get("prefilter_backend", "kmer")),
        blast_evalue=float(s.get("blast_evalue", 1000.0)),
        blast_word_size=int(s.get("blast_word_size", 3)),
        blast_word_threshold=int(s.get("blast_word_threshold", 9)),
        blast_measured_recall=_measured_blast_recall(cfg),
        blast_recall_evidence=str(
            _splits_dir(cfg).parent / "reports" / "blast_prefilter_validation.json"
        ),
    )
    # The alignment is the expensive part and depends only on the sequences and
    # the alignment settings, not on the split scheme or the thresholds. Caching
    # it makes a second split (a different scheme, or reserving an external test
    # set) cost seconds instead of the ~55 minutes the 5,000-system run took.
    cache_path = _splits_dir(cfg) / f"{cfg.require('dataset.name')}_alignment_cache.parquet"
    return build_registry(
        tables["systems"],
        sequences=sequences,
        near_duplicate_tanimoto=float(s.get("near_duplicate_tanimoto", 0.80)),
        merge_near_duplicates=bool(s.get("merge_near_duplicates", False)),
        protein_config=pc,
        alignment_cache_path=cache_path,
    )


# --------------------------------------------------------------------------- commands
def cmd_inspect_data(cfg: Config, args: argparse.Namespace) -> int:
    ctx = RunContext.open("inspect-data", cfg, out_dir=_reports_dir(cfg))
    root = cfg.path("dataset.root")
    report: dict[str, Any] = {
        "dataset_name": cfg.require("dataset.name"),
        "source": cfg.require("dataset.source"),
        "root": str(root),
        "root_exists": root.exists(),
        "hardware": hardware_info(),
        "packages": package_versions(),
    }
    if root.exists():
        files = [p for p in root.rglob("*") if p.is_file()]
        total = sum(p.stat().st_size for p in files)
        by_ext: dict[str, dict[str, Any]] = {}
        for p in files:
            e = p.suffix.lower() or "<none>"
            slot = by_ext.setdefault(e, {"n": 0, "bytes": 0})
            slot["n"] += 1
            slot["bytes"] += p.stat().st_size
        report["n_files"] = len(files)
        report["total_bytes"] = total
        report["total_gib"] = round(total / 2**30, 3)
        report["by_extension"] = dict(sorted(by_ext.items(), key=lambda kv: -kv[1]["bytes"])[:15])
        report["sample_files"] = [str(p.relative_to(root)) for p in files[:10]]
    try:
        adapter = _adapter_from_config(cfg)
        tables = adapter.build_tables(limit=int(cfg.get("dataset.inspect_limit", 5)))
        report["adapter_sample"] = {
            k: {"rows": int(len(v)), "columns": list(v.columns)[:12]} for k, v in tables.items()
        }
        if len(tables["systems"]):
            report["first_system"] = json.loads(
                tables["systems"].head(1).to_json(orient="records")
            )[0]
    except Exception as exc:
        report["adapter_error"] = f"{type(exc).__name__}: {exc}"

    write_json(report, _reports_dir(cfg) / "inspect_data.json")
    print(json.dumps({k: v for k, v in report.items() if k != "packages"}, indent=2, default=str)[:4000])
    ctx.close(results={"report": str(_reports_dir(cfg) / "inspect_data.json")})
    return 0


def cmd_prepare(cfg: Config, args: argparse.Namespace) -> int:
    from .data import schema
    from .data.join import audit_joins

    ctx = RunContext.open("prepare", cfg, out_dir=_processed_dir(cfg))
    adapter = _adapter_from_config(cfg)
    limit = cfg.get("dataset.limit")
    limit = int(limit) if limit not in (None, "null", "") else None
    kwargs: dict[str, Any] = {"limit": limit}
    pdb_ids = cfg.get("dataset.pdb_ids")
    if pdb_ids:
        kwargs["pdb_ids"] = list(pdb_ids)
    tables = adapter.build_tables(**kwargs)

    out = _processed_dir(cfg)
    core = {k: tables[k] for k in TABLE_NAMES}
    schema.validate_all(core)
    for name, df in core.items():
        write_parquet(df, out / f"{name}.parquet")
    for extra in ("systems_side", "exclusions"):
        if extra in tables and len(tables[extra]):
            write_parquet(tables[extra], out / f"{extra}.parquet")

    audit = audit_joins(core)
    write_parquet(audit["table"], out / "join_audit.parquet")
    coverage = {
        "counts": {k: int(len(v)) for k, v in core.items()},
        "n_systems_with_md": int(core["trajectories"]["system_id"].nunique()),
        "n_systems_with_energy": int(core["frame_energies"]["system_id"].nunique()),
        "n_excluded": int(len(tables.get("exclusions", []))),
        "exclusion_reasons": (
            tables["exclusions"]["reason"].value_counts().to_dict()
            if "exclusions" in tables and len(tables["exclusions"])
            else {}
        ),
        "endpoints": json.loads(
            __import__("sedgnn.data.targets", fromlist=["x"])
            .endpoint_availability(core["affinity"])
            .to_json(orient="records")
        ),
        "join_audit": audit["summary"],
        "is_synthetic": bool(core["systems"]["is_synthetic"].any()),
    }
    write_json(coverage, out / "coverage.json")
    print(json.dumps(coverage, indent=2)[:3000])
    ctx.close(results=coverage)
    return 0


def cmd_attach_energies(cfg: Config, args: argparse.Namespace) -> int:
    """AI3/PLAS MM-PBSA 에너지를 이미 prepare 된 데이터셋에 붙인다.

    prepare 를 다시 돌리지 않는 이유: systems 테이블이 바뀌면 이미 동결된 split 이
    무효가 된다. 에너지는 systems 를 건드리지 않으므로 별도 명령으로 붙이고,
    join_audit 에 무엇이 붙고 무엇이 거부됐는지 남긴다.
    """
    from .data.ai3 import Ai3EnergyLoader

    ctx = RunContext.open("attach-energies", cfg, out_dir=_processed_dir(cfg))
    proc = _processed_dir(cfg)
    systems = read_parquet(proc / "systems.parquet")
    csv_dir = cfg.path("energy.ai3_csv_dir") if cfg.get("energy.ai3_csv_dir") else Path(
        str(args.csv_dir or "data/raw/ai3/BFE_data")
    )
    loader = Ai3EnergyLoader(csv_dir)
    energies, audit, stats = loader.build_energies(systems)
    checks = loader.self_check(energies)
    stats["self_check"] = checks

    # 스키마·참조 무결성 검사를 통과해야만 쓴다
    tables = {"systems": systems, "frame_energies": energies}
    from .data import schema as _schema

    _schema.validate_all(tables)

    write_parquet(energies, proc / "frame_energies.parquet")
    old_audit = proc / "join_audit.parquet"
    if old_audit.exists():
        prev = read_parquet(old_audit)
        audit = pd.concat([prev, audit], ignore_index=True)
    write_parquet(_schema.conform(audit, "join_audit"), old_audit)
    write_json(stats, proc / "ai3_energy_report.json")

    log.info(
        "AI3 에너지: 복합체 %s개 중 %s개 연결 (애매한 PDB %s개 거부) · 행 %s개 · level=frame",
        f"{stats['n_ai3_complexes']:,}", f"{stats['n_matched']:,}",
        stats["n_ambiguous_pdbs"], f"{stats['n_energy_rows']:,}",
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False, default=str)[:2000])
    ctx.close(results=stats)
    return 0


def cmd_attach_trajectories(cfg: Config, args: argparse.Namespace) -> int:
    """AI3/PLAS V2 궤적을 trajectories/frames 에 등록한다.

    ★ 에너지의 traj_id 와 **같은 문자열**을 쓴다(`ai3|<pdbid>|model0`). 그래야
    frame_uid 로 에너지와 MD 프레임이 묶인다. 이 대응은 추측이 아니라 측정됐다:
    `scripts/ai3_frame_alignment_pilot.py` 가 복제본 5x5 행렬(대각 -0.354 vs 비대각
    -0.013)과 프레임 지연(지연 0 에서만 -0.354)으로 입증했다.

    같은 복합체인지도 검증한다. 리간드 중원자 수·잔기 수가 PDBbind 와 어긋나면 그
    시스템의 궤적은 등록하지 않고 join_audit 에 거부로 남긴다.
    """
    from .data import schema as _schema
    from .data.ai3_traj import Ai3TrajectoryError, build_topology, verify_against_pdbbind

    ctx = RunContext.open("attach-trajectories", cfg, out_dir=_processed_dir(cfg))
    proc = _processed_dir(cfg)
    systems = read_parquet(proc / "systems.parquet")
    root = Path(str(args.traj_dir or cfg.get("md.trajectory_root") or "data/raw/ai3_v2_traj"))
    root = root if root.is_absolute() else cfg.root / root
    # ★ 복제본을 여러 개 받을 수 있다: --replica model0,model1,model2 (또는 0,1,2)
    #   예전 판은 1개만 받고 trajectories.parquet 를 **덮어썼다** → 두 번째 복제본을
    #   등록하면 첫 번째가 조용히 사라진다. 그래서 한 번에 전부 훑는다.
    replicas = [
        (f"model{r.strip()}" if r.strip().isdigit() else r.strip())
        for r in str(args.replica or cfg.get("md.replica") or "model0").split(",")
        if r.strip()
    ]
    if len(set(replicas)) != len(replicas):
        raise SystemExit(f"복제본이 중복된다: {replicas}")

    traj_rows, frame_rows, audit, checks = [], [], [], []
    n_missing = n_mismatch = n_multimer = 0
    per_replica: dict[str, int] = {r: 0 for r in replicas}
    for replica, row in itertools.product(replicas, systems.itertuples(index=False)):
        pdb = str(row.pdb_id).lower()
        path = root / f"{pdb}_{replica}.pdb.gz"
        if not path.exists():
            n_missing += 1
            continue
        try:
            topo, _atoms, _order = build_topology(path)
        except Ai3TrajectoryError as exc:
            audit.append({"system_id": row.system_id, "left_source": "ai3", "right_source": "pdbbind",
                          "relation": "trajectory", "status": "rejected", "reason": str(exc)[:200],
                          "n_left": 1, "n_right": 1, "n_joined": 0})
            continue
        chk = verify_against_pdbbind(topo, row.ligand_n_heavy_atoms, row.protein_n_residues)
        checks.append({"pdb_id": pdb, **chk})
        if not chk["match"]:
            n_mismatch += 1
            why = ("리간드가 다른 분자" if not chk["ligand_matches"]
                   else "리간드가 결합해 있지 않음")
            audit.append({"system_id": row.system_id, "left_source": "ai3", "right_source": "pdbbind",
                          "relation": "trajectory", "status": "rejected",
                          "reason": f"{why}: {chk}"[:200], "n_left": 1, "n_right": 1, "n_joined": 0})
            continue
        if chk["likely_multimer_reduced"]:
            n_multimer += 1
        traj_id = _schema.traj_id("ai3", str(row.system_id), replica)
        per_replica[replica] += 1
        n_frames = 40
        traj_rows.append({
            "traj_id": traj_id, "system_id": row.system_id, "source": "ai3",
            "source_version": "PLAS/AI3 version2", "replica_id": replica,
            "n_frames": n_frames, "dt_ps": None, "stride": 1, "equilibration_ps": None,
            "frame_selection": (
                "MODEL 21..60 as stored by AI3 (last 40 of the run)"
                + ("; AI3 simulated a reduced unit (PDBbind lists more chains)"
                   if chk["likely_multimer_reduced"] else "")
            ),
            "atom_map_sha256": None, "topology_sha256": None,
            "path": str(path), "is_synthetic": False,
        })
        for i in range(n_frames):
            frame_rows.append({
                "frame_uid": _schema.frame_uid("ai3", str(row.system_id), traj_id, replica, i),
                "traj_id": traj_id, "system_id": row.system_id,
                "source": "ai3", "replica_id": replica, "frame_index": i,
                "time_ps": None, "is_synthetic": False,
            })

    trajs = _schema.conform(pd.DataFrame(traj_rows) if traj_rows else _schema.empty_table("trajectories"), "trajectories")
    frames = _schema.conform(pd.DataFrame(frame_rows) if frame_rows else _schema.empty_table("frames"), "frames")
    tables = {"systems": systems, "trajectories": trajs, "frames": frames}
    _schema.validate_all(tables)
    write_parquet(trajs, proc / "trajectories.parquet")
    write_parquet(frames, proc / "frames.parquet")

    if audit:
        old = proc / "join_audit.parquet"
        prev = read_parquet(old) if old.exists() else None
        a = _schema.conform(pd.DataFrame(audit), "join_audit")
        write_parquet(pd.concat([prev, a], ignore_index=True) if prev is not None else a, old)

    stats = {
        "trajectory_root": str(root), "replica": ",".join(replicas),
        "n_per_replica": per_replica,
        "n_systems": int(len(systems)), "n_trajectories": int(len(trajs)),
        "n_frames": int(len(frames)), "n_no_trajectory_file": n_missing,
        "n_rejected": n_mismatch,
        "n_multimer_reduced": n_multimer,
        "verification": "리간드 중원자 수 일치 + 리간드가 실제로 결합(최소거리<4.5A, 접촉>=10). "
                        "잔기 수는 판정 기준이 아니라 기록 항목이다 - PDBbind 는 모든 사슬을 세고 "
                        "AI3 는 생물학적 단위 하나만 모사하므로 장부가 다른 것을 센다.",
        "frame_alignment_evidence": "artifacts/reports/ai3_frame_alignment_pilot.json",
        # ★ 고정 문구를 쓰면 복제본을 더 받은 뒤에도 "1개만 받았다" 가 남는다.
        #   실제 등록된 복제본 수에서 만든다.
        "limitation": (
            f"복제본 {len(replicas)}개({','.join(replicas)})를 등록했다. "
            + ("복제본이 1개뿐이어서 구조 피처의 복제본 간 분산(between_replica_std)은 "
               "정의되지 않는다. " if len(replicas) < 2 else
               f"between_replica_std 는 복제본 {len(replicas)}개로 계산된다"
               f"(자유도 {len(replicas) - 1}). ")
            + "에너지는 AI3 가 5개 복제본을 모두 제공하므로 구조 쪽과 비대칭이다."
        ),
    }
    write_json({"stats": stats, "checks": checks[:200]}, proc / "ai3_trajectory_report.json")
    log.info("궤적 등록: %s개 (프레임 %s) · 파일 없음 %s · 구성 불일치 %s",
             f"{len(trajs):,}", f"{len(frames):,}", f"{n_missing:,}", n_mismatch)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    ctx.close(results=stats)
    return 0


def cmd_split(cfg: Config, args: argparse.Namespace) -> int:
    from .data.splits import SplitInfeasible, make_split

    ctx = RunContext.open("split", cfg, out_dir=_splits_dir(cfg))
    tables = _load_tables(cfg)
    registry = _build_registry(cfg, tables)
    reg_frame = registry.as_frame()
    out = _splits_dir(cfg)
    write_parquet(reg_frame, out / f"{cfg.require('dataset.name')}_registry.parquet")
    if len(registry.protein_pairs):
        write_parquet(registry.protein_pairs, out / f"{cfg.require('dataset.name')}_protein_pairs.parquet")
    if len(registry.ligand_pairs):
        write_parquet(registry.ligand_pairs, out / f"{cfg.require('dataset.name')}_ligand_pairs.parquet")
    write_json(registry.stats, out / f"{cfg.require('dataset.name')}_registry_stats.json")

    s = cfg.get("split", {}) or {}
    schemes = args.schemes or s.get("schemes") or [s.get("scheme", "cold_protein")]
    fractions = s.get("fractions", {"train": 0.7, "val": 0.15, "test": 0.15})

    # External evaluation set, reserved before anything is fitted.
    external = list(s.get("external_test_systems", []) or [])
    external_report: dict[str, Any] = {"configured": bool(s.get("external_set"))}
    ext_spec = s.get("external_set") or {}
    if ext_spec:
        from .data.external import crosscheck_affinities, load_external, resolve_system_ids

        ext = load_external(ext_spec)
        if ext is not None:
            resolved = resolve_system_ids(ext, tables["systems"])
            external.extend(resolved["system_ids"])
            external_report.update(resolved)
            external_report["loader_notes"] = ext.notes[:20]
            check = crosscheck_affinities(ext, tables["affinity"], tables["systems"])
            external_report["affinity_crosscheck"] = check
            log.info(
                "external set %s: %d/%d pdb ids matched -> %d systems; affinity crosscheck %s",
                ext.name,
                resolved.get("n_matched_pdb_ids", 0),
                resolved.get("n_external_requested", 0),
                resolved.get("n_matched_systems", 0),
                check.get("status"),
            )
    external = sorted(set(map(str, external)))
    results: dict[str, Any] = {"external_set": external_report}
    for scheme in schemes:
        try:
            split = make_split(
                scheme,
                tables["systems"],
                registry,
                fractions={k: float(v) for k, v in fractions.items()},
                seed=int(cfg.get("run.seed", 0)),
                external_test=external,
                min_fold_systems=int(s.get("min_fold_systems", 1)),
                min_groups_per_fold=int(s.get("min_groups_per_fold", 5)),
                max_largest_group_fraction=float(s.get("max_largest_group_fraction", 0.60)),
                max_missing_year_fraction=float(s.get("max_missing_year_fraction", 0.05)),
            )
        except SplitInfeasible as exc:
            results[scheme] = {"status": "infeasible", "reason": str(exc)}
            log.warning("split %s infeasible: %s", scheme, exc)
            continue
        path = out / f"{cfg.require('dataset.name')}__{scheme}.json"
        split.write(path)
        results[scheme] = {
            "status": "ok",
            "path": str(path),
            "counts": split.to_dict()["counts"],
            "split_hash": split.hash,
            "achieved_fractions": split.stats.get("achieved_fractions"),
        }
    write_json(results, out / f"{cfg.require('dataset.name')}__split_report.json")
    print(json.dumps(results, indent=2)[:3000])
    ctx.close(results=results)
    return 0


def cmd_featurize(cfg: Config, args: argparse.Namespace) -> int:
    from .features.pipeline import featurize

    ctx = RunContext.open("featurize", cfg, out_dir=_features_dir(cfg))
    tables = _load_tables(cfg)
    adapter = _adapter_from_config(cfg)
    coverage = featurize(
        tables,
        adapter,
        _features_dir(cfg),
        cfg=_feature_config(cfg),
        force=bool(args.force),
    )
    print(json.dumps(coverage, indent=2))
    ctx.close(results=coverage)
    return 0


def cmd_build_dynamic_nodes(cfg: Config, args: argparse.Namespace) -> int:
    """MD 쌍 통계를 리간드 원자에 잇는다(동형사상). featurize 와 분리된 단계."""
    from .features.dynamic_nodes_stage import build_dynamic_nodes

    ctx = RunContext.open("build-dynamic-nodes", cfg, out_dir=_features_dir(cfg))
    tables = _load_tables(cfg)
    adapter = _adapter_from_config(cfg)
    summary = build_dynamic_nodes(
        tables,
        adapter,
        _features_dir(cfg),
        force=bool(args.force),
        limit=int(args.n_systems) if getattr(args, "n_systems", None) else None,
    )
    print(json.dumps(summary, indent=2, default=str))
    ctx.close(results=summary)
    return 0


def cmd_build_frame_graphs(cfg: Config, args: argparse.Namespace) -> int:
    """MD 프레임마다 그래프 1개를 만든다 (프레임 인코더 입력).

    입력: AI3 궤적 파일(`data/raw/ai3_v2_traj/*.pdb.gz`)
    출력: `artifacts/features/<저장소>/frame_graphs/<시스템>__fNNN.npz`
    """
    from .features.frame_graphs import (
        FrameGraphConfig,
        build_system_frame_graphs,
        check_cache_names,
        frame_path,
        write_system_frame_graphs,
    )

    ctx = RunContext.open("build-frame-graphs", cfg, out_dir=_features_dir(cfg))
    tables = _load_tables(cfg)
    traj = tables.get("trajectories")
    if traj is None or not len(traj):
        raise RuntimeError("trajectories 테이블이 비어 있다. `attach-trajectories` 를 먼저 실행할 것")
    replica = str(args.replica or (cfg.get("md", {}) or {}).get("replica", "model0")).split(",")[0]
    n_frames = int(args.n_frames or (cfg.get("gnn", {}) or {}).get("frames_per_system", 6))
    root = Path((cfg.get("md", {}) or {}).get("trajectory_root", "data/raw/ai3_v2_traj"))
    out_dir = _features_dir(cfg) / "frame_graphs"

    sub = traj[traj.replica_id.astype(str) == replica].copy()
    sub = sub.drop_duplicates("system_id").sort_values("system_id")
    if args.limit:
        sub = sub.head(int(args.limit))
    check_cache_names(sub.system_id.astype(str))
    fcfg = FrameGraphConfig(n_frames=n_frames, replica=replica)

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    t0 = time.time()
    for i, row in enumerate(sub.itertuples(), 1):
        sid = str(row.system_id)
        if not args.force and frame_path(out_dir, sid, 0).exists():
            existing = sorted(out_dir.glob(f"{safe_name(sid)}__f*.npz"))
            if len(existing) == n_frames:
                rows.append({"system_id": sid, "status": "캐시", "n_frames": n_frames})
                continue
        stem = sid.split(":")[1] if ":" in sid else sid
        cands = sorted(root.glob(f"{stem}_{replica}.pdb.gz"))
        if not cands:
            errors.append({"system_id": sid, "error": "궤적 파일 없음"})
            continue
        try:
            graphs, report = build_system_frame_graphs(cands[0], fcfg)
            write_system_frame_graphs(out_dir, sid, graphs, report["frame_indices"])
            rows.append({"system_id": sid, "status": "생성", **report})
        except Exception as exc:  # 한 시스템의 실패가 전체를 멈추지 않게. 전부 기록한다
            errors.append({"system_id": sid, "error": f"{type(exc).__name__}: {exc}"})
        if i % 50 == 0 or i == len(sub):
            el = time.time() - t0
            log.info("프레임 그래프 %d/%d · %.0f초 (남은 추정 %.0f초)",
                     i, len(sub), el, el / max(1, i) * (len(sub) - i))
    made = pd.DataFrame(rows)
    err = pd.DataFrame(errors)
    ensure_dir(out_dir)
    if len(made):
        made.to_csv(_features_dir(cfg) / "frame_graphs_report.csv", index=False)
    if len(err):
        err.to_csv(_features_dir(cfg) / "frame_graphs_errors.csv", index=False)
    summary = {
        "replica": replica,
        "n_frames_per_system": n_frames,
        "n_systems_requested": int(len(sub)),
        "n_systems_written": int((made.status == "생성").sum()) if len(made) else 0,
        "n_systems_cached": int((made.status == "캐시").sum()) if len(made) else 0,
        "n_errors": int(len(err)),
        "node_count_varies_frac": (
            float(made.get("node_count_varies", pd.Series(dtype=float)).mean())
            if len(made) and "node_count_varies" in made else None
        ),
        "edge_count_varies_frac": (
            float(made.get("edge_count_varies", pd.Series(dtype=float)).mean())
            if len(made) and "edge_count_varies" in made else None
        ),
        "out_dir": str(out_dir),
        "wall_seconds": round(time.time() - t0, 1),
    }
    write_json(summary, _features_dir(cfg) / "frame_graphs_summary.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    ctx.close(results=summary)
    return 0


def cmd_train(cfg: Config, args: argparse.Namespace) -> int:
    from .data.splits import load_split
    from .data.targets import build_targets
    from .models.baselines import default_roster
    from .training.tabular import load_ecfp, run_roster

    ctx = RunContext.open("train", cfg, out_dir=_models_dir(cfg))
    tables = _load_tables(cfg)
    feat_dir = _features_dir(cfg)
    features = read_parquet(feat_dir / "features.parquet").set_index("system_id")
    ecfp = load_ecfp(feat_dir / "ecfp4.npz") if (feat_dir / "ecfp4.npz").exists() else None

    scheme = args.scheme or cfg.get("split.scheme", "cold_protein")
    split_path = _splits_dir(cfg) / f"{cfg.require('dataset.name')}__{scheme}.json"
    split = load_split(split_path)
    reg_frame = read_parquet(_splits_dir(cfg) / f"{cfg.require('dataset.name')}_registry.parquet")

    t = cfg.get("target", {}) or {}
    targets = build_targets(
        tables["affinity"],
        endpoint=str(t.get("endpoint", "pKd")),
        max_dispersion=t.get("max_dispersion", 1.0),
        include_censored=bool(t.get("include_censored", False)),
    )
    tr = cfg.get("train", {}) or {}
    out_dir = _models_dir(cfg) / scheme
    result = run_roster(
        features,
        targets,
        split,
        reg_frame,
        out_dir,
        roster=default_roster(include_ecfp=ecfp is not None and bool(tr.get("use_ecfp", True))),
        ecfp=ecfp,
        seeds=[int(x) for x in tr.get("seeds", [0, 1, 2])],
        cohorts=list(tr.get("cohorts", ["full", "complete_case"])),
        reference_model=str(tr.get("reference_model", "static_ligand")),
        n_bootstrap=int(tr.get("n_bootstrap", 2000)),
        shuffled_energy_control=bool(tr.get("shuffled_energy_control", True)),
        is_synthetic=bool(tables["systems"]["is_synthetic"].any()),
    )
    test = result.pooled[(result.pooled.fold == "test") & (result.pooled.cohort == "full")]
    cols = [c for c in ("model", "n_systems", "mae_seedmean", "rmse_seedmean", "spearman_r_seedmean", "mae_ci_low", "mae_ci_high") if c in test.columns]
    print(result.summary["evidence_status"])
    print(test[cols].sort_values("mae_seedmean").to_string(index=False))
    ctx.close(results={k: v for k, v in result.summary.items() if k != "target_stats"})
    return 0


def cmd_train_gnn(cfg: Config, args: argparse.Namespace) -> int:
    """Static GNN on the graphs written by `featurize`."""
    from .data.splits import load_split
    from .data.targets import build_targets
    from .models.gnn import GnnConfig
    from .training.gnn_trainer import GnnTrainConfig, train_static_gnn

    ctx = RunContext.open("train-gnn", cfg, out_dir=_models_dir(cfg))
    tables = _load_tables(cfg)
    feat_dir = _features_dir(cfg)
    features = read_parquet(feat_dir / "features.parquet").set_index("system_id")
    scheme = args.scheme or cfg.get("split.scheme", "cold_protein")
    split = load_split(_splits_dir(cfg) / f"{cfg.require('dataset.name')}__{scheme}.json")
    t = cfg.get("target", {}) or {}
    targets = build_targets(
        tables["affinity"],
        endpoint=str(t.get("endpoint", "pKd")),
        max_dispersion=t.get("max_dispersion", 1.0),
        include_censored=bool(t.get("include_censored", False)),
    )
    g = cfg.get("gnn", {}) or {}
    m = g.get("model", {}) or {}
    train_cfg = GnnTrainConfig(
        batch_size=int(g.get("batch_size", 16)),
        max_nodes_per_batch=int(g.get("max_nodes_per_batch", 40000)),
        epochs=int(g.get("epochs", 60)),
        lr=float(g.get("lr", 1e-3)),
        weight_decay=float(g.get("weight_decay", 1e-2)),
        grad_clip=float(g.get("grad_clip", 1.0)),
        patience=int(g.get("patience", 12)),
        rank_weight=float(g.get("rank_weight", 0.1)),
        seeds=tuple(int(x) for x in g.get("seeds", [0])),
        prefer_cuda=bool(g.get("prefer_cuda", True)),
        mixed_precision=bool(g.get("mixed_precision", True)),
        train_fraction=float(g.get("train_fraction", 1.0)),
        train_subsample_seed=int(g.get("train_subsample_seed", 0)),
        frames_per_system=int(g.get("frames_per_system", 0)),
        model=GnnConfig(
            hidden=int(m.get("hidden", 128)),
            n_layers=int(m.get("n_layers", 4)),
            dropout=float(m.get("dropout", 0.1)),
            endpoints=tuple(m.get("endpoints", ["pKd", "pKi", "pIC50"])),
            predict_log_variance=bool(m.get("predict_log_variance", False)),
            pool=str(m.get("pool", "mean")),
            layer_norm=bool(m.get("layer_norm", True)),
        ),
    )
    # 프레임 모드면 그래프 디렉터리가 다르다. 같은 디렉터리를 쓰면 시스템당 파일이
    # 1개뿐이어서 프레임 수가 맞지 않고, FrameGraphStore 가 전부 '없음'으로 떨군다.
    graph_dir = feat_dir / ("frame_graphs" if int(g.get("frames_per_system", 0)) > 0 else "graphs")
    summary = train_static_gnn(
        features,
        targets,
        split,
        graph_dir=graph_dir,
        out_dir=_models_dir(cfg) / scheme,
        cfg=train_cfg,
        global_columns=list(g.get("global_columns", [])),
        model_name=str(g.get("model_name", "static_gnn")),
        is_synthetic=bool(tables["systems"]["is_synthetic"].any()),
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2, default=str))
    ctx.close(results={k: v for k, v in summary.items() if k != "history"})
    return 0


def cmd_evaluate(cfg: Config, args: argparse.Namespace) -> int:
    from .evaluation.report import build_report

    ctx = RunContext.open("evaluate", cfg, out_dir=_reports_dir(cfg))
    scheme = args.scheme or cfg.get("split.scheme", "cold_protein")
    model_dir = _models_dir(cfg) / scheme
    out = _reports_dir(cfg) / scheme
    reg_path = _splits_dir(cfg) / f"{cfg.require('dataset.name')}_registry.parquet"
    reg = read_parquet(reg_path) if reg_path.exists() else None
    tr = cfg.get("train", {}) or {}
    summary = build_report(
        model_dir,
        _features_dir(cfg),
        out,
        registry_frame=reg,
        n_bootstrap=int(tr.get("n_bootstrap", 2000)),
        reference_model=str(tr.get("reference_model", "static_ligand")),
        force_repool=bool(getattr(args, "repool", False)),
    )
    print(json.dumps(summary, indent=2)[:3000])
    ctx.close(results=summary)
    return 0


def cmd_predict(cfg: Config, args: argparse.Namespace) -> int:
    import joblib

    ctx = RunContext.open("predict", cfg, out_dir=_models_dir(cfg))
    scheme = args.scheme or cfg.get("split.scheme", "cold_protein")
    model_path = Path(args.model) if args.model else (
        _models_dir(cfg) / scheme / "fitted" / f"{cfg.get('predict.model', 'static_ligand')}_seed0.joblib"
    )
    if not model_path.exists():
        raise FileNotFoundError(f"no fitted model at {model_path}; run `train` first")
    bundle = joblib.load(model_path)
    fitted = bundle["fitted"]
    features = read_parquet(_features_dir(cfg) / "features.parquet").set_index("system_id")
    ecfp = None
    if fitted.spec.use_ecfp:
        from .training.tabular import load_ecfp

        ecfp = load_ecfp(_features_dir(cfg) / "ecfp4.npz")
    ids = args.systems.split(",") if args.systems else [str(s) for s in features.index]
    from .models.baselines import build_design_matrix

    dm = build_design_matrix(features.loc[[i for i in ids if i in features.index]], fitted.spec, ecfp)
    preds = fitted.predict(dm)
    frame = pd.DataFrame(
        {
            "system_id": dm.index,
            "model": fitted.spec.name,
            "endpoint": bundle.get("endpoint", "pKd"),
            "prediction": preds,
            "in_training_set": [s in set(bundle.get("train_systems", [])) for s in dm.index],
        }
    )
    out = _models_dir(cfg) / scheme / "predictions_predict.parquet"
    write_parquet(frame, out)
    print(frame.head(20).to_string(index=False))
    print(f"\nwrote {out}")
    print(
        "NOTE: rows with in_training_set=True are memorised, not predictions; "
        "they are shown for inspection only."
    )
    ctx.close(results={"n": int(len(frame)), "path": str(out)})
    return 0


def cmd_make_fixture(cfg: Config, args: argparse.Namespace) -> int:
    from .data.synthetic import FixtureSpec, generate_fixture

    ctx = RunContext.open("make-fixture", cfg, out_dir=cfg.path("dataset.root"))
    f = cfg.get("fixture", {}) or {}
    spec = FixtureSpec(
        n_systems=int(args.n_systems or f.get("n_systems", 12)),
        n_replicas=int(f.get("n_replicas", 2)),
        n_frames=int(f.get("n_frames", 12)),
        n_pocket_residues=int(f.get("n_pocket_residues", 10)),
        seed=int(cfg.get("run.seed", 0)) or int(f.get("seed", 20261129)),
    )
    summary = generate_fixture(cfg.path("dataset.root"), spec)
    print(json.dumps(summary["counts"], indent=2))
    ctx.close(results=summary)
    return 0


def cmd_distill(cfg: Config, args: argparse.Namespace) -> int:
    """Teacher (K grouped inner folds) -> distilled student + control student."""
    from .data.splits import load_split
    from .data.targets import build_targets
    from .models.teacher import TeacherConfig
    from .training.distill import DEFAULT_ENERGY_COLUMNS, DistillConfig, VariantSpec, run_distillation
    from .training.gnn_trainer import GnnTrainConfig

    ctx = RunContext.open("distill", cfg, out_dir=_models_dir(cfg))
    tables = _load_tables(cfg)
    feat_dir = _features_dir(cfg)
    features = read_parquet(feat_dir / "features.parquet").set_index("system_id")
    scheme = args.scheme or cfg.get("split.scheme", "cold_protein")
    split = load_split(_splits_dir(cfg) / f"{cfg.require('dataset.name')}__{scheme}.json")
    reg = read_parquet(_splits_dir(cfg) / f"{cfg.require('dataset.name')}_registry.parquet")
    t = cfg.get("target", {}) or {}
    targets = build_targets(
        tables["affinity"],
        endpoint=str(t.get("endpoint", "pKd")),
        max_dispersion=t.get("max_dispersion", 1.0),
        include_censored=bool(t.get("include_censored", False)),
    )
    d = cfg.get("distill", {}) or {}
    g = cfg.get("gnn", {}) or {}
    tm = d.get("teacher", {}) or {}
    dcfg = DistillConfig(
        inner_folds=int(d.get("inner_folds", 3)),
        distill_weight=float(d.get("distill_weight", 1.0)),
        teacher_epochs=int(d.get("teacher_epochs", 40)),
        student_epochs=int(d.get("student_epochs", 60)),
        # 0 이면 옛 동작(조기 종료 없음). >0 이면 전체 교사를 val MAE 로 감시한다.
        patience=int(d.get("patience", 0)),
        seeds=tuple(int(x) for x in d.get("seeds", [0])),
        # ★ distill 쪽 값을 먼저 본다. 교사는 정적 GNN 보다 노드 특징이 15개 많고
        #   에너지 분기가 추가되므로 VRAM 8 GiB 에서 같은 배치로 돌면 위험하다.
        train=GnnTrainConfig(
            batch_size=int(d.get("batch_size", g.get("batch_size", 16))),
            max_nodes_per_batch=int(
                d.get("max_nodes_per_batch", g.get("max_nodes_per_batch", 40000))
            ),
            lr=float(d.get("lr", g.get("lr", 1e-3))),
            weight_decay=float(d.get("weight_decay", g.get("weight_decay", 1e-2))),
            grad_clip=float(d.get("grad_clip", g.get("grad_clip", 1.0))),
            prefer_cuda=bool(d.get("prefer_cuda", g.get("prefer_cuda", True))),
            mixed_precision=bool(d.get("mixed_precision", g.get("mixed_precision", True))),
        ),
        teacher=TeacherConfig(
            hidden=int(tm.get("hidden", 128)),
            n_layers=int(tm.get("n_layers", 4)),
            dropout=float(tm.get("dropout", 0.1)),
            pooling=str(tm.get("pooling", "mean")),
            modality_dropout=float(tm.get("modality_dropout", 0.2)),
        ),
        variants=tuple(
            VariantSpec(
                name=str(v["name"]),
                dynamic=bool(v.get("dynamic", False)),
                energy=bool(v.get("energy", False)),
                students=bool(v.get("students", False)),
                shuffle=bool(v.get("shuffle", False)),
            )
            for v in (d.get("variants") or [])
        ) or DistillConfig.__dataclass_fields__["variants"].default,
        energy_columns=tuple(d.get("energy_columns") or DEFAULT_ENERGY_COLUMNS),
        shuffle_seed=int(d.get("shuffle_seed", 12345)),
    )
    dyn_dir = feat_dir / "dynamic_nodes"
    summary = run_distillation(
        features,
        targets,
        split,
        reg,
        graph_dir=feat_dir / "graphs",
        out_dir=_models_dir(cfg) / scheme,
        cfg=dcfg,
        global_columns=list(d.get("student_global_columns", g.get("global_columns", []))),
        is_synthetic=bool(tables["systems"]["is_synthetic"].any()),
        dynamic_node_dir=dyn_dir if dyn_dir.exists() else None,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "report"}, indent=2, default=str))
    ctx.close(results={k: v for k, v in summary.items() if k != "report"})
    return 0


def cmd_smoke(cfg: Config, args: argparse.Namespace) -> int:
    """Fixture -> prepare -> split -> featurize -> train -> evaluate, end to end."""
    ns = argparse.Namespace(force=True, schemes=None, scheme=None, model=None, systems=None, n_systems=None)
    steps = [
        ("make-fixture", cmd_make_fixture),
        ("prepare", cmd_prepare),
        ("split", cmd_split),
        ("featurize", cmd_featurize),
        ("train", cmd_train),
        ("evaluate", cmd_evaluate),
    ]
    for name, fn in steps:
        log.info("smoke: %s", name)
        rc = fn(cfg, ns)
        if rc != 0:
            log.error("smoke failed at %s (rc=%d)", name, rc)
            return rc
    print("\nsmoke pipeline completed on SYNTHETIC data (plumbing check only).")
    return 0


COMMANDS = {
    "inspect-data": cmd_inspect_data,
    "prepare": cmd_prepare,
    "split": cmd_split,
    "featurize": cmd_featurize,
    "build-dynamic-nodes": cmd_build_dynamic_nodes,
    "build-frame-graphs": cmd_build_frame_graphs,
    "train": cmd_train,
    "attach-energies": cmd_attach_energies,
    "attach-trajectories": cmd_attach_trajectories,
    "train-gnn": cmd_train_gnn,
    "evaluate": cmd_evaluate,
    "predict": cmd_predict,
    "distill": cmd_distill,
    "smoke": cmd_smoke,
    "make-fixture": cmd_make_fixture,
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m sedgnn", description=__doc__)
    p.add_argument("command", choices=sorted(COMMANDS))
    p.add_argument("--config", required=True, help="YAML config path")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="key.path=value")
    p.add_argument("--scheme", default=None, help="split scheme to use (train/evaluate/predict)")
    p.add_argument("--schemes", nargs="*", default=None, help="split schemes to build (split)")
    p.add_argument("--force", action="store_true", help="ignore the feature cache")
    p.add_argument("--n-frames", type=int, default=0,
                   help="build-frame-graphs: frames per complex (0 = use the config value)")
    p.add_argument("--limit", type=int, default=0,
                   help="build-frame-graphs: stop after this many systems (0 = all), for pilots")
    p.add_argument("--repool", action="store_true",
                   help="evaluate: recompute the pooled metrics even when there is only one "
                        "prediction file, instead of trusting the summary written at training time")
    p.add_argument("--model", default=None, help="fitted model path (predict)")
    p.add_argument("--systems", default=None, help="comma-separated system_ids (predict)")
    p.add_argument("--n-systems", dest="n_systems", type=int, default=None)
    p.add_argument("--csv-dir", dest="csv_dir", default=None,
                   help="AI3 BFE_data directory (attach-energies)")
    p.add_argument("--traj-dir", dest="traj_dir", default=None,
                   help="AI3 trajectory directory (attach-trajectories)")
    p.add_argument("--replica", default=None,
                   help="replica id; comma-separated for several: model0,model1,model2 (or 0,1,2)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    return COMMANDS[args.command](cfg, args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
