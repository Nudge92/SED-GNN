"""End-to-end pipeline on the synthetic fixture.

Asserts that artifacts exist and predictions are finite. It deliberately does
**not** assert a performance threshold: the fixture's labels come from a formula
this repository wrote, so a good score here would mean nothing.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from sedgnn.cli import main
from sedgnn.common.io import read_json, read_parquet

N_SYSTEMS = 72


def _config(tmp: Path) -> Path:
    cfg = {
        "run": {"seed": 0},
        "dataset": {
            "name": "itest",
            "source": "synthetic_fixture",
            "root": str(tmp / "fixture"),
            "limit": None,
            "inspect_limit": 2,
        },
        "fixture": {"n_systems": N_SYSTEMS, "n_replicas": 2, "n_frames": 10, "n_pocket_residues": 8},
        "paths": {
            "data": str(tmp / "data"),
            "artifacts": str(tmp / "artifacts"),
            "processed": str(tmp / "processed"),
            "features": str(tmp / "features"),
            "splits": str(tmp / "splits"),
            "models": str(tmp / "models"),
            "reports": str(tmp / "reports"),
        },
        "features": {
            "pocket_cutoff": 8.0,
            "contact_cutoffs": [4.0, 4.5, 5.0],
            "compute_sasa": True,
            "ecfp_bits": 256,
            "write_graphs": True,
            "write_md_pairs": True,
            "md": {"max_frames_per_replica": 10, "max_candidate_pairs": 500, "sasa_frames": 2},
        },
        "split": {
            "scheme": "random_grouped",
            "schemes": ["random_grouped", "cold_protein", "cold_ligand", "cold_both"],
            "fractions": {"train": 0.6, "val": 0.2, "test": 0.2},
            "max_largest_group_fraction": 0.95,
        },
        "target": {"endpoint": "pKd", "max_dispersion": 1.0, "include_censored": False},
        "train": {
            "seeds": [0, 1],
            "cohorts": ["full", "complete_case"],
            "reference_model": "static_ligand",
            "n_bootstrap": 60,
            "shuffled_energy_control": True,
        },
    }
    path = tmp / "itest.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory) -> dict[str, Path]:
    tmp = tmp_path_factory.mktemp("sedgnn_itest")
    cfg = _config(tmp)
    for command in ("make-fixture", "prepare", "split", "featurize", "train", "evaluate"):
        rc = main([command, "--config", str(cfg)])
        assert rc == 0, f"{command} returned {rc}"
    return {
        "tmp": tmp,
        "config": cfg,
        "fixture": tmp / "fixture",
        "processed": tmp / "processed",
        "features": tmp / "features",
        "splits": tmp / "splits",
        "models": tmp / "models",
        "reports": tmp / "reports",
    }


def test_fixture_is_marked_synthetic(pipeline):
    marker = pipeline["fixture"] / "SYNTHETIC_DATA_DO_NOT_USE_AS_EVIDENCE.txt"
    assert marker.exists()
    text = marker.read_text()
    assert "not experimental" in text
    for name in ("systems", "affinity", "trajectories", "frames", "frame_energies"):
        df = read_parquet(pipeline["processed"] / f"{name}.parquet")
        if len(df):
            assert bool(df["is_synthetic"].all()), f"{name} must be flagged synthetic"


def test_canonical_tables_and_join_audit_exist(pipeline):
    p = pipeline["processed"]
    for name in ("systems", "affinity", "trajectories", "frames", "frame_energies", "join_audit"):
        assert (p / f"{name}.parquet").exists(), f"{name}.parquet missing"
    coverage = read_json(p / "coverage.json")
    assert coverage["counts"]["systems"] == N_SYSTEMS
    assert coverage["is_synthetic"] is True
    audit = read_parquet(p / "join_audit.parquet")
    assert len(audit), "the join audit must record what was paired and what was not"
    assert int(audit["status"].eq("rejected").sum()) == 0, "the fixture must not contain a bad join"
    assert "not_joined_by_design" in set(audit["status"]), "mean-only energies must be recorded as not joined"


def test_every_frame_uid_resolves_and_is_unique(pipeline):
    frames = read_parquet(pipeline["processed"] / "frames.parquet")
    energies = read_parquet(pipeline["processed"] / "frame_energies.parquet")
    assert frames["frame_uid"].is_unique
    frame_level = energies[energies["level"] == "frame"]
    assert set(frame_level["frame_uid"]).issubset(set(frames["frame_uid"]))
    mean_level = energies[energies["level"] != "frame"]
    assert mean_level["frame_uid"].isna().all()


def test_splits_are_written_and_hashed(pipeline):
    report = read_json(pipeline["splits"] / "itest__split_report.json")
    assert any(v.get("status") == "ok" for v in report.values())
    for scheme, info in report.items():
        if info.get("status") != "ok":
            continue
        data = read_json(info["path"])
        assert data["split_hash"] == info["split_hash"]
        folds = [set(data[k]) for k in ("train", "val", "test")]
        assert not (folds[0] & folds[1]) and not (folds[0] & folds[2]) and not (folds[1] & folds[2])


def test_features_cover_every_modality_and_mask_the_absent_ones(pipeline):
    feats = read_parquet(pipeline["features"] / "features.parquet").set_index("system_id")
    coverage = read_json(pipeline["features"] / "coverage.json")
    assert coverage["n_failed"] == 0
    assert coverage["n_systems"] == N_SYSTEMS
    for col in ("has_static", "has_md", "has_energy"):
        assert col in feats.columns
    assert feats["has_static"].all()
    assert 0 < int(feats["has_md"].sum()) < N_SYSTEMS, "the fixture must contain static-only systems"
    # a system without MD has no MD feature values, not zeros
    no_md = feats[~feats["has_md"]]
    md_cols = [c for c in feats.columns if c.startswith("md_")]
    assert len(no_md) and no_md[md_cols].isna().all().all()
    # a system with mean-only energies has a mean but no spread
    if "en_e_vdw_std" in feats.columns:
        mean_only = feats[(feats["has_energy"]) & (feats["en_level_is_frame"] == 0.0)]
        if len(mean_only):
            assert mean_only["en_e_vdw_std"].isna().all()
            assert mean_only["en_e_vdw_mean"].notna().any()


def test_feature_registry_records_units_and_provenance(pipeline):
    reg = read_json(pipeline["features"] / "feature_registry.json")
    assert reg["n_columns"] > 100
    assert {"static", "md", "energy", "ligand"} <= set(reg["modalities"])
    for col, entry in reg["columns"].items():
        if entry["modality"] in ("static", "md", "energy", "ligand", "fusion", "protein"):
            assert "units" in entry and "definition" in entry
            assert entry["measured"].startswith("no"), f"{col} must not claim to be measured"


def test_graphs_and_md_pairs_were_written(pipeline):
    graphs = list((pipeline["features"] / "graphs").glob("*.npz"))
    assert len(graphs) == N_SYSTEMS
    pairs = list((pipeline["features"] / "md_pairs").glob("*.npz"))
    assert len(pairs) > 0
    data = np.load(graphs[0], allow_pickle=False)
    assert data["edge_index"].shape[0] == 2
    assert data["node_features"].shape[0] == data["node_role"].shape[0]
    assert data["edge_features"].shape[0] == data["edge_index"].shape[1]
    # intermolecular edges must exist, or the graph cannot see the interface
    assert bool(data["edge_is_interface"].any())


def test_feature_cache_is_reused_on_a_second_run(pipeline):
    rc = main(["featurize", "--config", str(pipeline["config"])])
    assert rc == 0
    coverage = read_json(pipeline["features"] / "coverage.json")
    assert coverage["n_cached_reused"] == N_SYSTEMS


def test_predictions_are_finite_and_cover_every_fold(pipeline):
    preds = read_parquet(pipeline["models"] / "random_grouped" / "predictions.parquet")
    assert len(preds)
    assert np.isfinite(preds["y_pred"].to_numpy(dtype=float)).all()
    assert np.isfinite(preds["y_true"].to_numpy(dtype=float)).all()
    assert {"train", "val", "test"} <= set(preds["fold"])
    assert preds["is_synthetic"].all()
    # the roster actually ran, controls included
    models = set(preds["model"])
    assert {"train_median", "static_ligand", "full_tabular", "source_only", "missingness_only"} <= models
    assert "static_ligand_energy_SHUFFLED" in models, "the negative control must be present"


def test_a_system_never_appears_in_two_folds_of_one_run(pipeline):
    preds = read_parquet(pipeline["models"] / "random_grouped" / "predictions.parquet")
    for (model, seed, cohort), sub in preds.groupby(["model", "seed", "cohort"]):
        per_system = sub.groupby("system_id")["fold"].nunique()
        assert int(per_system.max()) == 1, f"{model}/{seed}/{cohort} has a system in two folds"


def test_metrics_and_comparisons_are_written(pipeline):
    d = pipeline["models"] / "random_grouped"
    pooled = read_parquet(d / "metrics_pooled.parquet")
    assert len(pooled)
    assert {"mae_seedmean", "mae_ci_low", "mae_ci_high"} <= set(pooled.columns)
    comparisons = read_parquet(d / "comparisons.parquet")
    assert len(comparisons)
    assert {"delta_mae", "delta_mae_ci_low", "ci_excludes_zero"} <= set(comparisons.columns)
    summary = read_json(d / "train_summary.json")
    assert summary["is_synthetic"] is True
    assert "SYNTHETIC" in summary["evidence_status"]


def test_fitted_models_are_persisted_and_predict_runs(pipeline):
    fitted = list((pipeline["models"] / "random_grouped" / "fitted").glob("*.joblib"))
    assert fitted
    rc = main(["predict", "--config", str(pipeline["config"]), "--scheme", "random_grouped"])
    assert rc == 0
    out = read_parquet(pipeline["models"] / "random_grouped" / "predictions_predict.parquet")
    assert np.isfinite(out["prediction"].to_numpy(dtype=float)).all()
    assert "in_training_set" in out.columns


def test_report_declares_the_results_synthetic(pipeline):
    report = (pipeline["reports"] / "random_grouped" / "REPORT.md").read_text()
    assert "SYNTHETIC" in report
    assert "과학적 근거로 인용할 수 없다" in report
    summary = read_json(pipeline["reports"] / "random_grouped" / "report_summary.json")
    assert summary["is_synthetic"] is True


def test_run_manifests_record_provenance(pipeline):
    manifests = list(pipeline["tmp"].rglob("run_manifest_*.json"))
    assert manifests
    data = json.loads(manifests[0].read_text())
    assert "config_hash" in data and "package_versions" in data and "hardware" in data
    assert data["package_versions"]["numpy"] != "absent"


def test_distillation_trains_teacher_student_and_control(pipeline):
    """Teacher (grouped inner folds) -> distilled student + control student.

    Plumbing only. The point being asserted is that the control exists, that
    the teacher's predictions were out-of-fold, and that the inner folds really
    were group-disjoint.
    """
    rc = main(
        [
            "distill",
            "--config",
            str(pipeline["config"]),
            "--scheme",
            "random_grouped",
            "--set",
            "distill.inner_folds=2",
            "--set",
            "distill.teacher_epochs=2",
            "--set",
            "distill.student_epochs=2",
            "--set",
            "distill.teacher.hidden=16",
            "--set",
            "distill.teacher.n_layers=2",
            "--set",
            'distill.student_global_columns=["lig_mw","st_n_contacts_4.5"]',
            # 합성 fixture 에는 동적 노드 블록이 없다. 동적 변형은 일부러 빼고
            # 교사/학생/대조 배선만 본다. 블록이 없을 때의 거부는 아래 별도 시험.
            "--set",
            'distill.variants=[{"name": "teacher_static", "students": true}]',
        ]
    )
    assert rc == 0

    model_dir = pipeline["models"] / "random_grouped"
    summary = read_json(model_dir / "distill_summary.json")
    assert summary["is_synthetic"] is True
    assert set(summary["models"]) == {
        "teacher_static",
        "student_control__teacher_static",
        "student_distilled__teacher_static",
    }
    assert summary["variants_ok"] == ["teacher_static"]
    assert summary["variants_failed"] == []

    # every inner fold must have been group-disjoint, or the teacher's
    # out-of-fold predictions are not out-of-fold at all
    assert summary["report"]["inner_folds"], "no inner folds ran"
    assert all(f["groups_disjoint"] for f in summary["report"]["inner_folds"])
    assert all(f["n_predicted"] == f["n_held_out"] for f in summary["report"]["inner_folds"])
    v = summary["report"]["variants"][0]
    assert v["seeds"][0]["n_oof_teacher_predictions"] > 0
    # 정적 변형이므로 교사와 학생의 노드 특징 폭이 같아야 한다
    assert v["n_node_features"] == v["n_node_features_static"]
    assert v["n_energy_features"] == 0

    preds = read_parquet(model_dir / "distill_predictions.parquet")
    assert np.isfinite(preds["y_pred"].to_numpy(dtype=float)).all()
    tabular = read_parquet(model_dir / "predictions.parquet")
    assert set(preds.columns) == set(tabular.columns), "schemas must match for comparison"
    # the distilled student and its control are the only pair that isolates
    # the effect of distillation, so both must be present on the same systems
    for fold in ("train", "test"):
        a = set(preds[(preds.model == "student_distilled__teacher_static") & (preds.fold == fold)]["system_id"])
        b = set(preds[(preds.model == "student_control__teacher_static") & (preds.fold == fold)]["system_id"])
        assert a == b and a, f"{fold}: student and control must cover identical systems"
    checkpoints = {p.name for p in (model_dir / "fitted").glob("student_*seed0.pt")}
    assert {
        "student_distilled__teacher_static_seed0.pt",
        "student_control__teacher_static_seed0.pt",
    } <= checkpoints

    # ★ 진행 표시 파일은 끝나면 지워져야 한다. 남겨두면 현황판이 끝난 실행의
    #   ETA 를 계속 보여준다 — 낡은 상태를 '진행 중' 으로 읽는 거짓이다.
    assert not (model_dir / "run_progress.json").exists(), (
        "distill 이 끝났는데 run_progress.json 이 남아 있다"
    )


def test_dynamic_variant_refuses_when_blocks_are_absent(pipeline):
    """★ 동적 블록이 없으면 **조용히 정적 모델이 되는 대신** 멈춰야 한다.

    배선 전에는 이 상황이 그냥 돌아갔다. 결과 파일에는 "SED-GNN" 이라고 찍히고
    실제로는 동역학도 에너지도 못 보는 모델이었다. E3/E5 가 E2 의 복사본이던
    것과 같은 종류의 거짓이다.
    """
    import pytest

    with pytest.raises(RuntimeError, match="동적 노드 블록"):
        main(
            [
                "distill",
                "--config",
                str(pipeline["config"]),
                "--scheme",
                "random_grouped",
                "--set",
                "distill.inner_folds=2",
                "--set",
                "distill.teacher_epochs=1",
                "--set",
                "distill.student_epochs=1",
                "--set",
                "distill.teacher.hidden=16",
                "--set",
                'distill.variants=[{"name": "teacher_dynamic", "dynamic": true}]',
            ]
        )


def test_report_pools_every_model_family_in_one_table(pipeline):
    """Every model family must be scored by the same code path.

    Expectations are derived from the prediction files that actually exist, so
    the test does not depend on which other tests ran first.
    """
    from sedgnn.evaluation.report import collect_predictions

    model_dir = pipeline["models"] / "random_grouped"
    rc = main(["evaluate", "--config", str(pipeline["config"]), "--scheme", "random_grouped"])
    assert rc == 0

    preds, sources = collect_predictions(model_dir)
    expected_models = set(preds["model"].unique())
    summary = read_json(pipeline["reports"] / "random_grouped" / "report_summary.json")
    assert set(summary["prediction_sources"]) == set(sources)

    if len(sources) == 1:
        # only the tabular roster is present in this run; nothing to pool across
        assert sources == ["predictions.parquet"]
        return

    pooled = read_parquet(model_dir / "metrics_pooled_all.parquet")
    missing = expected_models - set(pooled["model"])
    assert not missing, f"these model families were dropped from the pooled table: {sorted(missing)}"
    test_rows = pooled[pooled.fold == "test"]
    assert test_rows["mae_seedmean"].notna().all(), "a model family must not report NaN MAE"
    comparisons = read_parquet(model_dir / "comparisons_all.parquet")
    assert len(comparisons), "a multi-family run must produce paired comparisons"
