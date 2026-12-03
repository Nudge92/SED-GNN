"""scripts/compare_replica_features.py — 저장소끼리 비교가 실제로 작동하는지.

이 스크립트의 답("열 105개를 더 줬지만 성적은 구분되지 않는다")은 **안심되는
쪽**이다. 도구가 조용히 아무것도 못 보고 있어도 같은 답이 나온다. 그래서
답을 아는 두 입력으로 먼저 돌린다.

  음성대조: 두 저장소가 완전히 같다 → 예측최대차 0 · ΔMAE 0 · p = 1.0
  양성대조: 새 저장소가 0.3 만큼 정확하다 → '3복제본이 낫다' · 유의
"""
from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "compare_replica_features.py"
spec = importlib.util.spec_from_file_location("crf", SCRIPT)
crf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(crf)


def _write_store(d: pathlib.Path, shift: float, n: int = 80, clusters: int = 16):
    """predictions.parquet 하나. shift 가 0 이면 두 저장소가 같아진다."""
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    sids = [f"s{i:03d}" for i in range(n)]
    y = rng.uniform(3.0, 10.0, n)
    rows = []
    for model in ("static_ligand_md", "static_ligand"):
        # ★ static_ligand 는 md 열을 안 쓰므로 shift 를 받지 않는다 — 대조군
        sh = shift if model == "static_ligand_md" else 0.0
        for fold in ("test", "external_test"):
            for seed in (0, 1, 2):
                err = rng.normal(0, 1.0, n)
                for sid, t, e in zip(sids, y, err):
                    mag = abs(e)
                    rows.append(dict(model=model, kind="tabular", cohort="full",
                                     fold=fold, seed=seed, system_id=sid,
                                     endpoint="pKd", y_true=t,
                                     y_pred=t + np.sign(e) * max(mag - sh, 0.0),
                                     is_synthetic=False))
    pd.DataFrame(rows).to_parquet(d / "predictions.parquet")
    groups = pd.DataFrame({"system_id": sids,
                           "protein_group": [f"g{i % clusters}" for i in range(n)]})
    return groups


def _run(tmp_path: pathlib.Path, shift: float) -> pd.DataFrame:
    old, new = tmp_path / "old", tmp_path / "new"
    groups = _write_store(old, 0.0)
    _write_store(new, shift)
    reg = tmp_path / "registry.parquet"
    groups.to_parquet(reg)
    feats = tmp_path / "features"
    feats.mkdir()
    # md_cohort 가 읽는 두 파일 — 전부 MD 보유로 둔다
    pd.DataFrame({"system_id": groups.system_id, "has_md": True}).to_parquet(
        feats / "features.parquet")
    pd.DataFrame({"system_id": groups.system_id, "status": "ok"}).to_csv(
        feats / "dynamic_nodes_audit.csv", index=False)
    out = tmp_path / f"out{shift}"
    r = subprocess.run(
        [sys.executable, str(SCRIPT), "--old", str(old), "--new", str(new),
         "--features", str(feats), "--registry", str(reg), "--out-dir", str(out)],
        capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    return pd.read_csv(out / "across_stores.csv")


def test_identical_stores_give_zero_and_p_one(tmp_path):
    a = _run(tmp_path, 0.0)
    assert len(a) > 0
    assert np.allclose(a.예측최대차, 0.0), a.예측최대차.tolist()
    assert np.allclose(a.참ΔMAE, 0.0), a.참ΔMAE.tolist()
    assert (a.p == 1.0).all(), a.p.tolist()       # 1.00005 로 새지 않는다
    assert (a.BH유의.fillna("") == "").all()


def test_a_better_new_store_is_detected_and_control_model_does_not_move(tmp_path):
    a = _run(tmp_path, 0.3)
    md = a[a.모델 == "static_ligand_md"]
    ctl = a[a.모델 == "static_ligand"]
    assert (md.참ΔMAE < 0).all(), md[["범위", "fold", "참ΔMAE"]].to_string()
    assert (md.방향 == "3복제본이 낫다").all()
    assert (md.p_BH < 0.05).all(), md.p_BH.tolist()
    # ★ md 열을 쓰지 않는 모델은 저장소가 바뀌어도 예측이 1비트도 안 움직여야 한다
    assert np.allclose(ctl.예측최대차, 0.0), ctl.예측최대차.tolist()
    assert np.allclose(ctl.참ΔMAE, 0.0)


def test_within_axes_cover_md_and_energy():
    names = [a[0] for a in crf.WITHIN]
    assert any("MD추가" in n for n in names)
    assert any("음성대조" in n for n in names)   # 에너지 셔플 대조가 빠지면 안 된다
    assert "static_ligand" in crf.ACROSS        # 저장소끼리 비교의 대조군
