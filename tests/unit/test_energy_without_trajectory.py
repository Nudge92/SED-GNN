"""에너지만 있고 궤적이 없는 시스템 — AI3/PLAS 가 실제로 그렇다.

AI3 는 MM-PBSA 성분 시계열을 좌표 아카이브와 **분리해서** 배포한다. 그래서 한 시스템이
프레임 단위 에너지를 다 갖고 있으면서 궤적은 하나도 없을 수 있다.

파이프라인은 원래 에너지를 **궤적 루프 안에서만** 읽었다. 궤적이 없으면 에너지 행
1,455,600개가 통째로 무시되는데 아무것도 실패하지 않는다. 그러면 E4(static+energy)가
E2(static+ligand)의 복사본이 되고, ΔMAE 가 정확히 0.000 으로 찍히면서 "에너지는
도움이 안 된다" 는 **틀린 결론**이 나온다. 그 경로를 여기서 고정한다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sedgnn.data import schema
from sedgnn.features import energy as energy_mod


def _frame_energy_rows(system_id: str, n_replicas: int = 5, n_frames: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for r in range(n_replicas):
        traj = f"ai3|xxxx|model{r}"
        for i in range(n_frames):
            vdw, eel, pb, npol = -40.0 + rng.normal(0, 2), -30.0 + rng.normal(0, 5), 30.0, -4.0
            rows.append(
                {
                    "frame_uid": f"{traj}#{i}",
                    "traj_id": traj,
                    "system_id": system_id,
                    "source": "ai3",
                    "replica_id": f"model{r}",
                    "frame_index": i,
                    "level": "frame",
                    "e_vdw": vdw,
                    "e_elec": eel,
                    "g_polar": pb,
                    "g_nonpolar": npol,
                    "total_score": vdw + eel + pb + npol,
                    "protocol": "AI3 MM-PBSA; frame index NOT verified against coordinates",
                    "units_raw": "kcal/mol",
                    "total_includes_entropy": False,
                    "is_synthetic": True,
                }
            )
    return schema.conform(pd.DataFrame(rows), "frame_energies")


def test_frame_level_energies_give_distribution_features_without_any_trajectory():
    e = _frame_energy_rows("S1")
    one = e[e["traj_id"] == "ai3|xxxx|model0"]
    feats, meta = energy_mod.replica_energy_features(one, frame_uids_in_use=None)

    assert meta["level"] == "frame"
    assert meta["has_frame_series"] is True
    # ★ 궤적이 없으므로 MD 프레임 정렬을 주장하면 안 된다
    assert meta["aligned_to_md_frames"] is False

    # 프레임 시계열이므로 평균뿐 아니라 분포 통계가 나와야 한다
    assert np.isfinite(feats["en_total_score_mean"])
    assert any(k.startswith("en_e_vdw_q") or k == "en_e_vdw_std" for k in feats), feats.keys()
    assert "en_corr_e_vdw_e_elec" in feats, "프레임 시계열이면 성분 간 상관이 나와야 한다"
    assert feats["en_level_is_frame"] == 1.0
    assert feats["en_n_records"] == 40


def test_replica_mean_only_input_still_refuses_to_invent_a_spread():
    """대조: 평균만 주면 분산·분위수를 만들어내면 안 된다 (DATA_SPEC 규칙)."""
    e = _frame_energy_rows("S1").iloc[:1].copy()
    e["level"] = "replica"
    e["frame_uid"] = pd.NA
    e["frame_index"] = pd.NA
    feats, meta = energy_mod.replica_energy_features(schema.conform(e, "frame_energies"))
    assert meta["level"] == "replica"
    assert feats["en_level_is_frame"] == 0.0
    assert np.isfinite(feats["en_total_score_mean"])
    assert not any("_std" in k or "_q10" in k or "_q90" in k for k in feats), (
        "평균만 있는 입력에서 분산/분위수가 나왔다"
    )
    assert not any(k.startswith("en_corr_") for k in feats)


def test_aggregate_across_replicas_reports_between_replica_spread():
    e = _frame_energy_rows("S1")
    per_replica = [
        energy_mod.replica_energy_features(e[e["traj_id"] == t])[0]
        for t in sorted(set(e["traj_id"]))
    ]
    agg = energy_mod.aggregate_replica_energies(per_replica)
    assert agg["en_n_replicas"] == 5
    assert np.isfinite(agg["en_total_score_mean"])
    assert np.isfinite(agg["en_total_score_mean__between_replica_std"])


def test_featurize_reads_energies_when_the_system_has_no_trajectory(tmp_path):
    """★ 회귀 테스트: 이 경로가 깨지면 E4 가 조용히 E2 가 된다."""
    from sedgnn.features.pipeline import FeatureConfig, featurize_system

    pytest.importorskip("rdkit")
    system = pd.Series(
        {
            "system_id": "S1",
            "source": "pdbbind",
            "source_version": "v2020/test",
            "pdb_id": "xxxx",
            "ligand_smiles": "c1ccccc1C(=O)NCCO",
            "ligand_n_heavy_atoms": 12,
            "topology_sha256": "deadbeef",
            "structure_pocket_path": None,
            "structure_ligand_path": None,
            "is_synthetic": True,
        }
    )

    from sedgnn.features.md import Topology

    def _tiny_topology() -> Topology:
        """포켓 원자 6개 + 리간드 원자 4개. 구조 블록이 돌기만 하면 되는 최소 고정물."""
        n_p, n_l = 6, 4
        prot = np.array([[0, 0, 0], [3, 0, 0], [0, 3, 0], [3, 3, 0], [0, 0, 3], [3, 0, 3]], float)
        lig = np.array([[1.5, 1.5, 1.5], [2.5, 1.5, 1.5], [1.5, 2.5, 1.5], [1.5, 1.5, 2.5]], float)
        return Topology(
            elements=np.array(["C", "N", "O", "C", "C", "O", "C", "C", "N", "O"], dtype="<U2"),
            n_protein=n_p,
            n_ligand=n_l,
            residue_index=np.array([1, 1, 1, 2, 2, 2], dtype=int),
            residue_name=np.array(["ALA"] * 3 + ["SER"] * 3, dtype="<U3"),
            protein_is_donor=np.array([0, 1, 0, 0, 0, 1], dtype=bool),
            protein_is_acceptor=np.array([0, 1, 1, 0, 0, 1], dtype=bool),
            protein_is_backbone=np.array([1, 1, 1, 1, 1, 1], dtype=bool),
            ligand_is_donor=np.array([0, 0, 1, 1], dtype=bool),
            ligand_is_acceptor=np.array([0, 0, 1, 1], dtype=bool),
            ligand_bond_index=np.array([[0, 1], [0, 2], [0, 3]], dtype=np.int32),
            ligand_partial_charge=None,
            charges_verified=False,
            reference_coords=np.vstack([prot, lig]),
        )

    class _NoTrajectoryAdapter:
        """구조는 있고 궤적만 없는 어댑터 — AI3 를 쓸 때의 실제 상황."""

        def load_topology(self, row):
            return _tiny_topology()

        def trajectory_readers(self, sid, trajs):
            return iter(())

    tables = {
        "systems": pd.DataFrame([system]),
        "trajectories": schema.empty_table("trajectories"),
        "frames": schema.empty_table("frames"),
        "frame_energies": _frame_energy_rows("S1"),
    }
    out = featurize_system(
        system, _NoTrajectoryAdapter(), tables, FeatureConfig(write_graphs=False), tmp_path
    )
    row, meta = out["row"], out["meta"]

    assert row["has_energy"] is True, "궤적이 없다고 에너지를 버리면 안 된다"
    assert row["has_md"] is False, "궤적이 없으므로 MD 블록은 없어야 한다"
    assert row["energy_level_frame"] == 1.0
    assert np.isfinite(row["en_total_score_mean"])
    assert row["en_n_replicas"] == 5
    assert any(k.startswith("en_corr_") for k in row), "프레임 시계열이면 성분 간 상관이 나와야 한다"
    # ★ MD 프레임에 맞췄다고 주장하면 안 된다
    assert all(not b.get("aligned_to_md_frames", False) for b in meta["blocks"]["energy"])
    assert all(not b.get("has_trajectory") for b in meta["blocks"]["energy"])

    # 대조: 에너지 테이블을 비우면 같은 시스템이 has_energy=False 로 나와야 한다
    tables_no_e = {**tables, "frame_energies": schema.empty_table("frame_energies")}
    bare = featurize_system(
        system, _NoTrajectoryAdapter(), tables_no_e, FeatureConfig(write_graphs=False), tmp_path
    )["row"]
    assert bare["has_energy"] is False
    assert not any(k.startswith("en_") for k in bare), "에너지가 없는데 en_ 열이 생겼다"
