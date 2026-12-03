"""The join contract: frame identity, topology mismatch, mean-only energies."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sedgnn.common.hashing import topology_hash
from sedgnn.data import schema
from sedgnn.data.join import audit_joins
from sedgnn.features import energy as energy_mod


def test_frame_uid_embeds_the_source_so_two_sources_cannot_collide():
    a = schema.frame_uid("misato", "SYS1", schema.traj_id("misato", "SYS1", "R1"), "R1", 3)
    b = schema.frame_uid("plas", "SYS1", schema.traj_id("plas", "SYS1", "R1"), "R1", 3)
    assert a != b
    assert schema.parse_frame_uid(a)["source"] == "misato"
    assert schema.parse_frame_uid(b)["frame_index"] == 3


def test_frame_uid_rejects_a_traj_id_from_another_source():
    foreign = schema.traj_id("plas", "SYS1", "R1")
    with pytest.raises(schema.SchemaError):
        schema.frame_uid("misato", "SYS1", foreign, "R1", 0)


def test_frames_table_rejects_an_inconsistent_frame_uid():
    tid = schema.traj_id("src", "S1", "R1")
    frames = pd.DataFrame(
        {
            "frame_uid": [f"{tid}#0"],
            "traj_id": [tid],
            "system_id": ["S1"],
            "source": ["src"],
            "replica_id": ["R1"],
            "frame_index": [1],  # says 1 but the uid says 0
            "time_ps": [0.0],
            "is_synthetic": [True],
        }
    )
    with pytest.raises(schema.SchemaError):
        schema.validate_frames(schema.conform(frames, "frames"))


def test_mean_only_energy_rows_may_not_carry_a_frame_uid():
    tid = schema.traj_id("src", "S1", "R1")
    rows = pd.DataFrame(
        {
            "frame_uid": [f"{tid}#0"],
            "traj_id": [tid],
            "system_id": ["S1"],
            "source": ["src"],
            "replica_id": ["R1"],
            "frame_index": [None],
            "level": ["replica"],
            "e_vdw": [-10.0],
            "protocol": ["p"],
            "units_raw": ["kcal/mol"],
            "is_synthetic": [True],
        }
    )
    with pytest.raises(schema.SchemaError):
        schema.validate_energies(schema.conform(rows, "frame_energies"))


def _mean_only_rows() -> pd.DataFrame:
    tid = schema.traj_id("src", "S1", "R1")
    return schema.conform(
        pd.DataFrame(
            {
                "frame_uid": [None],
                "traj_id": [tid],
                "system_id": ["S1"],
                "source": ["src"],
                "replica_id": ["R1"],
                "frame_index": [None],
                "level": ["replica"],
                "e_vdw": [-12.0],
                "e_elec": [-30.0],
                "g_polar": [20.0],
                "g_nonpolar": [-2.0],
                "total_score": [-24.0],
                "protocol": ["means_only"],
                "units_raw": ["kcal/mol"],
                "total_includes_entropy": [False],
                "is_synthetic": [True],
            }
        ),
        "frame_energies",
    )


def test_mean_only_energy_cannot_yield_a_variance_or_a_quantile():
    feats, meta = energy_mod.replica_energy_features(_mean_only_rows())
    assert meta["level"] == "replica"
    assert feats["en_e_vdw_mean"] == pytest.approx(-12.0)
    for forbidden in ("en_e_vdw_std", "en_e_vdw_q10", "en_e_vdw_q90", "en_e_vdw_median"):
        assert forbidden not in feats, f"{forbidden} was invented from a single mean"
    assert not any(k.startswith("en_corr_") for k in feats), "no covariance from means"
    assert feats["en_level_is_frame"] == 0.0


def test_frame_level_energies_must_match_the_md_frames_by_uid():
    tid = schema.traj_id("src", "S1", "R1")
    rows = schema.conform(
        pd.DataFrame(
            {
                "frame_uid": [f"{tid}#{i}" for i in range(6)],
                "traj_id": [tid] * 6,
                "system_id": ["S1"] * 6,
                "source": ["src"] * 6,
                "replica_id": ["R1"] * 6,
                "frame_index": list(range(6)),
                "level": ["frame"] * 6,
                "e_vdw": np.linspace(-10, -5, 6),
                "e_elec": np.linspace(-30, -20, 6),
                "g_polar": np.linspace(15, 20, 6),
                "g_nonpolar": np.linspace(-3, -1, 6),
                "total_score": np.linspace(-28, -6, 6),
                "protocol": ["p"] * 6,
                "units_raw": ["kcal/mol"] * 6,
                "total_includes_entropy": [False] * 6,
                "is_synthetic": [True] * 6,
            }
        ),
        "frame_energies",
    )
    feats, meta = energy_mod.replica_energy_features(
        rows, frame_uids_in_use=[f"{tid}#{i}" for i in (0, 2, 4)]
    )
    assert meta["n_rows_used"] == 3
    assert meta["aligned_to_md_frames"] is True
    assert "en_e_vdw_std" in feats, "a real frame series does have a spread"

    # frames from another trajectory must not be accepted by position
    other = schema.traj_id("src", "S1", "R2")
    with pytest.raises(energy_mod.EnergyJoinError):
        energy_mod.replica_energy_features(rows, frame_uids_in_use=[f"{other}#{i}" for i in range(6)])


def test_unit_guessing_is_refused():
    rows = _mean_only_rows().drop(columns=["units_raw"])
    with pytest.raises(energy_mod.EnergyJoinError):
        energy_mod.normalize_units(rows)


def test_kilojoule_input_is_converted_not_assumed():
    rows = _mean_only_rows()
    rows["units_raw"] = "kJ/mol"
    feats, _ = energy_mod.replica_energy_features(rows)
    assert feats["en_e_vdw_mean"] == pytest.approx(-12.0 / 4.184)


def test_audit_flags_a_topology_mismatch():
    systems = schema.conform(
        pd.DataFrame(
            {
                "system_id": ["S1"],
                "source": ["src"],
                "source_version": ["v1"],
                "protein_seq_sha256": ["abc"],
                "ligand_smiles": ["CCO"],
                "topology_sha256": [topology_hash(["C", "C", "O"], [(0, 1), (1, 2)])],
                "provenance": ["test"],
                "quality_flags": ["none"],
                "is_synthetic": [True],
            }
        ),
        "systems",
    )
    tid = schema.traj_id("src", "S1", "R1")
    trajs = schema.conform(
        pd.DataFrame(
            {
                "traj_id": [tid],
                "system_id": ["S1"],
                "source": ["src"],
                "source_version": ["v1"],
                "replica_id": ["R1"],
                "n_frames": [10],
                "frame_selection": ["all"],
                "topology_sha256": [topology_hash(["C", "O"], [(0, 1)])],  # different
                "is_synthetic": [True],
            }
        ),
        "trajectories",
    )
    out = audit_joins(
        {
            "systems": systems,
            "trajectories": trajs,
            "frames": schema.empty_table("frames"),
            "frame_energies": schema.empty_table("frame_energies"),
        }
    )
    assert out["summary"]["n_rejected"] >= 1
    reasons = out["table"]["reason"].tolist()
    assert any("topology hash differs" in r for r in reasons)


def test_audit_records_two_sources_on_one_pdb_as_separate_ensembles():
    systems = schema.conform(
        pd.DataFrame(
            {
                "system_id": ["A", "B"],
                "source": ["misato", "plas"],
                "source_version": ["v1", "v1"],
                "pdb_id": ["1abc", "1abc"],
                "protein_seq_sha256": ["h", "h"],
                "ligand_smiles": ["CCO", "CCO"],
                "provenance": ["t", "t"],
                "quality_flags": ["none", "none"],
                "is_synthetic": [True, True],
            }
        ),
        "systems",
    )
    trajs = schema.conform(
        pd.DataFrame(
            {
                "traj_id": [schema.traj_id("misato", "A", "R1"), schema.traj_id("plas", "B", "R1")],
                "system_id": ["A", "B"],
                "source": ["misato", "plas"],
                "source_version": ["v1", "v1"],
                "replica_id": ["R1", "R1"],
                "n_frames": [10, 10],
                "frame_selection": ["all", "all"],
                "is_synthetic": [True, True],
            }
        ),
        "trajectories",
    )
    out = audit_joins(
        {
            "systems": systems,
            "trajectories": trajs,
            "frames": schema.empty_table("frames"),
            "frame_energies": schema.empty_table("frame_energies"),
        }
    )
    cross = out["table"][out["table"]["relation"] == "cross_source_trajectory"]
    assert len(cross) == 1
    assert cross.iloc[0]["status"] == "not_joined_by_design"
    assert int(cross.iloc[0]["n_joined"]) == 0


# ──────────────────────────────────────────────────────────────────────────
# ★ 캐시 파일명 충돌 (2026-11-30 추가)
#
# featurize 는 시스템마다 `cache/{safe_name(system_id)}.json` 을 쓴다.
# safe_name 은 단사가 아니다 — 'A&B' 와 'A B' 가 둘 다 'A_B' 가 된다.
# 충돌하면 한 시스템의 피처가 다른 시스템의 것을 **조용히 덮어쓴다.**
# PDBbind v2020 18,308개에서는 충돌 0건이었지만(실측) 그것은 이 데이터의
# 성질이고 보장이 아니다. 그래서 featurize 가 시작할 때 센다.
# ──────────────────────────────────────────────────────────────────────────


def test_safe_name_is_not_injective_so_featurize_must_check():
    """safe_name 이 왜 위험한지부터 고정한다 — 이게 깨지면 아래 가드는 불필요해진다."""
    from sedgnn.common.io import safe_name

    assert safe_name("x:A&B") == safe_name("x:A B")      # 둘 다 x_A_B
    assert safe_name("x:A/B") == safe_name("x:A|B")      # 둘 다 x_A__B
    # 실제 데이터에 있는 모양들은 서로 구별된다
    assert safe_name("pdbbind:4a50:DQ6/DQ7") != safe_name("pdbbind:3hzy:KDA&KDO")


def test_featurize_refuses_colliding_cache_names(tmp_path):
    """★ 충돌하는 system_id 를 주면 조용히 덮어쓰지 말고 멈춰야 한다."""
    import pandas as pd
    import pytest

    from sedgnn.features.pipeline import featurize

    systems = pd.DataFrame([
        {"system_id": "pdbbind:1abc:A&B", "source": "pdbbind", "pdb_id": "1abc",
         "ligand_smiles": "CCO", "ligand_comp_id": "LIG"},
        {"system_id": "pdbbind:1abc:A B", "source": "pdbbind", "pdb_id": "1abc",
         "ligand_smiles": "CCO", "ligand_comp_id": "LIG"},
    ])
    with pytest.raises(ValueError, match="충돌"):
        featurize({"systems": systems}, None, tmp_path)


def test_featurize_accepts_distinct_cache_names(tmp_path):
    """음성 대조 — 충돌이 없으면 이 가드에서 멈추지 않는다."""
    import pandas as pd
    import pytest

    from sedgnn.features.pipeline import featurize

    systems = pd.DataFrame([
        {"system_id": "pdbbind:1abc:A/B", "source": "pdbbind", "pdb_id": "1abc",
         "ligand_smiles": "CCO", "ligand_comp_id": "LIG"},
        {"system_id": "pdbbind:1abc:C&D", "source": "pdbbind", "pdb_id": "1abc",
         "ligand_smiles": "CCO", "ligand_comp_id": "LIG"},
    ])
    # adapter=None 이면 구조를 못 읽어 시스템마다 실패한다 → RuntimeError.
    # 보는 것은 "충돌 가드가 아니라 어댑터에서 멈췄는가" 다 — 즉 가드를 통과했다.
    with pytest.raises(RuntimeError, match="no rows"):
        featurize({"systems": systems}, None, tmp_path)
    recorded = (tmp_path / "errors.jsonl").read_text().strip().splitlines()
    assert len(recorded) == 2, recorded
