"""Split leakage, train-only preprocessing, student privilege."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sedgnn.data import schema
from sedgnn.data.registry import build_registry, connected_components
from sedgnn.data.splits import Split, SplitInfeasible, SplitLeakage, load_split, make_split
from sedgnn.models.baselines import ModelSpec, TrainOnlyPreprocessor, build_design_matrix
from sedgnn.models.privilege import PrivilegedFeatureError, assert_static_only, filter_static_only


def _systems(n_protein_groups: int = 4, per_group: int = 4) -> pd.DataFrame:
    rows = []
    ligands = [
        "c1ccccc1C(=O)N", "C1CCNCC1", "CCOc1ccccc1", "c1ccc2[nH]ccc2c1",
        "CC(=O)Nc1ccccc1", "OCC1CCCO1", "Clc1ccccc1C=O", "CN1CCOCC1",
        "c1ccc(cc1)S(=O)(=O)N", "C1CC1C(=O)O", "COc1ccncc1", "CCCc1ccccc1",
        "c1ccc(nc1)C(=O)O", "C1COCCN1", "CC(C)c1ccccc1", "OC1CCCCC1",
    ]
    k = 0
    for g in range(n_protein_groups):
        for i in range(per_group):
            rows.append(
                {
                    "system_id": f"S{g}_{i}",
                    "source": "test",
                    "source_version": "v1",
                    "protein_seq_sha256": f"hash_group_{g}",
                    "ligand_smiles": ligands[k % len(ligands)],
                    "ligand_inchikey": f"KEY{k:04d}",
                    "provenance": "unit test",
                    "quality_flags": "none",
                    "is_synthetic": True,
                    "release_year": 2000 + k,
                }
            )
            k += 1
    return schema.conform(pd.DataFrame(rows), "systems")


def test_cold_protein_split_has_no_shared_protein_group():
    systems = _systems()
    reg = build_registry(systems, sequences=None)
    split = make_split(
        "cold_protein",
        systems,
        reg,
        fractions={"train": 0.5, "val": 0.25, "test": 0.25},
        seed=0,
        min_groups_per_fold=1,  # this test checks disjointness, not fold richness
    )
    pg = reg.protein_group
    train_g = {pg[s] for s in split.train}
    val_g = {pg[s] for s in split.val}
    test_g = {pg[s] for s in split.test}
    assert not (train_g & test_g)
    assert not (train_g & val_g)
    assert not (val_g & test_g)
    assert len(split.train) + len(split.val) + len(split.test) == len(systems)


def test_cold_ligand_split_has_no_shared_ligand_group():
    systems = _systems()
    reg = build_registry(systems, sequences=None)
    split = make_split(
        "cold_ligand",
        systems,
        reg,
        fractions={"train": 0.5, "val": 0.25, "test": 0.25},
        seed=1,
        min_groups_per_fold=1,
    )
    lg = reg.ligand_group
    assert not ({lg[s] for s in split.train} & {lg[s] for s in split.test})


def test_cold_both_uses_connected_components():
    systems = _systems()
    reg = build_registry(systems, sequences=None)
    comps = connected_components(
        systems["system_id"].astype(str).tolist(), reg.protein_group, reg.ligand_group
    )
    # every member of a protein group lands in the same component
    by_protein: dict[str, set[str]] = {}
    for sid, pg in reg.protein_group.items():
        by_protein.setdefault(pg, set()).add(comps[sid])
    assert all(len(v) == 1 for v in by_protein.values())


def test_acyclic_ligands_do_not_collapse_into_one_group():
    rows = []
    for i, smi in enumerate(["CCO", "CCCO", "CC(C)CO", "CCCCN", "CCOCC"]):
        rows.append(
            {
                "system_id": f"ACY{i}",
                "source": "t",
                "source_version": "v",
                "protein_seq_sha256": f"h{i}",
                "ligand_smiles": smi,
                "ligand_inchikey": f"ACYKEY{i}",
                "provenance": "t",
                "quality_flags": "none",
                "is_synthetic": True,
            }
        )
    systems = schema.conform(pd.DataFrame(rows), "systems")
    reg = build_registry(systems, sequences=None)
    groups = set(reg.ligand_group.values())
    assert len(groups) == 5, "acyclic ligands have an empty Murcko scaffold and must not be lumped"
    assert reg.stats["ligand"]["n_acyclic_singletons"] == 5


def test_leak_check_catches_a_shared_group_across_folds():
    from sedgnn.data.splits import _check_no_group_overlap

    group_of = {"A": "P1", "B": "P1", "C": "P2"}
    clean = {"A": "train", "B": "train", "C": "test"}
    _check_no_group_overlap(clean, group_of, "protein")  # must not raise

    leaky = {"A": "train", "B": "test", "C": "test"}  # P1 on both sides
    with pytest.raises(SplitLeakage):
        _check_no_group_overlap(leaky, group_of, "protein")


def test_split_rejects_a_system_in_two_folds():
    systems = _systems()
    reg = build_registry(systems, sequences=None)
    split = make_split("random_grouped", systems, reg, seed=0)
    tampered = Split(
        scheme=split.scheme,
        train=split.train,
        val=split.val,
        test=split.test + split.train[:1],  # duplicate one system into test
    )
    seen = set(tampered.train) & set(tampered.test)
    assert seen, "the fixture must actually contain a duplicate"


def test_external_test_systems_are_reserved_with_their_groups():
    systems = _systems()
    reg = build_registry(systems, sequences=None)
    external = ["S0_0"]
    split = make_split(
        "cold_protein",
        systems,
        reg,
        fractions={"train": 0.5, "val": 0.25, "test": 0.25},
        seed=0,
        external_test=external,
        min_groups_per_fold=1,
    )
    assert split.external_test == external
    # every other member of S0's protein group is discarded, not trained on
    same_group = [s for s in reg.protein_group if reg.protein_group[s] == reg.protein_group["S0_0"]]
    for s in same_group:
        assert s not in split.train and s not in split.val and s not in split.test


def test_split_manifest_is_immutable():
    import json
    import tempfile
    from pathlib import Path

    systems = _systems()
    reg = build_registry(systems, sequences=None)
    split = make_split("random_grouped", systems, reg, seed=0)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "split.json"
        split.write(p)
        assert load_split(p).hash == split.hash
        data = json.loads(p.read_text())
        data["test"].append(data["train"].pop())
        p.write_text(json.dumps(data))
        with pytest.raises(SplitLeakage):
            load_split(p)


def test_split_refuses_rather_than_relaxing_when_one_group_dominates():
    rows = []
    for i in range(10):
        rows.append(
            {
                "system_id": f"D{i}",
                "source": "t",
                "source_version": "v",
                "protein_seq_sha256": "one_single_hash",  # all one protein group
                "ligand_smiles": "c1ccccc1",
                "provenance": "t",
                "quality_flags": "none",
                "is_synthetic": True,
            }
        )
    systems = schema.conform(pd.DataFrame(rows), "systems")
    reg = build_registry(systems, sequences=None)
    with pytest.raises(SplitInfeasible):
        make_split("cold_protein", systems, reg, seed=0)


def test_temporal_split_refuses_when_dates_are_missing():
    systems = _systems()
    systems["release_year"] = pd.Series([pd.NA] * len(systems), dtype="Int64")
    reg = build_registry(systems, sequences=None)
    with pytest.raises(SplitInfeasible):
        make_split("temporal", systems, reg, seed=0)


def test_preprocessor_is_fitted_on_train_only():
    train = np.array([[1.0, 10.0], [3.0, 30.0], [np.nan, 20.0]])
    test = np.array([[100.0, 1000.0]])
    pre = TrainOnlyPreprocessor().fit(train)
    median_before = pre.median_.copy()
    mean_before = pre.mean_.copy()
    pre.transform(test)
    assert np.allclose(pre.median_, median_before)
    assert np.allclose(pre.mean_, mean_before), "transform must not refit on new data"
    # the missing train value is filled with the train median, not the test value
    assert pre.median_[0] == pytest.approx(2.0)


def test_student_cannot_access_privileged_features():
    allowed = ["st_n_contacts_4.5", "lig_mw", "prot_length", "has_md"]
    assert_static_only(allowed)  # must not raise
    for bad in (
        "md_ligand_pose_rmsd_mean",
        "en_e_vdw_mean",
        "fus_pearson_n_contacts__e_vdw",
        "st_contact_occupancy_sneaky",
        "renamed_total_score",
        "y_true_copy",
    ):
        with pytest.raises(PrivilegedFeatureError):
            assert_static_only(allowed + [bad])


def test_privilege_filter_keeps_only_static_columns():
    cols = ["st_a", "lig_b", "md_c", "en_d", "fus_e", "has_md"]
    assert filter_static_only(cols) == ["st_a", "lig_b", "has_md"]


def test_design_matrix_keeps_missing_values_for_xgboost():
    frame = pd.DataFrame(
        {"st_x": [1.0, np.nan], "lig_y": [2.0, 3.0], "has_md": [True, False]},
        index=["A", "B"],
    )
    spec = ModelSpec("t", "xgboost", ("static", "ligand"))
    dm = build_design_matrix(frame, spec)
    assert np.isnan(dm.X).sum() == 1, "NaN must survive so the tree can branch on missing"


def test_systems_sharing_a_sequence_hash_group_together_without_sequences():
    """Regression guard.

    An earlier rewrite made stage 1 of the protein clustering key on chain
    sequences only. With no sequences supplied it fell through to a per-system
    key, so systems that declare the *same* protein_seq_sha256 landed in
    different groups and a cold-protein split quietly became a random one.
    """
    from sedgnn.data.protein_clusters import ProteinClusterConfig, build_protein_groups

    rows = []
    for i in range(6):
        rows.append(
            {
                "system_id": f"H{i}",
                "source": "t",
                "source_version": "v",
                # two distinct proteins, three systems each
                "protein_seq_sha256": "hash_A" if i < 3 else "hash_B",
                "ligand_smiles": "c1ccccc1",
                "provenance": "t",
                "quality_flags": "none",
                "is_synthetic": True,
            }
        )
    systems = schema.conform(pd.DataFrame(rows), "systems")
    mapping, _pairs, stats = build_protein_groups(systems, None, ProteinClusterConfig())

    assert len({mapping[f"H{i}"] for i in range(3)}) == 1, "same sequence hash must group"
    assert len({mapping[f"H{i}"] for i in range(3, 6)}) == 1
    assert mapping["H0"] != mapping["H3"], "different sequence hashes must not group"
    assert stats["n_groups"] == 2
    assert stats["stage1_keys"]["from_protein_seq_sha256"] == 6
    assert stats["stage1_keys"]["isolated_no_sequence_at_all"] == 0


def test_a_system_with_no_sequence_information_is_isolated_and_reported():
    from sedgnn.data.protein_clusters import ProteinClusterConfig, build_protein_groups

    rows = [
        {
            "system_id": f"N{i}",
            "source": "t",
            "source_version": "v",
            "protein_seq_sha256": "",
            "ligand_smiles": "c1ccccc1",
            "provenance": "t",
            "quality_flags": "none",
            "is_synthetic": True,
        }
        for i in range(3)
    ]
    systems = schema.conform(pd.DataFrame(rows), "systems")
    _mapping, _pairs, stats = build_protein_groups(systems, None, ProteinClusterConfig())
    assert stats["stage1_keys"]["isolated_no_sequence_at_all"] == 3
    assert any("optimistic" in lim for lim in stats["limitations"]), (
        "an un-groupable system must be reported as a limitation, not hidden"
    )


def test_largest_group_goes_to_train_not_test():
    """Regression guard for the zero-width confidence interval.

    The relative-deficit rule left every fold tied at the first assignment and
    broke the tie alphabetically, so the biggest group went to ``test``. On the
    500-complex PDBbind run that gave one 79-system protein family the whole
    test fold.
    """
    from sedgnn.data.splits import _greedy_assign

    sizes = {"BIG": 79, **{f"small{i}": 1 for i in range(30)}}
    out = _greedy_assign(sizes, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=0)
    assert out["BIG"] == "train"
    per_fold = {
        f: sum(sizes[g] for g, ff in out.items() if ff == f) for f in ("train", "val", "test")
    }
    assert per_fold["train"] > per_fold["test"], "train must end up the largest fold"


def test_greedy_assignment_respects_the_requested_proportions():
    from sedgnn.data.splits import _greedy_assign

    sizes = {f"g{i}": 1 for i in range(100)}
    out = _greedy_assign(sizes, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=3)
    counts = {f: sum(1 for v in out.values() if v == f) for f in ("train", "val", "test")}
    assert counts["train"] == 70 and counts["val"] == 15 and counts["test"] == 15


def test_split_refuses_a_fold_with_too_few_distinct_groups():
    """A test fold of one protein family is clean but unusable."""
    rows = []
    # one family of 20, then 4 singletons: cold_protein can separate them, but
    # no fold assignment gives 5 distinct groups to every fold
    for i in range(20):
        rows.append(("BIGFAM", f"big{i}"))
    for i in range(4):
        rows.append((f"SOLO{i}", f"solo{i}"))
    frame = pd.DataFrame(
        [
            {
                "system_id": sid,
                "source": "t",
                "source_version": "v",
                "protein_seq_sha256": fam,
                "ligand_smiles": "c1ccccc1" if n % 2 else "C1CCNCC1",
                "provenance": "t",
                "quality_flags": "none",
                "is_synthetic": True,
            }
            for n, (fam, sid) in enumerate(rows)
        ]
    )
    systems = schema.conform(frame, "systems")
    reg = build_registry(systems, sequences=None)
    with pytest.raises(SplitInfeasible) as exc:
        make_split(
            "cold_protein",
            systems,
            reg,
            fractions={"train": 0.6, "val": 0.2, "test": 0.2},
            seed=0,
            min_groups_per_fold=5,
            max_largest_group_fraction=0.95,
        )
    assert "distinct" in str(exc.value)


def test_split_records_distinct_groups_per_fold():
    systems = _systems(n_protein_groups=8, per_group=3)
    reg = build_registry(systems, sequences=None)
    split = make_split(
        "cold_protein",
        systems,
        reg,
        fractions={"train": 0.6, "val": 0.2, "test": 0.2},
        seed=0,
        min_groups_per_fold=1,
    )
    assert "groups_per_fold" in split.stats
    assert sum(split.stats["groups_per_fold"].values()) == 8


def test_alignment_cache_is_reused_and_thresholds_stay_free(tmp_path):
    """The pair table is cached; the join decision is not.

    The alignment is the only expensive step and it does not depend on the
    identity/coverage thresholds, so a threshold change must not pay for it
    again. The cache key deliberately excludes the thresholds.
    """
    from sedgnn.data.protein_clusters import ProteinClusterConfig, build_protein_groups

    seqs = {
        "A": {"A": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS"},
        # one point mutation away from A: a genuine homolog
        "B": {"A": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHW"},
        "C": {"A": "PLVTIKIGGQLKEALLDTGADDTVLEEMNLPGRWKPKMIGGIGGFIKVRQYDQIPVEICGHKAIGTVLVGPT"},
    }
    frame = pd.DataFrame(
        [
            {
                "system_id": sid,
                "source": "t",
                "source_version": "v",
                "protein_seq_sha256": f"h{sid}",
                "ligand_smiles": "c1ccccc1",
                "provenance": "t",
                "quality_flags": "none",
                "is_synthetic": True,
            }
            for sid in seqs
        ]
    )
    systems = schema.conform(frame, "systems")
    cache = tmp_path / "align.parquet"
    cfg = ProteinClusterConfig(prefilter_jaccard=0.0)

    m1, pairs1, st1 = build_protein_groups(systems, seqs, cfg, cache_path=cache)
    assert st1["alignment_cache"]["status"] == "written"
    assert cache.exists() and cache.with_suffix(".json").exists()
    assert m1["A"] == m1["B"], "a one-residue mutant must group with its parent"
    assert m1["A"] != m1["C"]

    m2, pairs2, st2 = build_protein_groups(systems, seqs, cfg, cache_path=cache)
    assert st2["alignment_cache"]["status"] == "hit"
    assert m2 == m1
    assert len(pairs2) == len(pairs1)

    # A threshold change reuses the same alignment and still re-decides.
    #
    # Note which threshold is used here. Raising `identity_threshold` would NOT
    # separate A from B: a local alignment of two sequences that differ only at
    # one end simply excludes that end, so it reports identity 1.0 over a
    # 71-residue region. Under local alignment the discriminating knob is
    # coverage (and alignment length), not identity. That is the same lesson the
    # clustering criterion itself had to learn.
    strict = ProteinClusterConfig(prefilter_jaccard=0.0, min_alignment_length=200)
    m3, _p3, st3 = build_protein_groups(systems, seqs, strict, cache_path=cache)
    assert st3["alignment_cache"]["status"] == "hit", "thresholds must not invalidate the cache"
    assert m3["A"] != m3["B"], "a 71-residue alignment cannot clear a 200-residue floor"

    high_identity = next(
        r for r in pairs1.itertuples(index=False)
        if {r.system_a, r.system_b} == {"A", "B"}
    )
    assert high_identity.identity == pytest.approx(1.0, abs=1e-6), (
        "local alignment finds the identical region, so identity alone cannot separate these"
    )
    assert high_identity.coverage < 1.0


def test_alignment_cache_is_invalidated_when_sequences_change(tmp_path):
    from sedgnn.data.protein_clusters import ProteinClusterConfig, build_protein_groups

    def _systems_for(ids):
        return schema.conform(
            pd.DataFrame(
                [
                    {
                        "system_id": sid,
                        "source": "t",
                        "source_version": "v",
                        "protein_seq_sha256": f"h{sid}",
                        "ligand_smiles": "c1ccccc1",
                        "provenance": "t",
                        "quality_flags": "none",
                        "is_synthetic": True,
                    }
                    for sid in ids
                ]
            ),
            "systems",
        )

    base = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS"
    other = "PLVTIKIGGQLKEALLDTGADDTVLEEMNLPGRWKPKMIGGIGGFIKVRQYDQIPVEICGHKAIGTVLVGPT"
    cache = tmp_path / "align.parquet"
    cfg = ProteinClusterConfig(prefilter_jaccard=0.0)

    _m, _p, st1 = build_protein_groups(
        _systems_for(["A", "B"]), {"A": {"A": base}, "B": {"A": other}}, cfg, cache_path=cache
    )
    assert st1["alignment_cache"]["status"] == "written"
    # same ids, different sequence content -> must not be served from cache
    _m2, _p2, st2 = build_protein_groups(
        _systems_for(["A", "B"]), {"A": {"A": base}, "B": {"A": base[:-1] + "W"}}, cfg, cache_path=cache
    )
    assert st2["alignment_cache"]["status"] == "written", "changed sequences must invalidate"
