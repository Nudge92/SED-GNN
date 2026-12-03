"""The pair-selection prefilter, and reading two PDBbind sets under one index.

Two properties are pinned here.

**A prefilter may not decide anything.** It chooses which pairs get aligned;
identity, coverage and alignment length still come from our own aligner, so a
pair BLAST proposes is not thereby a homolog, and a pair it drops is a *missed*
homolog that must be reported, not an answer.

**A pair table is tied to the prefilter that built it.** The alignment cache key
excludes the identity/coverage thresholds on purpose (they are reapplied on
load, so a threshold sweep is free), but the prefilter changes which rows the
table *contains*. Serving a prefiltered table to a run that asked for a complete
one would silently under-merge protein clusters.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from sedgnn.data import schema
from sedgnn.data.blast_prefilter import blast_available, blast_candidate_pairs
from sedgnn.data.protein_clusters import ProteinClusterConfig, build_protein_groups

needs_blast = pytest.mark.skipif(not blast_available(), reason="blastp/makeblastdb not on PATH")

# lysozyme-like and HIV-protease-like fragments: A and B are one mutation apart,
# C is unrelated to both.
SEQ_A = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHS"
SEQ_B = SEQ_A[:-1] + "W"
SEQ_C = "PLVTIKIGGQLKEALLDTGADDTVLEEMNLPGRWKPKMIGGIGGFIKVRQYDQIPVEICGHKAIGTVLVGPT"


def _systems(ids) -> pd.DataFrame:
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


# --------------------------------------------------------------------- prefilter
@needs_blast
def test_blast_proposes_the_homologous_pair():
    """Recall is the only property asked of the prefilter.

    At the settings we actually use (evalue 1000, word threshold 9) blastp also
    proposes unrelated pairs, and that is fine: a proposed pair only buys an
    alignment, and the alignment then rejects it. Asserting precision here
    would be asserting the wrong thing -- and it would push the settings back
    towards the stock ones, whose measured recall is 0.910 rather than 0.954.
    """
    pairs, stats = blast_candidate_pairs([(SEQ_A,), (SEQ_B,), (SEQ_C,)], threads=1)
    assert stats["status"] == "ok"
    assert (0, 1) in pairs, "a one-residue mutant must survive any usable prefilter"
    assert stats["n_all_pairs"] == 3
    # whatever it proposes, the criterion is what decides (see the two tests below)


@needs_blast
def test_blast_backend_reaches_the_same_groups_as_a_complete_alignment(tmp_path):
    seqs = {"A": {"A": SEQ_A}, "B": {"A": SEQ_B}, "C": {"A": SEQ_C}}
    systems = _systems(seqs)
    full = build_protein_groups(
        systems, seqs, ProteinClusterConfig(prefilter_backend="none"), cache_path=tmp_path / "f.parquet"
    )[0]
    fast = build_protein_groups(
        systems, seqs, ProteinClusterConfig(prefilter_backend="blast"), cache_path=tmp_path / "b.parquet"
    )[0]
    # group ids are assigned by size rank, so compare the partition, not labels
    def partition(m):
        out = {}
        for sid, gid in m.items():
            out.setdefault(gid, set()).add(sid)
        return sorted(map(sorted, out.values()))

    assert partition(fast) == partition(full)
    assert partition(full) == [["A", "B"], ["C"]]


@needs_blast
def test_a_pair_the_prefilter_proposes_still_has_to_meet_the_criterion(tmp_path):
    """BLAST reports A-B; a 200-residue floor still refuses to merge them.

    This is the property that makes the prefilter safe to turn on: it can only
    cost recall, never manufacture a group.
    """
    seqs = {"A": {"A": SEQ_A}, "B": {"A": SEQ_B}}
    proposed, _ = blast_candidate_pairs([(SEQ_A,), (SEQ_B,)], threads=1)
    assert (0, 1) in proposed
    mapping, _pairs, stats = build_protein_groups(
        _systems(seqs),
        seqs,
        ProteinClusterConfig(prefilter_backend="blast", min_alignment_length=200),
        cache_path=tmp_path / "b.parquet",
    )
    assert mapping["A"] != mapping["B"]
    assert stats["n_pairs_aligned"] == 1


@needs_blast
def test_an_unmeasured_prefilter_recall_is_reported_as_a_limitation(tmp_path):
    seqs = {"A": {"A": SEQ_A}, "B": {"A": SEQ_B}, "C": {"A": SEQ_C}}
    _m, _p, stats = build_protein_groups(
        _systems(seqs),
        seqs,
        ProteinClusterConfig(prefilter_backend="blast", blast_measured_recall=None),
        cache_path=tmp_path / "b.parquet",
    )
    assert any("recall was NOT measured" in lim for lim in stats["limitations"])


@needs_blast
def test_a_measured_recall_below_one_travels_into_the_limitations_with_its_number(tmp_path):
    seqs = {"A": {"A": SEQ_A}, "B": {"A": SEQ_B}, "C": {"A": SEQ_C}}
    _m, _p, stats = build_protein_groups(
        _systems(seqs),
        seqs,
        ProteinClusterConfig(prefilter_backend="blast", blast_measured_recall=0.910),
        cache_path=tmp_path / "b.parquet",
    )
    text = " ".join(stats["limitations"])
    assert "0.910" in text and "optimistic" in text
    assert "9.0%" in text, "the shortfall must be stated, not left for the reader to compute"


def test_prefilter_backend_is_part_of_the_alignment_cache_key(tmp_path):
    """A table built behind a prefilter must not be served to a complete run."""
    seqs = {"A": {"A": SEQ_A}, "B": {"A": SEQ_B}, "C": {"A": SEQ_C}}
    systems = _systems(seqs)
    cache = tmp_path / "align.parquet"

    _m, _p, st1 = build_protein_groups(
        systems, seqs, ProteinClusterConfig(prefilter_backend="kmer", prefilter_jaccard=0.05), cache_path=cache
    )
    assert st1["alignment_cache"]["status"] == "written"
    _m2, _p2, st2 = build_protein_groups(
        systems, seqs, ProteinClusterConfig(prefilter_backend="none"), cache_path=cache
    )
    assert st2["alignment_cache"]["status"] == "written", (
        "a different prefilter must invalidate the cache; reusing it would hide missing pairs"
    )
    # and the threshold of the kmer prefilter is part of the key too
    _m3, _p3, st3 = build_protein_groups(
        systems, seqs, ProteinClusterConfig(prefilter_backend="kmer", prefilter_jaccard=0.30), cache_path=cache
    )
    assert st3["alignment_cache"]["status"] == "written"


def test_completeness_of_the_pair_table_is_recorded(tmp_path):
    seqs = {"A": {"A": SEQ_A}, "B": {"A": SEQ_B}, "C": {"A": SEQ_C}}
    _m, _p, stats = build_protein_groups(
        _systems(seqs), seqs, ProteinClusterConfig(prefilter_backend="none"), cache_path=tmp_path / "a.parquet"
    )
    assert stats["pair_table_is_complete"] is True


# ------------------------------------------------------------------ two sets
def _fake_pdbbind(root, set_name, ids):
    d = root / set_name
    for pid in ids:
        (d / pid).mkdir(parents=True)
    return d


def test_two_structure_directories_are_read_under_one_index(tmp_path):
    from sedgnn.data.adapters.pdbbind import PdbbindAdapter

    index = tmp_path / "INDEX_general_PL_data.2020"
    index.write_text("# header\n1abc  2.00  2000   5.00  Kd=10uM       // 1abc.pdf (LIG)\n")
    _fake_pdbbind(tmp_path / "refined", "refined-set", ["1abc", "2abc"])
    _fake_pdbbind(tmp_path / "general", "v2020-other-PL", ["3abc", "4abc", "5abc"])

    a = PdbbindAdapter(
        root=tmp_path / "refined",
        index_file=index,
        set_name="refined-set",
        extra_sets=[{"root": tmp_path / "general", "set_name": "v2020-other-PL"}],
    )
    assert a.set_counts == {"refined-set": 2, "v2020-other-PL": 3}
    assert a._paths("1abc")["dir"].parent.name == "refined-set"
    assert a._paths("4abc")["dir"].parent.name == "v2020-other-PL"


def test_a_pdb_id_in_both_sets_is_an_error_not_a_silent_choice(tmp_path):
    from sedgnn.data.adapters.pdbbind import PdbbindAdapter

    index = tmp_path / "idx"
    index.write_text("# header\n")
    _fake_pdbbind(tmp_path / "refined", "refined-set", ["1abc", "2abc"])
    _fake_pdbbind(tmp_path / "general", "v2020-other-PL", ["2abc", "3abc"])

    with pytest.raises(ValueError, match="more than one PDBbind set"):
        PdbbindAdapter(
            root=tmp_path / "refined",
            index_file=index,
            set_name="refined-set",
            extra_sets=[{"root": tmp_path / "general", "set_name": "v2020-other-PL"}],
        )


# ------------------------------------------------- native crash isolation
#
# These two stand-ins must live at module level: a ProcessPoolExecutor pickles
# the callable by reference, and a closure defined inside a test cannot be
# pickled.
def _fake_init(spec):  # the real one would scan the dataset directories
    return None


def _fake_entry(row):
    import os

    if str(row["pdb_id"]).startswith("bad"):
        os._exit(1)  # a native death, not an exception
    return {"system": {"system_id": row["pdb_id"]}, "affinity": {}, "exclusions": []}


def test_a_worker_that_dies_natively_becomes_one_recorded_exclusion(monkeypatch):
    """One entry kills its worker; the batch still returns, minus that entry.

    RDKit's mol2 reader corrupts the heap on a handful of PDBbind general-set
    ligands, and heap corruption cannot be caught with try/except -- it kills
    the process at some later allocation. So the only honest recovery is to read
    entries in workers and bisect a dead batch. This test forces the crash
    rather than waiting to meet one: the stand-in for the bad file is an entry
    whose worker calls ``os._exit``.
    """
    from sedgnn.data.adapters import pdbbind

    monkeypatch.setattr(pdbbind, "_worker_init", _fake_init)
    monkeypatch.setattr(pdbbind, "_worker_entry", _fake_entry)

    batch = [{"pdb_id": p} for p in ("ok1", "ok2", "bad1", "ok3", "ok4", "ok5", "ok6", "ok7")]
    out = pdbbind._resolve_batch({}, batch, workers=4)

    assert len(out) == len(batch), "every entry must be accounted for, crash included"
    kept = sorted(r["system"]["system_id"] for r in out if r["system"] is not None)
    assert kept == ["ok1", "ok2", "ok3", "ok4", "ok5", "ok6", "ok7"]
    crashes = [e for r in out for e in r["exclusions"] if e["reason"] == "native_parser_crash"]
    assert len(crashes) == 1 and crashes[0]["pdb_id"] == "bad1"


def test_crash_isolation_survives_two_bad_entries_in_one_batch(monkeypatch):
    """Bisection has to keep working once a half contains a crash of its own."""
    from sedgnn.data.adapters import pdbbind

    monkeypatch.setattr(pdbbind, "_worker_init", _fake_init)
    monkeypatch.setattr(pdbbind, "_worker_entry", _fake_entry)

    batch = [{"pdb_id": p} for p in ("bad_a", "ok1", "ok2", "ok3", "ok4", "bad_b", "ok5", "ok6")]
    out = pdbbind._resolve_batch({}, batch, workers=4)
    assert len(out) == len(batch)
    assert sorted(r["system"]["system_id"] for r in out if r["system"]) == [
        "ok1", "ok2", "ok3", "ok4", "ok5", "ok6"
    ]
    crashed = sorted(
        e["pdb_id"] for r in out for e in r["exclusions"] if e["reason"] == "native_parser_crash"
    )
    assert crashed == ["bad_a", "bad_b"]


# --------------------------------------------------- real-data regression
@pytest.mark.realdata
def test_the_5000_system_table_is_reproduced_cell_for_cell(tmp_path):
    """A refactor of the reader must not change which complexes are read.

    The 5,000-complex run is the baseline every GNN claim is compared against,
    so if a change to the adapter silently swapped a few complexes, the old
    numbers in PROGRESS.md would stop being reproducible without anything
    failing. This reads the refined set again and compares against the stored
    table: same ids, same order, zero differing cells.

    Skipped unless the dataset and the stored table are both present.
    """
    import os

    root = os.environ.get("SEDGNN_PDBBIND_ROOT")
    index = os.environ.get("SEDGNN_PDBBIND_REFINED_INDEX") or os.environ.get("SEDGNN_PDBBIND_INDEX")
    stored = Path("data/processed/pdbbind_full/systems.parquet")
    if not (root and index and Path(root).exists() and stored.exists()):
        pytest.skip("PDBbind refined copy or the stored 5,000-system table is unavailable")
    if "refined" not in Path(index).name:
        pytest.skip("SEDGNN_PDBBIND_INDEX points at the general index, not the refined one")

    from sedgnn.data.adapters.pdbbind import PdbbindAdapter

    adapter = PdbbindAdapter(root=root, index_file=index, set_name="refined-set")
    fresh = adapter.build_tables(limit=5000, n_workers=4)["systems"]
    old = pd.read_parquet(stored)

    assert list(old["system_id"]) == list(fresh["system_id"])
    cols = [c for c in old.columns if c in fresh.columns]
    diff = (
        old[cols].set_index("system_id").sort_index()
        .compare(fresh[cols].set_index("system_id").sort_index())
    )
    assert diff.shape[0] == 0, f"{diff.shape[0]} complexes changed:\n{diff.head()}"
