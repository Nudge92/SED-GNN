"""External evaluation sets: identifiers only, never the benchmark's files."""

from __future__ import annotations

import pandas as pd
import pytest

from sedgnn.data import schema
from sedgnn.data.external import (
    ExternalSet,
    crosscheck_affinities,
    load_casf_coreset,
    load_external,
    load_pdb_id_list,
    resolve_system_ids,
)

CORESET_TEXT = """#code   resl     year    logKa    Ka           target
4llx    1.75     2014    2.89     Ki=1300uM    1
5c28    1.56     2015    5.66     Ki=2.2uM     1
3uuo    2.11     2012    7.96     Ki=11nM      2
garbage line that should be skipped
1a30    2.00     1998    6.00     Kd=1uM       3
"""


def _systems() -> pd.DataFrame:
    rows = [
        {"system_id": "pdbbind:1a30:X", "pdb_id": "1a30"},
        {"system_id": "pdbbind:1a30:Y", "pdb_id": "1a30"},   # second ligand instance
        {"system_id": "pdbbind:5c28:A", "pdb_id": "5c28"},
        {"system_id": "pdbbind:9zzz:A", "pdb_id": "9zzz"},   # not in the core set
    ]
    frame = pd.DataFrame(
        [
            {
                **r,
                "source": "pdbbind",
                "source_version": "v2020",
                "protein_seq_sha256": f"h{i}",
                "ligand_smiles": "c1ccccc1",
                "provenance": "t",
                "quality_flags": "none",
                "is_synthetic": False,
            }
            for i, r in enumerate(rows)
        ]
    )
    return schema.conform(frame, "systems")


def test_casf_coreset_parses_and_skips_bad_lines(tmp_path):
    p = tmp_path / "CoreSet.dat"
    p.write_text(CORESET_TEXT)
    ext = load_casf_coreset(p)
    assert ext.pdb_ids == ["1a30", "3uuo", "4llx", "5c28"]
    assert any("unparsed_line" in n for n in ext.notes)
    row = ext.reference.set_index("pdb_id").loc["3uuo"]
    assert row["reference_endpoint"] == "pKi"
    assert row["reference_p_from_token"] == pytest.approx(7.959, abs=1e-3)


def test_benchmark_token_parse_matches_its_own_log_column(tmp_path):
    """A check on our parser: CASF's logKa should equal our -log10 of its Ka."""
    p = tmp_path / "CoreSet.dat"
    p.write_text(CORESET_TEXT)
    ext = load_casf_coreset(p)
    ref = ext.reference.dropna(subset=["reference_p_from_token"])
    delta = (ref["reference_p_value"] - ref["reference_p_from_token"]).abs()
    assert float(delta.max()) < 0.02, "our token parse disagrees with the benchmark's own column"


def test_every_ligand_instance_of_a_reserved_structure_is_reserved(tmp_path):
    p = tmp_path / "CoreSet.dat"
    p.write_text(CORESET_TEXT)
    ext = load_casf_coreset(p)
    got = resolve_system_ids(ext, _systems())
    assert got["system_ids"] == ["pdbbind:1a30:X", "pdbbind:1a30:Y", "pdbbind:5c28:A"]
    assert got["n_matched_pdb_ids"] == 2
    assert set(got["missing_pdb_ids"]) == {"3uuo", "4llx"}


def test_plain_id_list_with_comments(tmp_path):
    p = tmp_path / "ids.txt"
    p.write_text("1a30\n# a comment\n5c28  extra text\nnot_an_id\n\n")
    ext = load_pdb_id_list(p)
    assert ext.pdb_ids == ["1a30", "5c28"]
    assert any("not_a_pdb_id" in n for n in ext.notes)


def test_load_external_refuses_two_sources_at_once(tmp_path):
    p = tmp_path / "ids.txt"
    p.write_text("1a30\n")
    with pytest.raises(ValueError):
        load_external({"pdb_id_file": str(p), "pdb_ids": ["5c28"]})
    assert load_external({}) is None
    assert load_external({"pdb_ids": ["1a30", "zzzz!"]}).pdb_ids == ["1a30"]


def test_affinity_crosscheck_reports_disagreement_without_resolving_it(tmp_path):
    p = tmp_path / "CoreSet.dat"
    p.write_text(CORESET_TEXT)
    ext = load_casf_coreset(p)
    affinity = schema.conform(
        pd.DataFrame(
            [
                # agrees with the benchmark
                {
                    "assay_id": "a1",
                    "system_id": "pdbbind:1a30:X",
                    "endpoint": "pKd",
                    "value": 6.00,
                    "unit": "-log10(M) [pKd]",
                    "relation": "=",
                    "relation_space": "p_value",
                    "source": "pdbbind",
                    "temperature_assumed": False,
                    "is_synthetic": False,
                },
                # disagrees by 1.5 log units
                {
                    "assay_id": "a2",
                    "system_id": "pdbbind:5c28:A",
                    "endpoint": "pKi",
                    "value": 7.16,
                    "unit": "-log10(M) [pKi]",
                    "relation": "=",
                    "relation_space": "p_value",
                    "source": "pdbbind",
                    "temperature_assumed": False,
                    "is_synthetic": False,
                },
            ]
        ),
        "affinity",
    )
    out = crosscheck_affinities(ext, affinity, _systems())
    assert out["n_compared"] == 2
    assert out["n_disagree"] == 1
    assert out["max_abs_delta"] == pytest.approx(1.5, abs=0.01)
    assert out["disagreements"][0]["pdb_id"] == "5c28"
