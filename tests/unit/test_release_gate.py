"""The release gate must be able to fail.

A gate that passes a clean tree tells you nothing on its own: a scanner that
silently reads no files passes too. So each check is given a planted violation
and has to catch it, and then an innocent lookalike it must not flag.

The planted fixtures live in tmp_path; ``verify_release.ROOT`` is pointed at it.
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import pandas as pd
import pytest

GATE = pathlib.Path(__file__).resolve().parents[2] / "tools/verify_release.py"


@pytest.fixture()
def gate(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("verify_release", GATE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["verify_release"] = mod
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    return mod


def run(mod, fn):
    return fn(mod.files())


# ------------------------------------------------------------ positive controls
def test_catches_machine_local_path(gate, tmp_path):
    (tmp_path / "a.py").write_text("ROOT = '/home/someone/Project/sedgnn'\n")
    assert run(gate, gate.check_paths), "a home-directory path went unnoticed"


def test_catches_credential(gate, tmp_path):
    (tmp_path / "b.py").write_text("api_key = 'AKIAIOSFODNN7EXAMPLE'\n")
    assert run(gate, gate.check_secrets)


def test_catches_email(gate, tmp_path):
    (tmp_path / "c.md").write_text("contact: someone@somewhere.org\n")
    assert run(gate, gate.check_pii)


def test_catches_labels_with_identifier(gate, tmp_path):
    pd.DataFrame({"system_id": [f"pdbbind:1ab{i}:LIG" for i in range(25)],
                  "y_true": [5.0 + i * 0.1 for i in range(25)]}
                 ).to_csv(tmp_path / "d.csv", index=False)
    hits = run(gate, gate.check_restricted)
    assert hits and "identifier" in hits[0][1]


def test_catches_labels_without_identifier(gate, tmp_path):
    """Anonymisation is not permission: a bare value column still fails."""
    pd.DataFrame({"y_true": [5.0 + i * 0.1 for i in range(25)]}
                 ).to_csv(tmp_path / "e.csv", index=False)
    hits = run(gate, gate.check_restricted)
    assert hits and "row order" in hits[0][1]


def test_catches_parquet(gate, tmp_path):
    (tmp_path / "f.parquet").write_bytes(b"PAR1whatever")
    assert run(gate, gate.check_restricted)


def test_catches_label_in_prose(gate, tmp_path):
    (tmp_path / "g.md").write_text("PDB code 1k1i binds at 6.5784.\n")
    assert run(gate, gate.check_restricted)


def test_catches_large_file(gate, tmp_path):
    (tmp_path / "big.csv").write_bytes(b"x" * (gate.MAX_FILE_BYTES + 1))
    assert run(gate, gate.check_sizes)


def test_catches_dead_link(gate, tmp_path):
    (tmp_path / "README.md").write_text("see [this](nowhere.md)\n")
    assert run(gate, gate.check_links)


def test_catches_vendored_copyright(gate, tmp_path):
    (tmp_path / "h.py").write_text("# Copyright (c) 2019 Someone Else\n")
    assert run(gate, gate.check_code_licence)


# ------------------------------------------------------------ negative controls
def test_aggregate_table_is_not_flagged(gate, tmp_path):
    """Counts, means and intervals are publishable and must pass."""
    pd.DataFrame({"model": ["a", "b"], "mae": [1.2, 1.3],
                  "ci_low": [1.0, 1.1], "n_systems": [107, 107]}
                 ).to_csv(tmp_path / "scores.csv", index=False)
    assert not run(gate, gate.check_restricted)


def test_prediction_line_is_not_flagged(gate, tmp_path):
    """A model's own output beside a PDB code is not a measurement."""
    (tmp_path / "i.md").write_text(
        "predicted pKd for 1k1i: 6.0585 (in_training_set=False)\n")
    assert not run(gate, gate.check_restricted)


def test_aggregate_prose_is_not_flagged(gate, tmp_path):
    (tmp_path / "j.md").write_text(
        "external MAE 1.2366 over 107 systems, median |error| 1.1074\n")
    assert not run(gate, gate.check_restricted)


# ------------------------------- the rules an audit added after the first pass
def test_catches_per_fold_label_extrema(gate, tmp_path):
    """A fold's min and max pKd are two complexes' measurements, not summaries."""
    pd.DataFrame({"fold": ["train", "test"], "size": [2410, 757],
                  "mean": [5.85, 5.60], "min": [0.96, 1.30],
                  "max": [15.22, 13.0]}).to_csv(tmp_path / "pkd_label_by_fold.csv",
                                                index=False)
    hits = run(gate, gate.check_restricted)
    assert hits and "extremum" in hits[0][1]


def test_similarity_max_is_not_flagged(gate, tmp_path):
    """max Tanimoto lives in a column called max too; flagging it trains the
    reader to ignore the check."""
    pd.DataFrame({"fold": ["test", "external_test"], "n": [757, 107],
                  "median": [0.65, 0.28], "max": [1.0, 0.83]}
                 ).to_csv(tmp_path / "ligand_tanimoto_summary.csv", index=False)
    assert not run(gate, gate.check_restricted)


def test_catches_measurement_inside_a_cell(gate, tmp_path):
    """The column-name rule does not see free text inside a cell."""
    pd.DataFrame({"note": ["scan hit: 1a28 reported at 7.174"]}
                 ).to_csv(tmp_path / "scan.csv", index=False)
    assert run(gate, gate.check_restricted)


def test_ec_number_in_an_identifier_is_not_a_measurement(gate, tmp_path):
    """pdbbind:6a73:3.2.1.17 holds an EC number, not a pKd."""
    pd.DataFrame({"external": ["pdbbind:6miv:JU1"],
                  "other": ["pdbbind:6a73:3.2.1.17"],
                  "identity": [0.42]}).to_csv(tmp_path / "violations.csv", index=False)
    assert not run(gate, gate.check_restricted)


def test_catches_session_scratch_path(gate, tmp_path):
    """/tmp/claude-1000/-home-user-... carries the username past the home rule."""
    (tmp_path / "k.py").write_text(
        "OUT = '/tmp/claude-1000/-home-someone-Project-x/abc/scratchpad/out.csv'\n")
    assert run(gate, gate.check_paths)


# ------------------------------------- the rule the PDBbind+ licence added (2.4)
def test_catches_entry_enumeration_without_any_value(gate, tmp_path):
    """Derived data: a membership list is restricted even with no measurement."""
    pd.DataFrame({"system_id": [f"pdbbind:1a{i:02d}:LIG" for i in range(25)],
                  "fold": ["train"] * 25}).to_csv(tmp_path / "split.csv", index=False)
    hits = run(gate, gate.check_entry_lists)
    assert hits and "enumerates 25" in hits[0][1]


def test_catches_entry_enumeration_in_json(gate, tmp_path):
    (tmp_path / "manifest.json").write_text(
        '{"train": [' + ", ".join(f'"pdbbind:2b{i:02d}:XYZ"' for i in range(30)) + "]}")
    assert run(gate, gate.check_entry_lists)


def test_catches_per_entry_array(gate, tmp_path):
    """No identifier in it, so the identifier count cannot see it."""
    (tmp_path / "labels_protein.npy").write_bytes(b"\x93NUMPY fake")
    assert run(gate, gate.check_entry_lists)


def test_a_few_quoted_entries_are_not_a_list(gate, tmp_path):
    """Documents cite examples; flagging them trains the reader to ignore this."""
    (tmp_path / "notes.md").write_text(
        "The worked example is pdbbind:1k1i:FD1; the covalent case that motivated\n"
        "the 1.85 A cut was pdbbind:4bkt:QD0, and pdbbind:6i5j:11-mer sits at\n"
        "identity 1.0 against it.\n")
    assert not run(gate, gate.check_entry_lists)


def test_pairwise_table_is_counted_by_entries_not_rows(gate, tmp_path):
    """40 rows naming the same 4 entries is 4 entries' worth of exposure."""
    a = ["pdbbind:1abc:AAA", "pdbbind:2def:BBB"] * 20
    b = ["pdbbind:3ghi:CCC", "pdbbind:4jkl:DDD"] * 20
    pd.DataFrame({"system_a": a, "system_b": b,
                  "identity": [0.42] * 40}).to_csv(tmp_path / "pairs.csv", index=False)
    assert not run(gate, gate.check_entry_lists)


# ------------------------------- the rule that nearly cost the data/ module
def test_catches_unanchored_directory_rule(gate, tmp_path):
    """A bare `data/` also matches src/<pkg>/data/, and git drops it silently."""
    (tmp_path / ".gitignore").write_text(
        "data/\nartifacts/\n*.parquet\n*.joblib\n__pycache__/\n")
    (tmp_path / "src" / "pkg" / "data").mkdir(parents=True)
    (tmp_path / "src" / "pkg" / "data" / "registry.py").write_text("x = 1\n")
    hits = run(gate, gate.check_gitignore)
    assert any("anchor it" in h[1] for h in hits)


def test_anchored_rule_is_accepted(gate, tmp_path):
    (tmp_path / ".gitignore").write_text(
        "/data/\n/artifacts/\n*.parquet\n*.joblib\n__pycache__/\n")
    (tmp_path / "src" / "pkg" / "data").mkdir(parents=True)
    (tmp_path / "src" / "pkg" / "data" / "registry.py").write_text("x = 1\n")
    hits = run(gate, gate.check_gitignore)
    assert not [h for h in hits if "anchor it" in h[1]]
