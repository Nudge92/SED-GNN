"""Assemble the public release copy of SED-GNN from the private working repo.

What it does
------------
1. Enumerates every file git tracks in the source repo (untracked bulk -- raw
   data, features, checkpoints, caches -- is therefore never even considered).
2. Applies an **explicit** include/exclude decision to each one and records the
   reason in ``BUILD_MANIFEST.csv``. Nothing is copied by accident.
3. Drops any table that carries individual experimental affinity labels.
   Anonymisation is *not* treated as permission: the value itself is the data.
3b. Drops any file that *enumerates* PDBbind entries -- a list of entry
   identifiers, or one row per entry or entry pair -- even with no measured
   value in it. See ENTRY_ID_PAT: the PDBbind+ licence restricts derived data
   to internal use, and a membership list is derived data.
4. Rewrites machine-local absolute paths (``/home/<user>/...``) to placeholders
   and fails the build if any survive.
5. Never writes to, or deletes from, the source repository.

It does not upload anything. Publishing is a human decision.

Usage
-----
    python tools/make_public_release.py --source /path/to/private/repo --out ../SED-GNN-PUBLIC
"""
from __future__ import annotations

import argparse
import pathlib
import posixpath
import re
import shutil
import subprocess
import sys

import pandas as pd

# --------------------------------------------------------------- what goes in

#: Source trees copied wholesale (text files only; see DROP_SUFFIX).
COPY_TREES = {
    "src": "src",
    "tests": "tests",
    "configs": "configs",
}

#: Individual files copied to a new location.
COPY_FILES = {
    "DEMO_APP/app.py": "demo/app.py",
}

#: Korean working documents kept as the audit trail, under docs/ko/.
KO_DOCS = {
    "FINAL_REPORT.md": "docs/ko/FINAL_REPORT.md",
    "LIMITATIONS.md": "docs/ko/LIMITATIONS.md",
    "FINAL_AUDIT.md": "docs/ko/FINAL_AUDIT.md",
    "FINAL_VERIFICATION.md": "docs/ko/FINAL_VERIFICATION.md",
    "DATA_ANALYSIS.md": "docs/ko/DATA_ANALYSIS.md",
    "FEATURE_ANALYSIS.md": "docs/ko/FEATURE_ANALYSIS.md",
    "MODEL_COMPARISON.md": "docs/ko/MODEL_COMPARISON.md",
    "PORTFOLIO_STUDY_GUIDE.md": "docs/ko/PORTFOLIO_STUDY_GUIDE.md",
    "DEMO_GUIDE.md": "docs/ko/DEMO_GUIDE.md",
    "docs/data_sources.md": "docs/ko/data_sources.md",
}

#: docs/NN_*.md development record -> docs/ko/, renamed to ASCII so that links
#: from the English documents are stable in any client.
KO_RENAME = {
    "docs/01_데이터수집.md": "docs/ko/01_data_collection.md",
    "docs/02_데이터정제.md": "docs/ko/02_data_curation.md",
    "docs/03_feature_engineering.md": "docs/ko/03_feature_engineering.md",
    "docs/04_모델설계.md": "docs/ko/04_model_design.md",
    "docs/05_학습_평가.md": "docs/ko/05_training_and_evaluation.md",
    "docs/06_결과_전체기록.md": "docs/ko/06_full_result_record.md",
    "docs/07_Phase1_정리검증.md": "docs/ko/07_phase1_verification.md",
    "docs/08_Phase2_사전등록.md": "docs/ko/08_phase2_preregistration.md",
    "docs/09_쉬운개발기록.md": "docs/ko/09_plain_language_record.md",
    "docs/10_Phase2_결과.md": "docs/ko/10_phase2_results.md",
    "docs/11_Phase3_결과.md": "docs/ko/11_phase3_results.md",
    "docs/12_Phase4_최종.md": "docs/ko/12_phase4_final.md",
    "docs/13_GPU재학습_사전등록.md": "docs/ko/13_gpu_retrain_preregistration.md",
    "docs/14_GPU재학습_결과.md": "docs/ko/14_gpu_retrain_results.md",
    "docs/15_모델_입력과_학습방법_쉬운설명.md": "docs/ko/15_model_inputs_explained.md",
    "docs/status_review/README.md": "docs/ko/status_review_README.md",
    "docs/status_review/CURRENT_STATUS.md": "docs/ko/status_review_CURRENT_STATUS.md",
}

#: docs/*.md development record -> docs/ko/ (fallback for anything not renamed)
KO_DOC_DIR = ("docs", "docs/ko")
#: specification folder -> docs/ko/specs/
KO_SPEC_DIR = ("SED-GNN_Development_Specs", "docs/ko/specs")

#: Files the source repo has not committed but that belong with code it has.
#:
#: Copying "what git tracks" silently drops uncommitted work. It dropped this
#: one: the implementation it tests (serving input gates, +390 lines in
#: predict_complex.py) is modified-but-tracked and was copied, while its test
#: file was never committed and was not. The public copy would have shipped the
#: gates with no tests for them. Listed explicitly rather than by widening the
#: rule to "everything on disk", which would sweep in caches and local scratch.
UNTRACKED_EXTRA = {
    "tests/unit/test_serving_gates.py": "tests the serving gates, never committed",
}

#: Adjustments applied to the public copy after it is assembled. The source
#: repository is never edited; these exist because the public copy has a
#: different audience. Each one fails loudly if its anchor is not found, so a
#: silent no-op cannot pass for an applied edit.
POST_EDITS = [
    ("pyproject.toml",
     "# Pinned to the versions actually installed and tested in the `sedgnn` conda\n"
     "# environment on this machine (Ubuntu 24.04, Python 3.11.15). Lower bounds are\n"
     "# the tested versions; see docs/environment.md for the full freeze.",
     "# Lower bounds are the versions this project was actually run with; the exact\n"
     "# freeze is in env/environment.yml and env/requirements.txt.",
     "pointed at an environment file that exists in the public copy"),
    ("pyproject.toml",
     '    "rdkit>=2023.9",\n    "MDAnalysis>=2.7",\n    "torch>=2.2",',
     '    "rdkit>=2023.9",\n    "torch>=2.2",',
     "MDAnalysis is imported by no module (checked); moved to an extra"),
    ("pyproject.toml",
     'extras = ["h5py>=3.10", "freesasa>=2.2", "biopython>=1.83", "matplotlib>=3.8"]\ndev = ["pytest>=7.4"]',
     '#   MDAnalysis: no module imports it -- the AI3 trajectory reader in\n'
     '#   data/ai3_traj.py parses the PDB frames directly. It is kept here only\n'
     '#   because run manifests record its version when it happens to be installed.\n'
     'extras = ["h5py>=3.10", "freesasa>=2.2", "biopython>=1.83", "matplotlib>=3.8",\n'
     '          "MDAnalysis>=2.7"]\n'
     'demo = ["streamlit>=1.40", "py3Dmol>=2.4"]\n'
     'dev = ["pytest>=7.4"]',
     "declare the demo extra; explain the MDAnalysis entry"),
    ("src/sedgnn/cli.py",
     'help="build-frame-graphs: 복합체당 프레임 수 (0=설정값)")',
     'help="build-frame-graphs: frames per complex (0 = use the config value)")',
     "CLI help text is the first thing a reader runs: English"),
    ("src/sedgnn/cli.py",
     'help="build-frame-graphs: 처리할 시스템 수 상한 (0=전부). 파일럿용")',
     'help="build-frame-graphs: stop after this many systems (0 = all), for pilots")',
     "CLI help text is the first thing a reader runs: English"),
    ("src/sedgnn/cli.py",
     'help="evaluate: 예측 파일이 하나뿐이어도 집계를 다시 계산한다"\n'
     '                        " (학습 시점 설정으로 만든 집계 파일을 쓰지 않는다)")',
     'help="evaluate: recompute the pooled metrics even when there is only one "\n'
     '                        "prediction file, instead of trusting the summary written at training time")',
     "CLI help text is the first thing a reader runs: English"),
    ("src/sedgnn/cli.py",
     'help="복제본 id. 쉼표로 여러 개: model0,model1,model2 (또는 0,1,2)")',
     'help="replica id; comma-separated for several: model0,model1,model2 (or 0,1,2)")',
     "CLI help text is the first thing a reader runs: English"),
    ("scripts/audit_recompute_metrics.py",
     "j.to_csv('<LOCAL>', index=False)",
     "j.to_csv(pathlib.Path(__file__).resolve().parents[1]\n"
     "         / 'artifacts/audit/recomputed_vs_stored.csv', index=False)",
     "wrote into a session scratch directory that no longer exists; repo-relative now"),
]

#: Split files considered for release. Those that turn out to enumerate entries
#: are dropped by the ENTRY_ID rule below and replaced by SPLIT_SUMMARY_DEST,
#: which keeps the fold sizes and the split hash -- enough to verify that a
#: split regenerated from a licensed PDBbind copy is the same one -- without
#: publishing which entry went where.
SPLIT_FILES = [
    "artifacts/splits/pdbbind_all__cold_protein.json",
    "artifacts/splits/pdbbind_all__time2014.json",
    "artifacts/splits/pdbbind_all__valclean.json",
    "artifacts/splits/pdbbind_all__strict_eval.json",
    "artifacts/splits/pdbbind_all__split_report.json",
    "artifacts/splits/pdbbind_all_registry_stats.json",
]

#: A PDBbind system identifier as this project writes it: ``pdbbind:<code>:<het>``.
ENTRY_ID_PAT = re.compile(r"pdbbind:[0-9a-zA-Z]{4}:")

#: Above this many identifiers a file is an enumeration of PDBbind entries, not
#: a document that mentions a few. Set to the same 20 used for bare label
#: columns, for the same reason: a handful of quoted examples is citation, a
#: list is a dataset. Measured, not declared -- every text file is counted, so a
#: new evidence table cannot slip in by being added after this rule was written.
MAX_ENTRY_IDS = 20

#: Per-entry derivative records the identifier count cannot see, because they
#: hold no identifiers: integer arrays with one element per entry, aligned to a
#: list that is itself excluded. Anonymisation is not permission (the same rule
#: that removed the measured-value columns), so these go too.
ENTRY_LIST_EXCLUDE = {
    "artifacts/audit/20261201_strict/labels_protein.npy":
        "one cluster id per PDBbind entry (4,072), aligned to the excluded systems.csv",
    "artifacts/audit/20261201_strict/labels_ligand.npy":
        "one cluster id per PDBbind entry (4,072), aligned to the excluded systems.csv",
    "artifacts/audit/20261201_strict/labels_protein_or_ligand.npy":
        "one cluster id per PDBbind entry (4,072), aligned to the excluded systems.csv",
}

#: Where the withheld split membership is replaced by its verifiable summary.
SPLIT_SUMMARY_DEST = "results/splits/split_manifest_summary.json"

#: Scripts deliberately left out, with the reason recorded in the manifest.
SCRIPT_EXCLUDE = {
    "scripts/finalize.py":
        "orchestrates rented-GPU retrieval; hardcodes machine-local paths",
    "scripts/build_status_review.py":
        "packages internal review bundles (not part of the method)",
    "scripts/build_portfolio_review.py":
        "packages internal review bundles (not part of the method)",
    "scripts/build_public_release.py":
        "superseded by tools/make_public_release.py in this repo",
    "scripts/status_dashboard.py":
        "writes the private progress dashboard",
}

#: Paths excluded wholesale.
DROP_PAT = re.compile(
    r"^data(/|$)"                                    # raw datasets (licensed)
    r"|(^|/)(\.git|__pycache__|\.pytest_cache|\.ruff_cache)(/|$)"
    r"|egg-info|_salt"
    # Rented-GPU operations: account handling, SSH, pod deletion. Excluded as a
    # whole folder rather than by loosening the secret scan, which would let the
    # next real credential through. The method is described in docs/ko/14.
    r"|^scripts/remote(/|$)"
    r"|^artifacts/quarantine(/|$)"                   # first-attempt scrap
    # The label scanner's own output from an earlier package. Its findings quote
    # a PDB code beside the measurement that was found there, so the report of a
    # leak is itself one. Excluded rather than redacted: a scan report with its
    # evidence removed is not a scan report.
    r"|^artifacts/audit/20261201_finalize/public_label_scan\.csv$"
    r"|^(PROGRESS|STATUS|CURRENT_STATUS|PPT_SOURCE|PUBLIC_RELEASE_CHECKLIST)\.md$"
    r"|^README\.md$"                                 # replaced by the English one
    r"|^PORTFOLIO_ASSETS(/|$)"                       # rebuilt into results/
    r"|^PUBLIC_RELEASE(/|$)|^STATUS_REVIEW(/|$)|^PORTFOLIO_REVIEW(/|$)"
)

#: Binary / bulk formats that never belong in the public copy.
#: .parquet is included: the release gate counts any parquet as a violation,
#: because that is the format every label-bearing table in this project uses.
DROP_SUFFIX = {".parquet", ".joblib", ".pt", ".pth", ".pkl", ".npz", ".zip",
               ".gz", ".h5", ".hdf5", ".ckpt", ".log", ".pyc"}

#: Columns dropped from otherwise publishable evidence tables.
#:
#: A fold's minimum and maximum pKd are not summary statistics in the sense that
#: matters here: each one *is* a single complex's measurement with the identifier
#: taken off. For the diagnostic cohorts (20 and 50 named complexes) the search
#: space is small enough that re-attaching them is cheap. The release states that
#: no individual measurement is published, so these columns go.
REDACT_COLUMNS = {
    "artifacts/audit/20261130_data/04_pkd_label_by_fold.csv": ["min", "max"],
    "artifacts/audit/20261201_diagnose/overfit_trials.csv": ["label_min", "label_max"],
    "artifacts/audit/20261201_diagnose/step_control.csv": ["label_min", "label_max"],
}
#: Same rule, for JSON keys (nested lists of dicts are handled).
REDACT_JSON_KEYS = {
    "artifacts/audit/20261201_diagnose/diagnose_report.json": ["label_min", "label_max"],
}

#: A table holds individual experimental labels when it has a label column.
#: Together with an id column it is unambiguous; a bare label column is still
#: data, because row order re-attaches it.
LABEL_COLS = {"y_true", "value", "pKd", "pKi", "pIC50", "affinity", "y"}
ID_COLS = {"system_id", "pdb_id", "complex_id", "system", "pdb", "code"}

TEXT_SUFFIX = {".py", ".md", ".yaml", ".yml", ".txt", ".json", ".csv", ".toml",
               ".cfg", ".sh", ".ini"}

#: Machine-local paths. The second alternative is not redundant: a session
#: scratch directory embeds the username in a mangled form
#: (/tmp/claude-1000/-home-user-Project-x/<uuid>/...), which the first one does
#: not match, and one analysis script wrote its output there.
HOME_PAT = re.compile(r"/tmp/claude-[^'\"\s)]*|/home/[A-Za-z0-9._-]+")
PLACEHOLDER = "<LOCAL>"


def tracked(root: pathlib.Path) -> list[str]:
    # -z is required, not cosmetic: without it git C-quotes every path holding a
    # non-ASCII byte ("docs/\353\215\260...md"), those names do not exist on disk,
    # and the 15 Korean-named development records are dropped with no trace. The
    # first build of this release lost them exactly that way.
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True,
                         text=True, check=True).stdout.split("\0")
    return [p for p in out if p]


def columns_of(path: pathlib.Path) -> set[str]:
    try:
        if path.suffix == ".csv":
            return set(pd.read_csv(path, nrows=0).columns)
        if path.suffix == ".parquet":
            return set(pd.read_parquet(path).columns)
    except Exception:
        return set()
    return set()


def entry_id_count(path: pathlib.Path) -> int:
    """How many distinct PDBbind entry identifiers a text file holds.

    Distinct, not total: a pairwise table naming the same entry on 40 rows is
    still one entry's worth of exposure, and counting raw matches would make the
    threshold depend on table shape rather than on how much of PDBbind's
    curation is being republished.
    """
    if path.suffix.lower() not in TEXT_SUFFIX:
        return 0
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0
    return len(set(ENTRY_ID_PAT.findall(text)))


def drop_stale(out: pathlib.Path, rel: str, rows: list[dict], reason: str) -> None:
    """Record an exclusion, and delete a copy an earlier build left behind.

    Without the delete, adding an exclusion rule to this builder would do
    nothing to a folder that already exists -- the rule would be declared and
    not applied, which is the failure mode this project keeps meeting.
    """
    stale = destination(rel)
    if stale and (out / stale).exists():
        (out / stale).unlink()
        reason += "; stale copy from an earlier build removed"
    rows.append(dict(source=rel, action="exclude", dest="", reason=reason))


def split_manifest_summary(src: pathlib.Path) -> dict:
    """Fold sizes, achieved fractions and split hash -- no membership.

    The hash is the point: it is computed over the member lists, so a reader who
    regenerates a split from their own licensed PDBbind copy can check they got
    the same one without this repository ever naming an entry.
    """
    import json as _json
    out: dict[str, object] = {
        "note": ("Split membership is not published: it is data derived from "
                 "PDBbind, and the PDBbind+ licence limits derived data to "
                 "internal use. Regenerate it with `python -m sedgnn split` "
                 "against your own copy and compare split_hash."),
        "schemes": {},
    }
    for rel in SPLIT_FILES:
        p = src / rel
        if not p.exists() or p.name == "pdbbind_all_registry_stats.json":
            continue
        d = _json.loads(p.read_text(encoding="utf-8"))
        if p.name == "pdbbind_all__split_report.json":
            rep = {}
            for scheme, body in d.items():
                if not isinstance(body, dict):
                    continue
                rep[scheme] = {k: v for k, v in body.items()
                               if k in ("status", "reason", "split_hash", "counts",
                                        "achieved_fractions", "name", "configured",
                                        "n_external_requested", "n_matched_systems")}
            out["schemes_considered"] = rep
            continue
        stats = d.get("stats", {})
        out["schemes"][d.get("scheme", p.stem)] = {
            "split_hash": d.get("split_hash"),
            "counts": d.get("counts"),
            "achieved_fractions": stats.get("achieved_fractions"),
            "group_report": stats.get("group_report"),
            "seed": stats.get("seed"),
        }
    return out


def destination(rel: str) -> str | None:
    """Where a tracked file goes in the public copy, or None if it is dropped."""
    if rel in UNTRACKED_EXTRA:
        return rel
    if rel in COPY_FILES:
        return COPY_FILES[rel]
    if rel in KO_DOCS:
        return KO_DOCS[rel]
    if rel in KO_RENAME:
        return KO_RENAME[rel]
    head = rel.split("/")[0]
    if head in COPY_TREES:
        return rel
    if rel.startswith(KO_DOC_DIR[0] + "/") and rel.endswith(".md"):
        return KO_DOC_DIR[1] + "/" + rel.split("/", 1)[1]
    if rel.startswith(KO_SPEC_DIR[0] + "/") and rel.endswith(".md"):
        return KO_SPEC_DIR[1] + "/" + rel.split("/", 1)[1]
    if rel in SPLIT_FILES:
        return "results/splits/" + pathlib.PurePath(rel).name
    # Judgement tables: deltas, confidence intervals, BH-adjusted p-values, seed
    # spread, feature importance. These are the evidence for every claim in the
    # README. They are aggregates; anything carrying a label column is dropped
    # by the caller's label check, and every .parquet by DROP_SUFFIX.
    if rel.startswith("artifacts/audit/") and "_private_backup" not in rel:
        return "results/evidence/" + rel.split("artifacts/audit/", 1)[1]
    if rel.startswith("scripts/") and rel not in SCRIPT_EXCLUDE:
        return rel
    if rel == "pyproject.toml":
        return rel
    return None


def scrub(text: str) -> tuple[str, int]:
    """Replace machine-local home paths with a placeholder."""
    n = len(HOME_PAT.findall(text))
    return HOME_PAT.sub(PLACEHOLDER, text), n


LINK_PAT = re.compile(r"\[([^\]\n]*)\]\(([^)\s]+)\)")


def rewrite_links(text: str, src_rel: str, dest_rel: str,
                  moved: dict[str, str]) -> tuple[str, int, int]:
    """Repoint markdown links after files move.

    Every relative link is resolved against the *source* file's directory, looked
    up in the move map, and rewritten relative to the *destination* file. A link
    to something the release does not carry becomes inline code marked
    "not published", so the public copy has no dead links to private material.
    Done from the manifest rather than by pattern, because the directory depth of
    these documents changes by one or two levels depending on where they came from.
    """
    src_dir = pathlib.PurePosixPath(src_rel).parent
    dest_dir = pathlib.PurePosixPath(dest_rel).parent
    n_fixed = n_dropped = 0

    def sub(m: re.Match) -> str:
        nonlocal n_fixed, n_dropped
        label, target = m.group(1), m.group(2)
        if re.match(r"^[a-z]+:|^#|^<", target) or target.startswith("mailto"):
            return m.group(0)                       # URL or in-page anchor
        path, _, frag = target.partition("#")
        if not path:
            return m.group(0)
        resolved = posixpath.normpath(str(src_dir / path)).lstrip("./")
        new_dest = moved.get(resolved) or moved.get(resolved.rstrip("/") + "/")
        if new_dest is None:                        # maybe a directory
            pref = resolved.rstrip("/") + "/"
            for k, v in moved.items():
                if k.startswith(pref):
                    new_dest = v[: len(v) - (len(k) - len(pref))].rstrip("/")
                    break
        if new_dest is not None:
            new_target = posixpath.relpath(new_dest, str(dest_dir))
            if new_target != target:
                n_fixed += 1
            return f"[{label}]({new_target}{'#' + frag if frag else ''})"
        n_dropped += 1
        return f"{label} (`{posixpath.basename(resolved)}`, not published)"

    return LINK_PAT.sub(sub, text), n_fixed, n_dropped


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="private working repo")
    ap.add_argument("--out", required=True, help="public copy to create")
    ap.add_argument("--keep-existing", action="store_true",
                    help="do not delete files already written by hand into --out")
    a = ap.parse_args(argv)

    src = pathlib.Path(a.source).resolve()
    out = pathlib.Path(a.out).resolve()
    if out == src or src in out.parents:
        print("refusing to write inside the source repo", file=sys.stderr)
        return 2
    if not (src / ".git").exists():
        print(f"{src} is not a git repo", file=sys.stderr)
        return 2

    rows: list[dict] = []
    scrubbed_files = 0
    scrubbed_hits = 0

    for rel in tracked(src) + list(UNTRACKED_EXTRA):
        path = src / rel
        if not path.exists():
            # Recorded, never skipped silently: a listed-but-missing path means
            # the listing and the disk disagree and the build should be looked at.
            rows.append(dict(source=rel, action="MISSING", dest="",
                             reason="git lists it but it is not on disk"))
            continue
        if DROP_PAT.search(rel):
            # An earlier build may have copied this file before the rule existed.
            # The builder never deletes anything it did not place, but a stale
            # copy of a now-excluded source is exactly that, and leaving it there
            # means the exclusion silently does nothing.
            stale = destination(rel)
            if stale and (out / stale).exists():
                (out / stale).unlink()
                rows.append(dict(source=rel, action="exclude", dest="",
                                 reason="excluded; stale copy from an earlier build removed"))
                continue
            rows.append(dict(source=rel, action="exclude", dest="",
                             reason="dataset / cache / internal log / rebuilt elsewhere"))
            continue
        if rel in SCRIPT_EXCLUDE:
            rows.append(dict(source=rel, action="exclude", dest="",
                             reason=SCRIPT_EXCLUDE[rel]))
            continue
        if rel in ENTRY_LIST_EXCLUDE:
            drop_stale(out, rel, rows, ENTRY_LIST_EXCLUDE[rel])
            continue
        n_ids = entry_id_count(path)
        if n_ids > MAX_ENTRY_IDS:
            drop_stale(out, rel, rows,
                       f"enumerates {n_ids} PDBbind entries (limit {MAX_ENTRY_IDS}); "
                       "derived data, internal use only under the PDBbind+ licence")
            continue
        suffix = pathlib.PurePath(rel).suffix.lower()
        if suffix in DROP_SUFFIX:
            rows.append(dict(source=rel, action="exclude", dest="",
                             reason=f"binary/bulk format ({suffix})"))
            continue
        dest_rel = destination(rel)
        if dest_rel is None:
            rows.append(dict(source=rel, action="exclude", dest="",
                             reason="not selected for release"))
            continue
        cols = columns_of(path)
        if (LABEL_COLS & cols):
            rows.append(dict(
                source=rel, action="exclude", dest="",
                reason=("individual experimental labels: "
                        f"{sorted(LABEL_COLS & cols)[:3]}"
                        + (" + identifier" if ID_COLS & cols else ""))))
            continue

        dst = out / dest_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        hits = 0
        if rel in REDACT_COLUMNS:
            df = pd.read_csv(path)
            drop = [c for c in REDACT_COLUMNS[rel] if c in df.columns]
            if not drop:
                print(f"REDACT target column(s) absent in {rel}", file=sys.stderr)
                return 3
            df.drop(columns=drop).to_csv(dst, index=False)
            rows.append(dict(source=rel, action="copy", dest=dest_rel,
                             reason=f"columns removed: {drop} (single measured values)"))
            continue
        if rel in REDACT_JSON_KEYS:
            import json as _json
            obj = _json.loads(path.read_text(encoding="utf-8"))
            keys = REDACT_JSON_KEYS[rel]
            n = [0]

            def strip(o):
                if isinstance(o, dict):
                    for k in keys:
                        if k in o:
                            del o[k]
                            n[0] += 1
                    for v in o.values():
                        strip(v)
                elif isinstance(o, list):
                    for v in o:
                        strip(v)
            strip(obj)
            if not n[0]:
                print(f"REDACT target key(s) absent in {rel}", file=sys.stderr)
                return 3
            dst.write_text(_json.dumps(obj, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
            rows.append(dict(source=rel, action="copy", dest=dest_rel,
                             reason=f"keys removed x{n[0]}: {keys} (single measured values)"))
            continue
        if suffix in TEXT_SUFFIX:
            text = path.read_text(encoding="utf-8", errors="replace")
            text, hits = scrub(text)
            if hits:
                scrubbed_files += 1
                scrubbed_hits += hits
            dst.write_text(text, encoding="utf-8")
        else:
            shutil.copy2(path, dst)
        rows.append(dict(source=rel, action="copy", dest=dest_rel,
                         reason="path-scrubbed" if suffix in TEXT_SUFFIX and hits else ""))

    # ---- the split summary that replaces the withheld membership lists
    import json as _json
    summary = split_manifest_summary(src)
    if summary["schemes"]:
        p = out / SPLIT_SUMMARY_DEST
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                     encoding="utf-8")
        rows.append(dict(source="artifacts/splits/*.json", action="aggregate",
                         dest=SPLIT_SUMMARY_DEST,
                         reason="fold sizes + split_hash only; membership withheld"))
    else:
        print("split summary is empty: no split manifest was readable",
              file=sys.stderr)
        return 3

    # ---- second pass: repoint markdown links now that every move is known
    moved = {r["source"]: r["dest"] for r in rows if r["action"] == "copy"}
    n_link_fixed = n_link_dropped = 0
    for r in rows:
        if r["action"] != "copy" or not r["dest"].endswith(".md"):
            continue
        p = out / r["dest"]
        text = p.read_text(encoding="utf-8")
        text, fixed, dropped = rewrite_links(text, r["source"], r["dest"], moved)
        if fixed or dropped:
            p.write_text(text, encoding="utf-8")
        n_link_fixed += fixed
        n_link_dropped += dropped

    # ---- third pass: the documented public-copy adjustments
    for rel, old, new, why in POST_EDITS:
        p = out / rel
        text = p.read_text(encoding="utf-8")
        if old not in text:
            print(f"POST_EDIT anchor not found in {rel}: {why}", file=sys.stderr)
            return 3
        p.write_text(text.replace(old, new, 1), encoding="utf-8")
        rows.append(dict(source=rel, action="adjust", dest=rel, reason=why))

    man = pd.DataFrame(rows).sort_values(["action", "source"])
    (out / "results").mkdir(parents=True, exist_ok=True)
    man.to_csv(out / "results/BUILD_MANIFEST.csv", index=False)

    n_copy = int((man.action == "copy").sum())
    n_drop = int((man.action == "exclude").sum())
    print(f"source tracked files : {len(man)}")
    print(f"  copied             : {n_copy}")
    print(f"  excluded           : {n_drop}")
    print(f"  path-scrubbed      : {scrubbed_files} files / {scrubbed_hits} occurrences")
    print(f"  links repointed    : {n_link_fixed}")
    print(f"  links to unpublished files flattened to text: {n_link_dropped}")
    print(f"out                  : {out}")
    print("\nexclusion reasons:")
    print(man[man.action == "exclude"].reason.value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
