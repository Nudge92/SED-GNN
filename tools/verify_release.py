"""Release gate for this repository: ten checks, non-zero exit on any failure.

Run it on the tree as it stands, not on the builder's report:

    python tools/verify_release.py            # exit 1 if anything fails
    python tools/verify_release.py --json     # machine-readable

Why it exists separately from tools/make_public_release.py
----------------------------------------------------------
The builder reports what it *intended* to do. A missed path or a loose condition
produces the same clean report as a correct build, so this script reads only the
finished tree and counts again. The label logic is the strict one:

    Removing the identifier does not make the measurement redistributable.

A value column with no identifier still fails, because row order re-attaches it.

Exceptions are listed by path with a reason rather than by loosening a pattern.
Loosening a pattern is how the next real secret gets through.
"""
from __future__ import annotations

import argparse
import io
import json
import pathlib
import re
import subprocess
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]

# --- 1. machine-local paths -------------------------------------------------
HOME_PAT = re.compile(r"/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/"
                      r"|C:\\\\Users\\\\[A-Za-z0-9._-]+"
                      # Session scratch directories carry the username inside a
                      # mangled path and a session UUID, and the home-directory
                      # pattern does not see them: /tmp/claude-1000/-home-user-…
                      r"|/tmp/claude-[A-Za-z0-9]+/|-home-[a-z0-9]+-[A-Za-z0-9]")

# --- 2. credentials ---------------------------------------------------------
SECRET_PAT = re.compile(
    r"(aws_secret|aws_access_key|api[_-]?key\s*[:=]|secret[_-]?key\s*[:=]"
    r"|password\s*[:=]|BEGIN (RSA|OPENSSH|DSA|EC|PRIVATE)"
    r"|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|xox[baprs]-)", re.I)

# --- 3. personal data -------------------------------------------------------
EMAIL_PAT = re.compile(
    r"[A-Za-z0-9._%+-]+@(?!example\.com|noreply\.)[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
#: allowed with a reason, never by relaxing the pattern above
ALLOWED_EMAILS = {
    # Public contact of the institution that curates the AI3 dataset, printed on
    # the dataset's own pages. It is provenance, not a person's private address.
    "devalab@iiit.ac.in": "AI3 dataset curator contact (attribution)",
    "git@github.com": "git remote example, a service address",
}

# --- 4. restricted data -----------------------------------------------------
LABEL_COLS = {"y_true", "value", "pkd", "pki", "pic50", "affinity", "label",
              "measurement", "exp_value", "experimental",
              # A fold's minimum or maximum label is one complex's measurement
              # with the identifier removed, not a summary statistic. An audit
              # found five folds' worth of them published in an evidence table
              # that passed every other check, because "min" and "max" look
              # like aggregates.
              "min", "max", "label_min", "label_max"}
ID_COLS = {"system_id", "pdb_id", "complex_id", "system", "pdb", "code",
           "system_hash", "id"}
#: A PDB-like token: four characters, first a digit, at least one letter in the
#: rest. Without the letter requirement, "2026", "2016" and page numbers match
#: and the check drowns in false positives.
PDB_TOKEN = re.compile(r"\b[0-9](?=[a-z0-9]{3}\b)(?=[0-9a-z]*[a-z])[a-z0-9]{3}\b",
                       re.I)
DIGIT_ID = re.compile(r"\b[1-9][0-9]{3}\b")
PDB_CONTEXT = re.compile(r"pdb\s*(code|id)|pdbbind|complex", re.I)
#: A pKd-looking number. The guards on both sides matter: without them "3.2"
#: matches inside the EC number "3.2.1.17", which appears in system identifiers
#: and produced a false positive on an identity-audit table.
#: The trailing guard rejects a further ".<digit>" (a version or EC number) but
#: must still allow a sentence-ending period -- "...binds at 6.5784." is exactly
#: the leak this check exists for, and a plain (?![\d.]) silently stopped
#: catching it. The gate's own test caught that regression.
PKD_NUM = re.compile(r"(?<![\d.])(?:[2-9]|1[0-4])\.\d+(?!\.?\d)")
#: Lines that state they are reporting a model output, not a measurement.
PREDICTION_BLOCK = re.compile(r"in_training_set|^\s*prediction\b|\bprediction\s*$",
                              re.M)
PREDICTION_LINE = re.compile(r"in_training_set\s*=\s*False|예측 실행 예시|예측값"
                             r"|predicted|prediction", re.I)
#: Lines carrying aggregate statistics rather than a single measurement.
AGG_HINT = re.compile(r"mae|rmse|mean|median|std|sd\b|ci_|p_bh|spearman|pearson|"
                      r"margin|delta|Δ|마진|중앙값|평균|비율|차이|percentile|"
                      r"bootstrap|identity|tanimoto", re.I)

TEXT_SUFFIX = {".py", ".md", ".yaml", ".yml", ".txt", ".json", ".csv", ".toml",
               ".cfg", ".sh", ".ini", ".gitignore"}
#: Files that define or document the patterns, and so match themselves.
SELF_REFERENTIAL = {
    "tools/verify_release.py": "the scanner itself: it defines the patterns",
    "tools/make_public_release.py": "the builder: it defines the exclusion rules",
    "docs/DATA.md": "documents which patterns the gate looks for",
    "PUBLIC_RELEASE_REPORT.md": "reports what the gate looked for",
    "scripts/check_redistribution.py": "the in-pipeline version of the same check",
    "scripts/verify_public_no_labels.py": "the in-pipeline version of the same check",
    "scripts/build_public_release.py": "the in-pipeline builder",
    # This file holds, as literals, the violations the gate is required to
    # catch -- a fake home path, a fake AWS-shaped key, a fake address. The gate
    # flagged all three on the run that first included it, which is the evidence
    # that these checks read files at all. The exception is by path and carries
    # the cost of not scanning this one file; it is a test module of ~120 lines
    # with no other purpose.
    "tests/unit/test_release_gate.py": "holds the planted violations the gate must catch",
}
#: A PDBbind system identifier, ``pdbbind:<code>:<het>``.
ENTRY_ID_PAT = re.compile(r"pdbbind:[0-9a-zA-Z]{4}:")
#: Above this many *distinct* identifiers in one file, it is an enumeration of
#: PDBbind entries rather than a document quoting a few. The PDBbind+ licence
#: (Art. 2.4) confines derived data to internal use, and a membership list is
#: derived data: the PDB codes are public, but which entries carry a usable
#: uncensored measurement is PDBbind's curation. Distinct, not total, so that a
#: pairwise table is judged by how many entries it exposes, not by its shape.
MAX_ENTRY_IDS = 20

MAX_FILE_BYTES = 2_000_000
MAX_TREE_BYTES = 60_000_000


def files() -> list[pathlib.Path]:
    out = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if (rel.startswith((".git/", "artifacts/", "data/", ".pytest_cache/"))
                or "__pycache__" in rel or rel.endswith(".pyc")
                or ".egg-info" in rel):
            continue
        out.append(p)
    return out


def read_text(p: pathlib.Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


# ---------------------------------------------------------------- the checks
def check_paths(fs):
    bad = []
    for p in fs:
        rel = p.relative_to(ROOT).as_posix()
        if p.suffix.lower() not in TEXT_SUFFIX or rel in SELF_REFERENTIAL:
            continue
        for m in HOME_PAT.finditer(read_text(p)):
            bad.append((rel, f"machine-local path: {m.group()[:24]}…"))
            break
    return bad


def check_secrets(fs):
    bad = []
    for p in fs:
        rel = p.relative_to(ROOT).as_posix()
        if p.suffix.lower() not in TEXT_SUFFIX or rel in SELF_REFERENTIAL:
            continue
        if SECRET_PAT.search(read_text(p)):
            bad.append((rel, "credential-shaped string"))
    return bad


def check_pii(fs):
    bad = []
    for p in fs:
        rel = p.relative_to(ROOT).as_posix()
        if p.suffix.lower() not in TEXT_SUFFIX or rel in SELF_REFERENTIAL:
            continue
        for m in EMAIL_PAT.finditer(read_text(p)):
            if m.group().lower() in ALLOWED_EMAILS:
                continue
            bad.append((rel, f"email address: {m.group()[:4]}…"))
            break
    return bad


def _table_hits(name: str, df: pd.DataFrame):
    cols = {str(c).lower() for c in df.columns}
    ids, labs = ID_COLS & cols, LABEL_COLS & cols
    out = []
    # "min"/"max" is only a measurement when the table is about the label. A
    # maximum Tanimoto similarity lives in a column called max too, and flagging
    # it would teach the next reader to ignore this check.
    extrema = labs & {"min", "max", "label_min", "label_max"}
    if extrema <= {"min", "max"} and not re.search(
            r"pkd|label|affinity|y_true", name + " " + " ".join(sorted(cols)), re.I):
        labs = labs - extrema
        extrema = set()
    if labs and ids:
        out.append(f"identifier {sorted(ids)} + measured value {sorted(labs)}, "
                   f"{len(df)} rows")
    elif extrema:
        out.append(f"per-group extremum column {sorted(extrema)}: each value is "
                   f"one complex's measurement, {len(df)} rows")
    elif labs and len(df) > 20:
        out.append(f"measured-value column {sorted(labs)}, {len(df)} rows "
                   f"(no identifier, but row order re-attaches it)")
    # Free text inside a cell is not covered by the column-name rule. A scan
    # report shipped in an earlier build quoted "<PDB id> ... <pKd>" inside one,
    # which is the pair the column rule exists to stop.
    for c in df.columns:
        if df[c].dtype != object:
            continue
        for cell in df[c].astype(str).head(2000):
            toks, nums = PDB_TOKEN.findall(cell), PKD_NUM.findall(cell)
            if toks and nums and not PREDICTION_LINE.search(cell):
                out.append(f"column {c!r} holds a cell with identifier "
                           f"{toks[:2]} beside a pKd-range number {nums[:2]}")
                break
        if out and out[-1].startswith("column"):
            break
    return out


def _prediction_lines(text: str) -> set[int]:
    lines, out, start = text.splitlines(), set(), None
    for i, line in enumerate(lines, 1):
        if line.lstrip().startswith("```"):
            if start is None:
                start = i
            else:
                if PREDICTION_BLOCK.search("\n".join(lines[start - 1:i])):
                    out.update(range(start, i + 1))
                start = None
    return out


def check_restricted(fs):
    bad = []
    for p in fs:
        rel = p.relative_to(ROOT).as_posix()
        suf = p.suffix.lower()
        if suf == ".parquet":
            bad.append((rel, "parquet file: the format every label-bearing table "
                             "in this project uses"))
            continue
        if rel in SELF_REFERENTIAL:
            continue
        try:
            if suf == ".csv":
                bad += [(rel, h) for h in
                        _table_hits(rel, pd.read_csv(io.StringIO(read_text(p))))]
            elif suf == ".json":
                obj = json.loads(read_text(p))
                if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                    bad += [(rel, h) for h in _table_hits(rel, pd.DataFrame(obj))]
                else:
                    keys = {k.lower() for k in
                            re.findall(r'"([^"]+)"\s*:', json.dumps(obj,
                                                                    ensure_ascii=False))}
                    if (keys & LABEL_COLS) and (keys & ID_COLS):
                        bad.append((rel, f"identifier + measured-value keys: "
                                         f"{sorted(keys & LABEL_COLS)}"))
            elif suf in {".md", ".txt"}:
                text = read_text(p)
                skip = _prediction_lines(text)
                for i, line in enumerate(text.splitlines(), 1):
                    if i in skip or PREDICTION_LINE.search(line) or AGG_HINT.search(line):
                        continue
                    toks = PDB_TOKEN.findall(line)
                    if not toks and PDB_CONTEXT.search(line):
                        toks = DIGIT_ID.findall(line)
                    nums = PKD_NUM.findall(line)
                    if toks and nums:
                        bad.append((rel, f"line {i}: identifier {toks[:2]} beside "
                                         f"a pKd-range number {nums[:2]}"))
                        break
        except pd.errors.EmptyDataError:
            continue
        except Exception as e:                      # never hide a read failure
            bad.append((rel, f"unreadable: {type(e).__name__}: {e}"))
    return bad


def check_entry_lists(fs):
    """No file may enumerate PDBbind entries, even with every value removed."""
    bad = []
    for p in fs:
        rel = p.relative_to(ROOT).as_posix()
        if p.suffix.lower() not in TEXT_SUFFIX or rel in SELF_REFERENTIAL:
            continue
        n = len(set(ENTRY_ID_PAT.findall(read_text(p))))
        if n > MAX_ENTRY_IDS:
            bad.append((rel, f"enumerates {n} PDBbind entries "
                             f"(limit {MAX_ENTRY_IDS}): derived data, internal use only"))
    # The arrays that carry one value per entry without naming any entry.
    for p in fs:
        if p.suffix.lower() == ".npy" and "label" in p.name.lower():
            bad.append((p.relative_to(ROOT).as_posix(),
                        "per-entry array aligned to an entry list"))
    return bad


def check_sizes(fs):
    bad = [(p.relative_to(ROOT).as_posix(),
            f"{p.stat().st_size / 1e6:.1f} MB > {MAX_FILE_BYTES / 1e6:.0f} MB")
           for p in fs if p.stat().st_size > MAX_FILE_BYTES]
    total = sum(p.stat().st_size for p in fs)
    if total > MAX_TREE_BYTES:
        bad.append(("<tree>", f"{total / 1e6:.0f} MB total"))
    return bad


def check_gitignore(fs):
    """.gitignore must cover the restricted formats -- and nothing that is here.

    Checking only that a pattern is *present* is how this repository nearly
    shipped without its `src/sedgnn/data/` module: a bare ``data/`` rule matches
    that directory too, and git drops the files with no error. So the rule is
    read both ways round.
    """
    text = read_text(ROOT / ".gitignore")
    if not text:
        return [(".gitignore", "missing")]
    bad = []
    need = ["data/", "artifacts/", "*.parquet", "*.joblib", "__pycache__/"]
    bad += [(".gitignore", f"does not ignore {n}") for n in need if n not in text]

    # Static: an unanchored directory rule matches at every depth. That is
    # wanted for build caches and wrong for anything else, so the test is not
    # "is it unanchored" but "does a nested directory of that name hold files
    # this release carries" -- which needs no list of blessed rule names.
    release = {q.relative_to(ROOT).as_posix() for q in fs}
    nested = {}
    for q in ROOT.rglob("*"):
        if q.is_dir() and q.parent != ROOT and ".git" not in q.parts:
            pref = q.relative_to(ROOT).as_posix() + "/"
            held = sum(1 for r in release if r.startswith(pref))
            if held:
                nested.setdefault(q.name, []).append((pref, held))
    for line in text.splitlines():
        rule = line.strip()
        if (not rule or rule.startswith("#") or rule.startswith(("/", "!"))
                or not rule.endswith("/") or any(c in rule for c in "*?[")):
            continue
        for pref, held in nested.get(rule.rstrip("/"), []):
            bad.append((".gitignore", f"unanchored rule {rule!r} also matches "
                                      f"{pref}, which holds {held} released "
                                      f"file(s); anchor it as /{rule}"))

    # Dynamic, when this is already a git repository: nothing present is ignored.
    if (ROOT / ".git").exists():
        try:
            out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-o", "-i",
                                  "--exclude-standard", "-z"],
                                 capture_output=True, text=True, check=True).stdout
            release = {q.relative_to(ROOT).as_posix() for q in fs}
            for rel in filter(None, out.split("\0")):
                # Build caches are ignored on purpose; they are not release
                # files, and `files()` does not scan them either.
                if rel in release:
                    bad.append((rel, "present in the tree but ignored by .gitignore"))
        except (OSError, subprocess.CalledProcessError) as exc:
            bad.append((".gitignore", f"could not ask git what it ignores: {exc}"))
    return bad


def check_links(fs):
    bad, link = [], re.compile(r"\[[^\]\n]*\]\(([^)\s#]+)")
    for p in fs:
        if p.suffix.lower() != ".md":
            continue
        rel = p.relative_to(ROOT)
        for target in link.findall(read_text(p)):
            if re.match(r"^[a-z]+:|^#|^<", target):
                continue
            if not (ROOT / rel.parent / target).resolve().exists():
                bad.append((rel.as_posix(), f"dead link: {target}"))
    for img in re.findall(r"!\[[^\]]*\]\(([^)\s]+)", read_text(ROOT / "README.md")):
        if not (ROOT / img).exists():
            bad.append(("README.md", f"missing image: {img}"))
    return bad


def check_runnable(_fs):
    need = {
        "pyproject.toml": "packaging",
        "env/environment.yml": "CPU environment",
        "env/environment-gpu.yml": "GPU environment",
        "env/requirements.txt": "pip route",
        "configs/smoke.yaml": "dataset-free end-to-end check",
        "tests": "test suite",
        "docs/REPRODUCE.md": "reproduction instructions",
        "tools/make_figures.py": "figure regeneration",
        "results/tables": "the data the figures are drawn from",
    }
    return [(k, f"missing: {v}") for k, v in need.items() if not (ROOT / k).exists()]


def check_code_licence(fs):
    bad = []
    if not (ROOT / "LICENSE").exists():
        bad.append(("LICENSE", "missing"))
    if not (ROOT / "NOTICE.md").exists():
        bad.append(("NOTICE.md", "missing: third-party data terms"))
    # Vendored third-party source would make a blanket MIT grant wrong.
    for p in fs:
        if p.suffix != ".py" or p.relative_to(ROOT).as_posix() in SELF_REFERENTIAL:
            continue
        text = read_text(p)
        if re.search(r"Copyright \(c\) (?!2026 Nudge92)", text):
            bad.append((p.relative_to(ROOT).as_posix(),
                        "third-party copyright line: vendored code?"))
    # A GPL (not LGPL) import would conflict with the MIT grant.
    for p in fs:
        if p.suffix != ".py":
            continue
        if re.search(r"^\s*(import|from)\s+(MDAnalysis|openbabel|pybel)\b",
                     read_text(p), re.M):
            bad.append((p.relative_to(ROOT).as_posix(),
                        "copyleft-licensed import; check NOTICE.md"))
    return bad


CHECKS = [
    ("1. machine-local paths", check_paths),
    ("2. credentials", check_secrets),
    ("3. personal data", check_pii),
    ("4. restricted data (labels, parquet)", check_restricted),

    ("4b. PDBbind entry lists", check_entry_lists),
    ("5. large files", check_sizes),
    ("6. .gitignore", check_gitignore),
    ("7. document links", check_links),
    ("8. runnable / reproducible", check_runnable),
    ("9. code licence", check_code_licence),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    fs = files()
    report, failed = {}, 0
    for name, fn in CHECKS:
        hits = fn(fs)
        report[name] = [{"path": p, "finding": w} for p, w in hits]
        failed += len(hits)

    if a.json:
        print(json.dumps({"files_scanned": len(fs),
                          "bytes": sum(p.stat().st_size for p in fs),
                          "findings": report}, indent=2, ensure_ascii=False))
    else:
        print(f"SED-GNN release gate — {len(fs)} files, "
              f"{sum(p.stat().st_size for p in fs) / 1e6:.1f} MB\n")
        for name, hits in report.items():
            mark = "PASS" if not hits else f"FAIL ({len(hits)})"
            print(f"  [{mark:>8}]  {name}")
            for h in hits[:8]:
                print(f"              - {h['path']}: {h['finding']}")
            if len(hits) > 8:
                print(f"              … and {len(hits) - 8} more")
        print()
        print("ALL CHECKS PASS" if not failed else
              f"{failed} finding(s) — do not publish until these are resolved")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
