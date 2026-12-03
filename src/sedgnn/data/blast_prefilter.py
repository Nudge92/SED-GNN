"""BLAST+ prefilter: choose which pairs to align, never whether they are homologs.

The protein clustering criterion is a Smith-Waterman alignment with an identity,
a coverage and a minimum-length threshold (``protein_clusters``). Applying it to
every pair is O(n^2): measured at 4,280 representatives it is 9.2M alignments,
about 55 minutes on 14 workers. At 12,000 representatives the same criterion is
roughly 72M alignments, which is most of a day.

A prefilter fixes that only if it does not quietly change the answer, so this
module is deliberately narrow:

* BLAST decides **which pairs get aligned**. The identity, coverage and length
  of every surviving pair are still computed by our own aligner, so the
  criterion itself is untouched and a pair BLAST reports is not thereby a
  homolog.
* The settings are permissive on purpose (``-evalue 1000``, word threshold 9,
  no SEG masking, composition-based statistics off). A prefilter's only job is
  recall; the precision cost is paid once, in alignments we were going to do
  anyway. The defaults here are the measured ones, not BLAST's: on the
  5,000-system pair table, stock blastp settings reach recall 0.910 while
  ``-evalue 1000 -threshold 9`` reaches 0.954 and still cuts the alignments by
  4.2x. The full trade-off, all four settings measured against the same ground
  truth, is in ``artifacts/reports/blast_prefilter_sweep.json``.
* Recall is **measured against the full all-pairs alignment** on a dataset where
  we already paid for it, not assumed. ``scripts/validate_blast_prefilter.py``
  does that against the cached 5,000-system pair table, and the measured number
  is recorded in the split report. The 3-mer Jaccard prefilter this replaces
  looked reasonable and lost 43% of true homologs when measured.

BLAST is a local-alignment heuristic over exact-word seeds, so it can still miss
a remote homolog with no conserved word. That is why the measurement exists and
why the backend is opt-in rather than the default.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Sequence

MIN_FASTA_CHAIN = 10


def blast_available() -> bool:
    return bool(shutil.which("blastp") and shutil.which("makeblastdb"))


def blast_version() -> str:
    try:
        out = subprocess.run(["blastp", "-version"], capture_output=True, text=True, timeout=30)
        return out.stdout.strip().splitlines()[0] if out.stdout else "unknown"
    except Exception:  # pragma: no cover
        return "unknown"


def _write_fasta(path: Path, chains: Sequence[tuple[str, ...]]) -> int:
    n = 0
    with path.open("w") as fh:
        for i, group in enumerate(chains):
            for k, seq in enumerate(group):
                if len(seq) < MIN_FASTA_CHAIN:
                    continue
                fh.write(f">r{i}_c{k}\n")
                for off in range(0, len(seq), 60):
                    fh.write(seq[off : off + 60] + "\n")
                n += 1
    return n


def blast_candidate_pairs(
    chains: Sequence[tuple[str, ...]],
    *,
    evalue: float = 1000.0,
    word_size: int = 3,
    word_threshold: int = 9,
    threads: int = 1,
    max_target_seqs: int = 40000,
    work_dir: str | Path | None = None,
) -> tuple[set[tuple[int, int]], dict[str, Any]]:
    """All-vs-all blastp over representative chains -> candidate index pairs.

    Returns the unordered ``(i, j)`` index pairs with ``i < j`` that share at
    least one HSP, plus stats. Raises ``RuntimeError`` if BLAST is unusable, so
    the caller falls back to a complete alignment rather than to a silently
    truncated one.
    """
    if not blast_available():
        raise RuntimeError("blastp/makeblastdb not on PATH")

    stats: dict[str, Any] = {
        "backend": "blastp",
        "version": blast_version(),
        "evalue": evalue,
        "word_size": int(word_size),
        "word_threshold": int(word_threshold),
        "threads": int(threads),
        "n_representatives": len(chains),
    }
    tmp_parent = Path(work_dir).expanduser() if work_dir else None
    if tmp_parent is not None:
        tmp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(tmp_parent) if tmp_parent else None) as tmp:
        tmp_path = Path(tmp)
        fasta = tmp_path / "reps.fasta"
        n_records = _write_fasta(fasta, chains)
        stats["n_fasta_records"] = n_records
        if n_records < 2:
            return set(), {**stats, "status": "too_few_records"}

        db = tmp_path / "repdb"
        mk = subprocess.run(
            ["makeblastdb", "-in", str(fasta), "-dbtype", "prot", "-out", str(db)],
            capture_output=True,
            text=True,
        )
        if mk.returncode != 0:
            raise RuntimeError(f"makeblastdb failed: {mk.stderr[-400:]}")

        hits = tmp_path / "hits.tsv"
        cmd = [
            "blastp",
            "-query", str(fasta),
            "-db", str(db),
            "-out", str(hits),
            "-outfmt", "6 qseqid sseqid pident length evalue",
            "-evalue", str(evalue),
            "-max_target_seqs", str(max_target_seqs),
            "-num_threads", str(max(1, int(threads))),
            # recall-first settings: masking and composition correction both
            # exist to suppress marginal hits, which is exactly what a
            # prefilter must not do
            "-seg", "no",
            "-comp_based_stats", "0",
            "-word_size", str(int(word_size)),
            # the neighbourhood word score threshold. Default 11 only seeds on
            # strong words; 9 seeds on weaker ones, which is where the remote
            # homologs that the criterion still accepts actually live. Measured
            # on PDBbind 5,000: recall 0.910 -> 0.954.
            "-threshold", str(int(word_threshold)),
        ]
        run = subprocess.run(cmd, capture_output=True, text=True)
        if run.returncode != 0:
            raise RuntimeError(f"blastp failed: {run.stderr[-400:]}")

        pairs: set[tuple[int, int]] = set()
        n_lines = 0
        with hits.open() as fh:
            for line in fh:
                n_lines += 1
                parts = line.split("\t", 2)
                if len(parts) < 2:
                    continue
                qi = parts[0].split("_", 1)[0]
                si = parts[1].split("_", 1)[0]
                try:
                    a = int(qi[1:])
                    b = int(si[1:])
                except ValueError:
                    continue
                if a == b:
                    continue
                pairs.add((a, b) if a < b else (b, a))
        stats["n_hsp_lines"] = n_lines
        stats["n_candidate_pairs"] = len(pairs)
        n_all = len(chains) * (len(chains) - 1) // 2
        stats["n_all_pairs"] = n_all
        stats["survival_fraction"] = (len(pairs) / n_all) if n_all else 0.0
        stats["status"] = "ok"
    return pairs, stats
