"""Protein sequence clustering, with the criterion and the prefilter measured.

Why this module exists as its own file: the first version of it was wrong in a
way that would have quietly destroyed every cold-protein split, and the fix is
worth keeping visible.

**What went wrong.** The criterion was "sequence identity >= 30% over the
alignment, with alignment coverage >= 50%", computed with a *global*
Needleman-Wunsch alignment. Measured on 1,225 pairs from a 50-complex PDBbind
sample, the identity of *unrelated* pairs under that alignment had median 0.241
and 75th percentile 0.277 -- the 0.30 threshold sat on top of the random
background, and global alignment forces coverage near 1.0 even for a 108-residue
protein against a 2,772-residue one. Single-linkage then chained the false joins
and collapsed all 50 systems into one protein group.

**The fix.** A *local* (Smith-Waterman) alignment. On the same 1,225 pairs the
random background moves to median coverage 0.117, and the identity>=0.30 with
coverage>=0.50 rule passes 14 pairs (1.1%) instead of everything.

**Coverage, not identity, is the discriminating term.** This is worth stating
plainly because it is counter-intuitive and it caught a test: a local alignment
of two sequences that differ only at one end simply excludes that end and
reports identity 1.0. Raising the identity threshold therefore does *not*
separate near-duplicates; the coverage requirement and the minimum alignment
length are what do the work. On the measured background the identity of
unrelated pairs is 0.306 at the median while their coverage is 0.117.

**The prefilter is not free either.** A k-mer Jaccard prefilter, the usual way
to avoid O(n^2) alignments, was measured against the full alignment on the same
sample. At 3-mer Jaccard >= 0.05 it discards 43% of true homologous pairs while
keeping 4.1% of all pairs; at >= 0.02 it keeps every true pair but also 68% of
all pairs, which saves nothing. The reason is visible in the data: PDBbind
protein files are whole multi-chain complexes, so a homologous *domain* shared
between a short and a long entry barely moves a whole-sequence k-mer score.

So the prefilter here is calibrated per dataset and its measured recall is
recorded. If no threshold reaches ``prefilter_recall_floor``, the code says so
and falls back to aligning every pair in parallel rather than silently accepting
a lossy filter.
"""

from __future__ import annotations

import json
import logging
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from ..common.hashing import sha256_text

try:
    from Bio import Align

    _HAVE_BIOPYTHON = True
except Exception:  # pragma: no cover
    _HAVE_BIOPYTHON = False

LOGGER = logging.getLogger("sedgnn.protein_clusters")
MIN_CHAIN_LENGTH = 30
_ALIGNER: Any = None


@dataclass
class ProteinClusterConfig:
    identity_threshold: float = 0.30
    coverage_threshold: float = 0.50
    mode: str = "local"
    open_gap_score: float = -11.0
    extend_gap_score: float = -1.0
    substitution_matrix: str = "BLOSUM62"
    #: longest chains per system that take part in the comparison
    max_chains_per_system: int = 4
    #: a local alignment shorter than this is not evidence of homology, however
    #: high its identity. Measured on the 50-complex pilot this changed nothing
    #: (every joined pair already aligned over >= 61 residues), so it is a guard
    #: rather than a tuned parameter.
    min_alignment_length: int = 50
    prefilter_k: int = 3
    #: which pairs get aligned. "kmer" = 3-mer Jaccard with a calibrated
    #: threshold (default), "blast" = all-vs-all blastp, "none" = align every
    #: pair. The backend never decides whether a pair is homologous: identity,
    #: coverage and alignment length are always computed by our own aligner.
    prefilter_backend: str = "kmer"
    blast_evalue: float = 1000.0
    blast_word_size: int = 3
    blast_word_threshold: int = 9
    #: recall of the chosen backend, measured on a dataset where the complete
    #: all-pairs alignment was paid for. Set it so the number travels into the
    #: split report as a limitation instead of living only in a commit message.
    blast_measured_recall: float | None = None
    blast_recall_evidence: str | None = None
    #: "representative" (CD-HIT / MMseqs2 style greedy clustering: a sequence
    #: joins a cluster only if it passes the criterion against that cluster's
    #: REPRESENTATIVE) or "single" (classic single linkage: any qualifying pair
    #: merges two clusters). Measured on PDBbind 5,000: single linkage chained
    #: 86.3% of systems into one group even at a 0.94% pair pass rate, which
    #: makes a cold-protein split impossible. Representative linkage is the
    #: default for that reason, and both are reported.
    linkage: str = "representative"
    #: None means "calibrate on this dataset"; 0.0 means "align every pair"
    prefilter_jaccard: float | None = None
    prefilter_recall_floor: float = 0.95
    calibration_pairs: int = 1500
    max_alignments: int = 3_000_000
    n_workers: int = 0           # 0 -> (cpu_count - 2), minimum 1
    seed: int = 0

    def workers(self) -> int:
        if self.n_workers > 0:
            return self.n_workers
        return max(1, (os.cpu_count() or 2) - 2)


def _make_aligner(cfg: ProteinClusterConfig):
    aligner = Align.PairwiseAligner()
    aligner.mode = cfg.mode
    aligner.open_gap_score = cfg.open_gap_score
    aligner.extend_gap_score = cfg.extend_gap_score
    try:
        aligner.substitution_matrix = Align.substitution_matrices.load(cfg.substitution_matrix)
    except Exception:  # pragma: no cover
        aligner.match_score = 1.0
        aligner.mismatch_score = -1.0
    return aligner


def _init_worker(cfg_json: str) -> None:  # pragma: no cover - subprocess entry
    global _ALIGNER
    cfg = ProteinClusterConfig(**json.loads(cfg_json))
    _ALIGNER = _make_aligner(cfg)


def identity_and_coverage(seq_a: str, seq_b: str, aligner: Any) -> tuple[float, float, int]:
    """Return (identity, coverage, alignment_length).

    identity = identical columns / alignment length, gap columns included in
      the denominator. That is the BLAST convention and the conservative one.
    coverage = residues of the *shorter* sequence that fall inside the
      alignment / its length. Using the raw alignment length here instead was a
      bug: gap columns made it exceed 1.0.
    """
    if not seq_a or not seq_b:
        return 0.0, 0.0, 0
    try:
        alignment = aligner.align(seq_a, seq_b)[0]
    except Exception as exc:
        # ★ 여기서 조용히 0 을 돌려주면 **동족체가 무관한 쌍으로 기록된다** —
        #   군집이 안 묶이고 같은 단백질이 train 과 external 에 동시에 남는다.
        #   그러니 소리 없이 넘기지 않는다. (BLOSUM62 알파벳 밖 글자가 흔한 원인:
        #   PDBbind v2020 18,308개의 사슬 28,093개에서는 **0건**이었다 — 2026-11-30 실측)
        bad = sorted(set(seq_a) | set(seq_b))
        LOGGER.warning(
            "정렬 실패 → identity 0 으로 기록: %s: %s | 글자 %s",
            type(exc).__name__, str(exc)[:120], "".join(bad)[:60],
        )
        return 0.0, 0.0, 0
    a_aln, b_aln = str(alignment[0]), str(alignment[1])
    length = len(a_aln)
    if length == 0:
        return 0.0, 0.0, 0
    identical = sum(1 for ca, cb in zip(a_aln, b_aln) if ca == cb and ca != "-")
    shorter_is_a = len(seq_a) <= len(seq_b)
    aligned_residues = sum(1 for c in (a_aln if shorter_is_a else b_aln) if c != "-")
    coverage = aligned_residues / float(min(len(seq_a), len(seq_b)))
    return identical / length, min(1.0, coverage), length


def _best_chain_pair(
    chains_a: Sequence[str],
    chains_b: Sequence[str],
    aligner: Any,
    coverage_threshold: float,
    min_alignment_length: int = 50,
) -> tuple[float, float, int]:
    """Max identity over chain pairs, preferring pairs that meet coverage.

    PDBbind protein files hold whole complexes. Comparing concatenated
    sequences lets a shared domain disappear into unrelated chains, so chains
    are compared chain-to-chain and the best qualifying pair wins.
    """
    best_ok = (-1.0, 0.0, 0)
    best_any = (-1.0, 0.0, 0)
    for sa in chains_a:
        for sb in chains_b:
            ident, cov, length = identity_and_coverage(sa, sb, aligner)
            if ident > best_any[0]:
                best_any = (ident, cov, length)
            if cov >= coverage_threshold and length >= min_alignment_length and ident > best_ok[0]:
                best_ok = (ident, cov, length)
    return best_ok if best_ok[0] >= 0 else best_any


def _align_task(args):  # pragma: no cover - subprocess body
    i, j, chains_a, chains_b, cov_thr, min_len = args
    ident, cov, length = _best_chain_pair(chains_a, chains_b, _ALIGNER, cov_thr, min_len)
    return i, j, ident, cov, length


def kmer_set(seq: str, k: int) -> frozenset[str]:
    return frozenset(seq[i : i + k] for i in range(max(0, len(seq) - k + 1)))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / float(len(a) + len(b) - inter)


def _chains_of(sequences: dict[str, str] | dict[str, dict[str, str]], sid: str, cfg: ProteinClusterConfig) -> tuple[str, ...]:
    entry = sequences.get(sid)
    if entry is None:
        return ()
    if isinstance(entry, dict):
        chains = [s for s in entry.values() if len(s) >= MIN_CHAIN_LENGTH]
    else:
        chains = [entry] if len(entry) >= MIN_CHAIN_LENGTH else [entry]
    chains = sorted(chains, key=len, reverse=True)[: cfg.max_chains_per_system]
    return tuple(chains)


def calibrate_prefilter(
    pairs: Sequence[tuple[int, int]],
    chains: Sequence[tuple[str, ...]],
    kmers: Sequence[frozenset[str]],
    cfg: ProteinClusterConfig,
) -> dict[str, Any]:
    """Measure the prefilter instead of trusting a threshold from the literature.

    Aligns a random sample of candidate pairs, labels each one by the real
    criterion, then reports the recall and the survival rate of every candidate
    threshold. Returns the largest threshold whose measured recall clears the
    floor, or 0.0 (align everything) when none does.
    """
    rng = np.random.default_rng(cfg.seed)
    n = min(len(pairs), cfg.calibration_pairs)
    if n == 0:
        return {"chosen_threshold": 0.0, "status": "no_pairs"}
    sample_idx = rng.choice(len(pairs), size=n, replace=False)
    aligner = _make_aligner(cfg)

    truth: list[bool] = []
    scores: list[float] = []
    for s in sample_idx:
        i, j = pairs[int(s)]
        ident, cov, length = _best_chain_pair(
            chains[i], chains[j], aligner, cfg.coverage_threshold, cfg.min_alignment_length
        )
        truth.append(
            ident >= cfg.identity_threshold
            and cov >= cfg.coverage_threshold
            and length >= cfg.min_alignment_length
        )
        scores.append(jaccard(kmers[i], kmers[j]))
    truth_arr = np.asarray(truth)
    score_arr = np.asarray(scores)
    n_true = int(truth_arr.sum())

    grid = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30]
    table = []
    for thr in grid:
        survive = float((score_arr >= thr).mean())
        recall = float((score_arr[truth_arr] >= thr).mean()) if n_true else float("nan")
        table.append({"threshold": thr, "recall": recall, "survival": survive})

    chosen = 0.0
    if n_true >= 5:
        for row in reversed(table):
            if row["threshold"] > 0 and row["recall"] >= cfg.prefilter_recall_floor and row["survival"] < 0.5:
                chosen = row["threshold"]
                break
    return {
        "chosen_threshold": chosen,
        "status": "calibrated" if chosen > 0 else "no_threshold_met_recall_floor_align_all",
        "n_calibration_pairs": n,
        "n_true_homolog_pairs_in_sample": n_true,
        "recall_floor": cfg.prefilter_recall_floor,
        "grid": table,
        "background_identity_quantiles": {
            f"p{q}": float(np.percentile([s for s in score_arr], q)) for q in (50, 90, 99)
        },
    }


def alignment_cache_key(
    reps: Sequence[str], chains: Sequence[tuple[str, ...]], cfg: ProteinClusterConfig
) -> str:
    """Key covering only what changes the alignment, not the thresholds.

    The expensive product of this module is the pair table (identity, coverage,
    alignment length). Whether a pair is *joined* is a cheap threshold decision
    recomputed on load. So an identity/coverage sweep costs nothing once the
    alignment has been paid for, and only a change of sequences, alignment mode,
    gap scores, substitution matrix or chain cap invalidates the cache.
    """
    return sha256_text(
        json.dumps(
            {
                "sequences": sorted("|".join(sorted(c)) for c in chains),
                "reps": sorted(reps),
                "mode": cfg.mode,
                "open_gap_score": cfg.open_gap_score,
                "extend_gap_score": cfg.extend_gap_score,
                "substitution_matrix": cfg.substitution_matrix,
                "max_chains_per_system": cfg.max_chains_per_system,
                # the prefilter decides WHICH pairs the table contains, so a
                # table built behind one prefilter is not interchangeable with
                # one built behind another. Thresholds and linkage stay out of
                # the key because they are reapplied on load; this is not.
                "prefilter_backend": cfg.prefilter_backend,
                "prefilter_jaccard": cfg.prefilter_jaccard,
                "blast": (
                    [cfg.blast_evalue, cfg.blast_word_size, cfg.blast_word_threshold]
                    if cfg.prefilter_backend == "blast"
                    else None
                ),
                "code_version": 2,
            },
            sort_keys=True,
        )
    )


def _qualifying_pairs(
    pair_frame: pd.DataFrame, cfg: ProteinClusterConfig
) -> tuple[set[tuple[str, str]], np.ndarray]:
    """Unordered qualifying pairs, plus the boolean mask over the input rows.

    The mask is computed with vectorised comparisons and only the qualifying
    rows become Python tuples. Rebuilding the mask by set membership over every
    row instead took minutes on the 5.16M-pair table of the 5,000-system run.
    """
    if pair_frame.empty:
        return set(), np.zeros(0, dtype=bool)
    ok = (
        (pair_frame["identity"].to_numpy() >= cfg.identity_threshold)
        & (pair_frame["coverage"].to_numpy() >= cfg.coverage_threshold)
        & (pair_frame["alignment_length"].to_numpy() >= cfg.min_alignment_length)
    )
    sub = pair_frame.loc[ok, ["system_a", "system_b"]]
    a_arr = sub["system_a"].astype(str).to_numpy()
    b_arr = sub["system_b"].astype(str).to_numpy()
    out = {(a, b) if a <= b else (b, a) for a, b in zip(a_arr, b_arr)}
    return out, ok


def _unordered(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def representative_clusters(
    members: Sequence[str],
    qualifying: set[tuple[str, str]],
    length_of: dict[str, int],
) -> dict[str, list[str]]:
    """Greedy representative clustering, longest sequence first.

    This is the CD-HIT / MMseqs2 rule. A sequence joins a cluster only if it
    passes the criterion against that cluster's **representative**, so
    similarity is never chained through intermediates. The cost is that
    clustering depends on the processing order, which is why the order is fixed
    (length descending, then id) rather than random.
    """
    order = sorted(members, key=lambda s: (-length_of.get(s, 0), s))
    clusters: list[tuple[str, list[str]]] = []
    for sid in order:
        placed = False
        for rep, group in clusters:
            if _unordered(sid, rep) in qualifying:
                group.append(sid)
                placed = True
                break
        if not placed:
            clusters.append((sid, [sid]))
    return {rep: sorted(group) for rep, group in clusters}


def _cluster_size_report(groups: dict[str, list[str]]) -> dict[str, Any]:
    sizes = sorted((len(v) for v in groups.values()), reverse=True)
    total = sum(sizes) or 1
    return {
        "n_groups": len(sizes),
        "largest_group": sizes[0] if sizes else 0,
        "largest_group_fraction": (sizes[0] / total) if sizes else 0.0,
        "top5_sizes": sizes[:5],
    }


def _load_alignment_cache(path: Path, key: str) -> pd.DataFrame | None:
    meta_path = path.with_suffix(".json")
    if not path.exists() or not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("alignment_cache_key") != key:
            return None
        frame = pd.read_parquet(path)
    except Exception:
        return None  # a corrupt cache is recomputed, never trusted
    needed = {"system_a", "system_b", "identity", "coverage", "alignment_length"}
    if not needed.issubset(frame.columns):
        return None
    return frame


def _save_alignment_cache(path: Path, key: str, frame: pd.DataFrame, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    path.with_suffix(".json").write_text(
        json.dumps({"alignment_cache_key": key, **meta}, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )


class DisjointSet:
    def __init__(self, items: Iterable[str]):
        self.parent = {i: i for i in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def groups(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = defaultdict(list)
        for item in self.parent:
            out[self.find(item)].append(item)
        return {k: sorted(v) for k, v in out.items()}


def build_protein_groups(
    systems: pd.DataFrame,
    sequences: dict[str, Any] | None,
    cfg: ProteinClusterConfig | None = None,
    cache_path: str | Path | None = None,
) -> tuple[dict[str, str], pd.DataFrame, dict[str, Any]]:
    """Single-linkage clusters of protein constructs.

    Returns (system_id -> group id, pair table, stats). The stats carry the
    measured prefilter calibration and every limitation that applied, because a
    cold-protein split is only as trustworthy as this function's recall.
    """
    cfg = cfg or ProteinClusterConfig()
    sids = systems["system_id"].astype(str).tolist()
    ds = DisjointSet(sids)
    stats: dict[str, Any] = {
        "method": "exact_construct_hash_only",
        "identity_threshold": cfg.identity_threshold,
        "coverage_threshold": cfg.coverage_threshold,
        "alignment_mode": cfg.mode,
        "biopython_available": _HAVE_BIOPYTHON,
        "limitations": [],
        "n_pairs_candidate": 0,
        "n_pairs_aligned": 0,
        "n_pairs_joined": 0,
    }

    # stage 1: identical constructs (same multiset of chain sequences).
    #
    # When chain sequences are unavailable the systems table's own
    # protein_seq_sha256 is used instead. Falling through to a per-system key
    # here was a regression: systems *known* to share a protein sequence were
    # placed in separate groups, which turns a cold-protein split into a random
    # one without any error. A system with neither is given its own group and
    # counted, because that is the only honest option and it must be visible.
    seq_hash_of = dict(
        zip(sids, systems["protein_seq_sha256"].astype("string").fillna(""))
    )
    by_construct: dict[str, list[str]] = defaultdict(list)
    n_from_chains = n_from_hash = n_isolated = 0
    for sid in sids:
        chains = _chains_of(sequences or {}, sid, cfg)
        if chains:
            key = "chains::" + sha256_text("|".join(sorted(chains)))
            n_from_chains += 1
        elif seq_hash_of.get(sid):
            key = "seqhash::" + str(seq_hash_of[sid])
            n_from_hash += 1
        else:
            key = f"isolated::{sid}"
            n_isolated += 1
        by_construct[key].append(sid)
    stats["stage1_keys"] = {
        "from_chain_sequences": n_from_chains,
        "from_protein_seq_sha256": n_from_hash,
        "isolated_no_sequence_at_all": n_isolated,
    }
    if n_isolated:
        stats["limitations"].append(
            f"{n_isolated} system(s) had neither chain sequences nor a protein_seq_sha256 "
            "and were each given their own protein group; any cold-protein split is "
            "optimistic for those systems"
        )
    for members in by_construct.values():
        for other in members[1:]:
            ds.union(members[0], other)
    stats["n_exact_construct_groups"] = len(by_construct)

    if not sequences or not _HAVE_BIOPYTHON:
        stats["limitations"].append(
            "no alignment performed: "
            + ("sequences unavailable" if not sequences else "biopython not installed")
            + "; groups are exact-construct groups only, which UNDERSTATES homology and "
            "makes any cold-protein split optimistic"
        )
        return _assemble_groups(by_construct, [], [], pd.DataFrame(), cfg, stats)

    # stage 2: one representative per exact-construct group
    reps = [members[0] for members in by_construct.values()]
    reps = [r for r in reps if _chains_of(sequences, r, cfg)]
    chains = [_chains_of(sequences, r, cfg) for r in reps]
    kmers = [kmer_set("".join(c), cfg.prefilter_k) for c in chains]
    candidate_pairs = [(i, j) for i in range(len(reps)) for j in range(i + 1, len(reps))]
    stats["n_representatives"] = len(reps)
    stats["n_pairs_candidate"] = len(candidate_pairs)

    if not candidate_pairs:
        return _assemble_groups(by_construct, [], [], pd.DataFrame(), cfg, stats)

    # ---- cached alignment ----
    cache_file = Path(cache_path) if cache_path else None
    cache_key = alignment_cache_key(reps, chains, cfg)
    cached = _load_alignment_cache(cache_file, cache_key) if cache_file else None
    if cached is not None:
        stats["alignment_cache"] = {"status": "hit", "path": str(cache_file), "n_pairs": int(len(cached))}
        stats["n_pairs_aligned"] = int(len(cached))
        stats["method"] = (
            f"exact_construct_hash + cached biopython_{cfg.mode}_alignment_per_chain_pair"
            f" + {cfg.linkage}_linkage"
        )
        return _assemble_groups(by_construct, reps, chains, cached.copy(), cfg, stats)

    threshold = cfg.prefilter_jaccard
    kept: list[tuple[int, int]]
    method_prefilter: str
    if cfg.prefilter_backend == "blast":
        from .blast_prefilter import blast_candidate_pairs

        try:
            cand, bstats = blast_candidate_pairs(
                chains,
                evalue=cfg.blast_evalue,
                word_size=cfg.blast_word_size,
                word_threshold=cfg.blast_word_threshold,
                threads=cfg.workers(),
            )
            kept = sorted(cand)
            stats["prefilter"] = bstats
            method_prefilter = (
                f"blastp_prefilter(evalue={cfg.blast_evalue},"
                f"word_size={cfg.blast_word_size},threshold={cfg.blast_word_threshold})"
            )
            recall = cfg.blast_measured_recall
            if recall is None:
                stats["limitations"].append(
                    "the blast prefilter's recall was NOT measured for this run; the pair "
                    "table may be missing qualifying pairs, which under-merges protein "
                    "clusters and makes the cold-protein split optimistic by an unknown amount"
                )
            elif recall < 1.0:
                stats["limitations"].append(
                    f"the blast prefilter's measured recall is {recall:.3f}"
                    + (f" ({cfg.blast_recall_evidence})" if cfg.blast_recall_evidence else "")
                    + f", so about {(1 - recall) * 100:.1f}% of pairs that meet the identity/"
                    "coverage/length criterion are never aligned. Those pairs cannot merge "
                    "their clusters, so protein groups are under-merged and the cold-protein "
                    "and cold-both splits are optimistic by that amount. The misses measured "
                    "on PDBbind 5,000 sat at the edge of the criterion (identity p50 0.310, "
                    "alignment length p50 63), not in the middle of it"
                )
        except Exception as exc:
            stats["prefilter"] = {"backend": "blastp", "status": f"failed:{type(exc).__name__}: {exc}"}
            stats["limitations"].append(
                f"blast prefilter unusable ({exc}); fell back to aligning every candidate pair"
            )
            kept = candidate_pairs
            method_prefilter = "no_prefilter(blast_unavailable)"
    elif cfg.prefilter_backend == "none":
        kept = candidate_pairs
        method_prefilter = "no_prefilter"
        stats["prefilter"] = {"backend": "none", "status": "ok"}
    else:
        if threshold is None:
            calib = calibrate_prefilter(candidate_pairs, chains, kmers, cfg)
            stats["prefilter_calibration"] = calib
            threshold = float(calib["chosen_threshold"])
            if threshold == 0.0:
                stats["limitations"].append(
                    "no k-mer threshold reached the measured recall floor; every candidate pair "
                    "is aligned (correct but O(n^2))"
                )
        stats["prefilter_threshold_used"] = threshold
        if threshold > 0:
            kept = [(i, j) for i, j in candidate_pairs if jaccard(kmers[i], kmers[j]) >= threshold]
        else:
            kept = candidate_pairs
        method_prefilter = f"{cfg.prefilter_k}mer_prefilter(thr={threshold})"
    stats["pair_table_is_complete"] = len(kept) == len(candidate_pairs)
    if len(kept) > cfg.max_alignments:
        scored = sorted(kept, key=lambda p: -jaccard(kmers[p[0]], kmers[p[1]]))
        kept = scored[: cfg.max_alignments]
        stats["limitations"].append(
            f"candidate pairs exceeded max_alignments={cfg.max_alignments}; only the "
            "highest-scoring pairs were aligned, so clustering may be incomplete and the "
            "cold-protein split is optimistic by an unmeasured amount"
        )
    stats["n_pairs_aligned"] = len(kept)

    rows: list[dict[str, Any]] = []
    tasks = [
        (i, j, chains[i], chains[j], cfg.coverage_threshold, cfg.min_alignment_length)
        for i, j in kept
    ]
    workers = cfg.workers()
    results: list[tuple[int, int, float, float]]
    if workers > 1 and len(tasks) > 200:
        cfg_json = json.dumps(cfg.__dict__)
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker, initargs=(cfg_json,)
        ) as pool:
            results = list(pool.map(_align_task, tasks, chunksize=64))
        stats["n_workers"] = workers
    else:
        aligner = _make_aligner(cfg)
        results = []
        for i, j, ca, cb, cov_thr, min_len in tasks:
            ident, cov, length = _best_chain_pair(ca, cb, aligner, cov_thr, min_len)
            results.append((i, j, ident, cov, length))
        stats["n_workers"] = 1

    for i, j, ident, cov, length in results:
        rows.append(
            {
                "system_a": reps[i],
                "system_b": reps[j],
                "identity": float(ident),
                "coverage": float(cov),
                "alignment_length": int(length),
                "kmer_jaccard": float(jaccard(kmers[i], kmers[j])),
            }
        )

    pair_frame = pd.DataFrame(rows)
    if cache_file is not None and len(pair_frame):
        try:
            _save_alignment_cache(
                cache_file,
                cache_key,
                pair_frame[
                    ["system_a", "system_b", "identity", "coverage", "alignment_length", "kmer_jaccard"]
                ],
                {
                    "n_representatives": len(reps),
                    "n_pairs": int(len(pair_frame)),
                    "alignment_mode": cfg.mode,
                    "note": "thresholds and linkage are NOT part of the key; both are reapplied on load",
                },
            )
            stats["alignment_cache"] = {"status": "written", "path": str(cache_file)}
        except Exception as exc:  # a cache failure must not fail the run
            stats["alignment_cache"] = {"status": f"write_failed:{type(exc).__name__}"}

    stats["method"] = (
        f"exact_construct_hash + {method_prefilter}"
        f" + biopython_{cfg.mode}_alignment_per_chain_pair + {cfg.linkage}_linkage"
    )
    return _assemble_groups(by_construct, reps, chains, pair_frame, cfg, stats)


def _assemble_groups(
    by_construct: dict[str, list[str]],
    reps: Sequence[str],
    chains: Sequence[tuple[str, ...]],
    pair_frame: pd.DataFrame,
    cfg: ProteinClusterConfig,
    stats: dict[str, Any],
) -> tuple[dict[str, str], pd.DataFrame, dict[str, Any]]:
    """Turn the pair table into protein groups under the configured linkage.

    Both linkages are computed, because at scale the difference is the whole
    story: on PDBbind 5,000 single linkage chained 86.3% of systems into one
    group while the pair pass rate was only 0.94%. Reporting just the chosen
    linkage would hide that, and a cold-protein split built on the chained
    clustering is impossible rather than merely conservative.
    """
    qualifying, ok_mask = _qualifying_pairs(pair_frame, cfg)
    stats["n_pairs_joined"] = len(qualifying)
    if len(pair_frame):
        pair_frame = pair_frame.copy()
        pair_frame["joined"] = ok_mask

    rep_list = [str(r) for r in reps]
    length_of = {r: sum(len(c) for c in ch) for r, ch in zip(rep_list, chains)}

    single = DisjointSet(rep_list)
    for a, b in qualifying:
        if a in single.parent and b in single.parent:
            single.union(a, b)
    single_groups = single.groups()
    rep_groups = representative_clusters(rep_list, qualifying, length_of)

    members_of_rep = {str(members[0]): [str(m) for m in members] for members in by_construct.values()}

    def expand(groups: dict[str, list[str]]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for key, reps_in_group in groups.items():
            expanded: list[str] = []
            for r in reps_in_group:
                expanded.extend(members_of_rep.get(r, [r]))
            out[key] = sorted(set(expanded))
        return out

    single_full = expand(single_groups)
    rep_full = expand(rep_groups)

    # a construct group whose representative had no usable sequence takes its own
    # group, and that is recorded as a limitation rather than hidden
    placed = {s for v in rep_full.values() for s in v}
    n_unsequenced = 0
    for members in by_construct.values():
        ids = sorted(str(m) for m in members)
        if not set(ids) & placed:
            key = f"UNSEQ::{ids[0]}"
            rep_full[key] = ids
            single_full[key] = ids
            placed.update(ids)
            n_unsequenced += 1
    if n_unsequenced:
        stats["n_construct_groups_without_sequence"] = n_unsequenced

    stats["linkage_used"] = cfg.linkage
    stats["linkage_comparison"] = {
        "single": _cluster_size_report(single_full),
        "representative": _cluster_size_report(rep_full),
    }
    if cfg.linkage not in ("single", "representative"):
        raise ValueError(f"unknown linkage {cfg.linkage!r}; use 'representative' or 'single'")
    chosen = rep_full if cfg.linkage == "representative" else single_full

    single_frac = stats["linkage_comparison"]["single"]["largest_group_fraction"]
    rep_frac = stats["linkage_comparison"]["representative"]["largest_group_fraction"]
    if single_frac > 0.5:
        stats["limitations"].append(
            f"single linkage puts {single_frac:.1%} of systems in one group (representative "
            f"linkage on the same pair table: {rep_frac:.1%}). Similarity was chained through "
            "intermediates, which is why representative linkage is the default"
        )

    mapping: dict[str, str] = {}
    for rank, (_key, members) in enumerate(
        sorted(chosen.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    ):
        for m in members:
            mapping[m] = f"P{rank:05d}"

    report = _cluster_size_report(chosen)
    stats["n_groups"] = report["n_groups"]
    stats["largest_group"] = report["largest_group"]
    stats["largest_group_fraction"] = report["largest_group_fraction"]

    if len(pair_frame):
        stats["identity_background"] = {
            f"p{q}": float(np.percentile(pair_frame["identity"], q)) for q in (50, 75, 90, 95, 99)
        }
        stats["coverage_background"] = {
            f"p{q}": float(np.percentile(pair_frame["coverage"], q)) for q in (50, 75, 90, 95, 99)
        }
        # Pass rate has two denominators and only one of them is meaningful as an
        # alarm. Behind a prefilter the ALIGNED pairs are already an enriched
        # subset -- BLAST selected them for looking similar -- so a high pass
        # rate there is expected, not suspicious. The quantity that is
        # comparable across runs is the share of ALL candidate pairs. Measured:
        # 5,000 systems with no prefilter 0.94% of all pairs; 18,308 systems
        # behind the blast prefilter 12.3% of aligned pairs but 1.29% of all
        # pairs. Warning on the first number fired a false alarm, and a
        # limitations list that cries wolf teaches the reader to skip it.
        pass_rate = float(pair_frame["joined"].mean())
        n_candidate = int(stats.get("n_pairs_candidate") or len(pair_frame))
        pass_rate_all = float(pair_frame["joined"].sum()) / max(n_candidate, 1)
        stats["criterion_pass_rate_on_aligned_pairs"] = pass_rate
        stats["criterion_pass_rate_on_all_candidate_pairs"] = pass_rate_all
        if pass_rate_all > 0.10:
            stats["limitations"].append(
                f"the joint criterion accepts {pass_rate_all:.1%} of ALL candidate pairs "
                f"({pass_rate:.1%} of the pairs actually aligned), which is too many to be "
                "real homology in a diverse dataset"
            )
    return mapping, pair_frame, stats
