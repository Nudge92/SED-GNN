"""Measure the BLAST prefilter's recall against a full all-pairs alignment.

A prefilter is only safe if the pairs it drops would not have qualified. We
already paid for the complete 4,280-representative alignment of the 5,000-system
PDBbind run (cached pair table, 5.16M rows), so that table is the ground truth:

    recall   = qualifying pairs BLAST proposes / all qualifying pairs
    survival = pairs BLAST proposes / all pairs           (the speed-up)

It also reports what the dropped qualifying pairs look like, because a
prefilter that loses only pairs at the very edge of the criterion is a
different risk from one that loses pairs in the middle of it.

Run:  python scripts/validate_blast_prefilter.py --dataset pdbbind_full
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sedgnn.data.blast_prefilter import blast_candidate_pairs  # noqa: E402
from sedgnn.data.protein_clusters import (  # noqa: E402
    ProteinClusterConfig,
    _chains_of,
    jaccard,
    kmer_set,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pdbbind_full")
    ap.add_argument("--root", default=".")
    ap.add_argument("--evalue", type=float, default=1000.0)
    ap.add_argument("--word-size", dest="word_size", type=int, default=3)
    ap.add_argument("--word-threshold", dest="word_threshold", type=int, default=9)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.root).resolve()
    cache = root / "artifacts" / "splits" / f"{args.dataset}_alignment_cache.parquet"
    side_p = root / "data" / "processed" / args.dataset / "systems_side.parquet"
    for p in (cache, side_p):
        if not p.exists():
            print(f"missing: {p}", file=sys.stderr)
            return 2

    pairs_df = pd.read_parquet(cache)
    side = pd.read_parquet(side_p)
    print(f"cached pair table: {len(pairs_df):,} rows")

    sequences: dict[str, object] = {}
    for sid, raw in zip(side["system_id"].astype(str), side["chain_sequences"]):
        try:
            sequences[sid] = json.loads(str(raw))
        except Exception:
            sequences[sid] = str(raw)

    cfg = ProteinClusterConfig()
    reps = sorted(
        set(pairs_df["system_a"].astype(str)) | set(pairs_df["system_b"].astype(str))
    )
    chains = [_chains_of(sequences, r, cfg) for r in reps]
    missing = sum(1 for c in chains if not c)
    index_of = {r: i for i, r in enumerate(reps)}
    print(f"representatives: {len(reps):,}  (without chain sequences: {missing})")

    n_all = len(reps) * (len(reps) - 1) // 2
    covered = len(pairs_df) / n_all if n_all else 0.0
    print(f"all pairs: {n_all:,}   cached coverage: {covered:.4f}")
    if covered < 0.999:
        print(
            "WARNING: the cached table is not a complete all-pairs alignment; "
            "recall below is measured only over the pairs it contains",
            file=sys.stderr,
        )

    qual = (
        (pairs_df["identity"].to_numpy() >= cfg.identity_threshold)
        & (pairs_df["coverage"].to_numpy() >= cfg.coverage_threshold)
        & (pairs_df["alignment_length"].to_numpy() >= cfg.min_alignment_length)
    )
    print(f"qualifying pairs (the criterion): {int(qual.sum()):,}  ({qual.mean()*100:.3f}%)")

    t0 = time.time()
    cand, bstats = blast_candidate_pairs(
        chains,
        evalue=args.evalue,
        word_size=args.word_size,
        word_threshold=args.word_threshold,
        threads=args.threads,
    )
    blast_seconds = time.time() - t0
    print(f"blast: {bstats['n_candidate_pairs']:,} candidate pairs in {blast_seconds:.1f}s")

    a_idx = np.asarray([index_of[s] for s in pairs_df["system_a"].astype(str)])
    b_idx = np.asarray([index_of[s] for s in pairs_df["system_b"].astype(str)])
    lo = np.minimum(a_idx, b_idx)
    hi = np.maximum(a_idx, b_idx)
    # one integer key per pair so membership is a vectorised set lookup
    keys = lo.astype(np.int64) * len(reps) + hi.astype(np.int64)
    cand_keys = np.fromiter(
        (min(i, j) * len(reps) + max(i, j) for i, j in cand), dtype=np.int64, count=len(cand)
    )
    proposed = np.isin(keys, cand_keys)

    n_qual = int(qual.sum())
    recall = float(proposed[qual].mean()) if n_qual else float("nan")
    survival = float(proposed.mean())
    print(f"\nRECALL   {recall:.6f}   ({int(proposed[qual].sum()):,} / {n_qual:,})")
    print(f"SURVIVAL {survival:.6f}   -> alignments drop {len(pairs_df):,} -> "
          f"{int(proposed.sum()):,} ({1/max(survival,1e-12):.1f}x fewer)")

    missed = pairs_df.loc[qual & ~proposed]
    kmers = [kmer_set("".join(c), cfg.prefilter_k) for c in chains]
    kmer_recall = float("nan")
    if n_qual:
        kq = pairs_df.loc[qual, "kmer_jaccard"].to_numpy()
        kmer_recall = float((kq >= 0.02).mean())
    out = {
        "dataset": args.dataset,
        "n_representatives": len(reps),
        "n_all_pairs": int(n_all),
        "n_cached_pairs": int(len(pairs_df)),
        "cached_coverage": covered,
        "criterion": {
            "identity_threshold": cfg.identity_threshold,
            "coverage_threshold": cfg.coverage_threshold,
            "min_alignment_length": cfg.min_alignment_length,
        },
        "n_qualifying_pairs": n_qual,
        "blast": {**bstats, "seconds": blast_seconds},
        "recall": recall,
        "survival": survival,
        "n_missed_qualifying": int(len(missed)),
        "missed_examples": missed.head(20).to_dict("records"),
        "missed_identity_quantiles": (
            {f"p{q}": float(np.percentile(missed["identity"], q)) for q in (10, 50, 90)}
            if len(missed)
            else {}
        ),
        "missed_alignment_length_quantiles": (
            {f"p{q}": float(np.percentile(missed["alignment_length"], q)) for q in (10, 50, 90)}
            if len(missed)
            else {}
        ),
        "reference_kmer_prefilter_recall_at_0.02": kmer_recall,
    }
    if len(missed):
        print("\nmissed qualifying pairs: identity "
              f"{out['missed_identity_quantiles']}, length "
              f"{out['missed_alignment_length_quantiles']}")
    print(f"\n(for comparison, the 3-mer Jaccard >= 0.02 prefilter's recall on the "
          f"same qualifying pairs: {kmer_recall:.6f})")

    dest = Path(args.out) if args.out else root / "artifacts" / "reports" / "blast_prefilter_validation.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
