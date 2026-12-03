"""What does the prefilter's lost recall cost the cold-protein split?

``validate_blast_prefilter.py`` measures recall in pairs. Pairs are not the
quantity that matters: what matters is whether a test protein ends up
homologous to a training protein. This script measures that directly, using the
cached complete all-pairs alignment of the 5,000-system PDBbind run as the
ground truth for "homologous".

    1. groups_full  = clusters from the complete pair table
    2. groups_blast = clusters from the SAME table restricted to the pairs BLAST
       proposes (so the only difference is the prefilter)
    3. for each, build the cold-protein split and count, using the COMPLETE
       table, how many train x test system pairs meet the homology criterion

Step 3 has a second purpose. Representative (CD-HIT) linkage does not promise
that members of different clusters are dissimilar -- only that each member is
similar to its own representative -- so even groups_full admits some cross-fold
homology. Reporting the prefilter's cost without that baseline would blame the
prefilter for a property of the linkage.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sedgnn.data.blast_prefilter import blast_candidate_pairs  # noqa: E402
from sedgnn.data.protein_clusters import (  # noqa: E402
    ProteinClusterConfig,
    _chains_of,
    representative_clusters,
)
from sedgnn.data.registry import Registry, build_ligand_groups  # noqa: E402
from sedgnn.data.splits import make_split  # noqa: E402


def _groups_from_pairs(reps, chains, qualifying) -> dict[str, str]:
    length_of = {r: sum(len(c) for c in ch) for r, ch in zip(reps, chains)}
    clusters = representative_clusters(reps, qualifying, length_of)
    out: dict[str, str] = {}
    for rank, (_root, members) in enumerate(
        sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    ):
        for m in members:
            out[m] = f"P{rank:05d}"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pdbbind_full")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--evalue", type=float, default=1000.0)
    args = ap.parse_args()

    root = Path(args.root)
    pairs = pd.read_parquet(root / "artifacts" / "splits" / f"{args.dataset}_alignment_cache.parquet")
    proc = root / "data" / "processed" / args.dataset
    systems = pd.read_parquet(proc / "systems.parquet")
    side = pd.read_parquet(proc / "systems_side.parquet")
    sequences = {
        s: json.loads(str(r))
        for s, r in zip(side["system_id"].astype(str), side["chain_sequences"])
    }
    cfg = ProteinClusterConfig()

    reps = sorted(set(pairs["system_a"].astype(str)) | set(pairs["system_b"].astype(str)))
    chains = [_chains_of(sequences, r, cfg) for r in reps]
    idx = {r: i for i, r in enumerate(reps)}
    n = len(reps)

    a = pairs["system_a"].astype(str).to_numpy()
    b = pairs["system_b"].astype(str).to_numpy()
    qual_mask = (
        (pairs["identity"].to_numpy() >= cfg.identity_threshold)
        & (pairs["coverage"].to_numpy() >= cfg.coverage_threshold)
        & (pairs["alignment_length"].to_numpy() >= cfg.min_alignment_length)
    )
    qual_full = {
        (x, y) if x <= y else (y, x) for x, y in zip(a[qual_mask], b[qual_mask])
    }
    print(f"{n:,} representatives, {len(pairs):,} aligned pairs, "
          f"{len(qual_full):,} qualifying")

    cand, bstats = blast_candidate_pairs(chains, evalue=args.evalue, threads=args.threads)
    ai = np.asarray([idx[x] for x in a])
    bi = np.asarray([idx[x] for x in b])
    keys = np.minimum(ai, bi).astype(np.int64) * n + np.maximum(ai, bi).astype(np.int64)
    ck = np.fromiter((min(i, j) * n + max(i, j) for i, j in cand), dtype=np.int64, count=len(cand))
    proposed = np.isin(keys, ck)
    m = qual_mask & proposed
    qual_blast = {(x, y) if x <= y else (y, x) for x, y in zip(a[m], b[m])}
    print(f"blast proposes {len(cand):,} pairs; qualifying among them: {len(qual_blast):,}"
          f"  (pair recall {len(qual_blast)/max(len(qual_full),1):.4f})")

    # --- exact-construct members per representative, so groups cover all systems
    seq_key: dict[str, list[str]] = defaultdict(list)
    for sid in systems["system_id"].astype(str):
        ch = _chains_of(sequences, sid, cfg)
        seq_key["|".join(sorted(ch)) if ch else f"iso::{sid}"].append(sid)
    rep_of_key = {k: v[0] for k, v in seq_key.items()}
    members_of_rep = {rep_of_key[k]: v for k, v in seq_key.items()}

    lmap, _lp, _ls = build_ligand_groups(systems)
    results = {}
    for label, qualifying in (("full", qual_full), ("blast", qual_blast)):
        rep_groups = _groups_from_pairs(reps, chains, qualifying)
        pmap: dict[str, str] = {}
        for r, gid in rep_groups.items():
            for mem in members_of_rep.get(r, [r]):
                pmap[mem] = gid
        for sid in systems["system_id"].astype(str):
            pmap.setdefault(sid, f"P_ISO_{sid}")
        sizes = pd.Series(list(pmap.values())).value_counts()
        reg = Registry(
            protein_group=pmap,
            ligand_group=lmap,
            protein_pairs=pd.DataFrame(),
            ligand_pairs=pd.DataFrame(),
        )
        split = make_split(
            "cold_protein", systems, reg, seed=0, min_groups_per_fold=10,
            max_largest_group_fraction=0.60,
        )
        train = set(split.folds["train"])
        test = set(split.folds["test"])
        # count qualifying REPRESENTATIVE pairs that straddle train/test
        group_of_sys = pmap
        rep_fold: dict[str, set[str]] = defaultdict(set)
        for sid in train:
            rep_fold["train"].add(sid)
        straddle = 0
        rep_members = {r: members_of_rep.get(r, [r]) for r in reps}
        for (x, y) in qual_full:
            mx, my = rep_members.get(x, [x]), rep_members.get(y, [y])
            x_tr = any(s in train for s in mx); x_te = any(s in test for s in mx)
            y_tr = any(s in train for s in my); y_te = any(s in test for s in my)
            if (x_tr and y_te) or (x_te and y_tr):
                straddle += 1
        test_with_homolog = 0
        train_reps = {r for r in reps if any(s in train for s in rep_members[r])}
        test_reps = {r for r in reps if any(s in test for s in rep_members[r])}
        homolog_of: dict[str, set[str]] = defaultdict(set)
        for (x, y) in qual_full:
            homolog_of[x].add(y); homolog_of[y].add(x)
        test_reps_with = sum(1 for r in test_reps if homolog_of[r] & train_reps)
        results[label] = {
            "n_groups": int(len(sizes)),
            "largest_group": int(sizes.iloc[0]),
            "largest_group_fraction": float(sizes.iloc[0] / len(pmap)),
            "n_train": len(train),
            "n_test": len(test),
            "n_discarded_for_external": int(split.stats.get("counts", {}).get("discarded", 0)),
            "straddling_qualifying_rep_pairs": straddle,
            "test_reps_with_a_train_homolog": test_reps_with,
            "n_test_reps": len(test_reps),
            "test_reps_with_a_train_homolog_fraction": (
                test_reps_with / len(test_reps) if test_reps else float("nan")
            ),
        }
        print(f"\n[{label}] groups {results[label]['n_groups']:,} "
              f"largest {results[label]['largest_group']} "
              f"({results[label]['largest_group_fraction']*100:.1f}%) | "
              f"train {len(train)} test {len(test)}")
        print(f"        train-test straddling homologous rep pairs: {straddle:,}")
        print(f"        test representatives with >=1 train homolog: "
              f"{test_reps_with}/{len(test_reps)} "
              f"({results[label]['test_reps_with_a_train_homolog_fraction']*100:.2f}%)")

    out = {
        "dataset": args.dataset,
        "ground_truth": "complete all-pairs alignment cache",
        "n_representatives": n,
        "n_qualifying_pairs_full": len(qual_full),
        "n_qualifying_pairs_blast": len(qual_blast),
        "pair_recall": len(qual_blast) / max(len(qual_full), 1),
        "blast": bstats,
        "cold_protein": results,
    }
    dest = root / "artifacts" / "reports" / "prefilter_leakage_impact.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
