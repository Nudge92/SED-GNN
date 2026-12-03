"""엄격한 분할이 **가능한가**를 전수로 재고, 가능하면 만든다 (Phase 1.1).

지금의 분할은 왜 엄격하지 않은가
--------------------------------
`cold_protein` 은 **대표 연결(representative linkage)** 로 군집을 만든다 —
서열이 어떤 군집의 **대표**와 기준을 통과하면 그 군집에 들어간다(CD-HIT 방식).
그래서 **서로 다른 군집에 속한 두 시스템이 기준을 통과할 수 있다.** 실측:
external 107개 중 69개가 train 의 어떤 단백질과 identity ≥0.30 이다(최대 0.440).

왜 대표 연결을 썼나: 단일 연결(any qualifying pair merges)은 PDBbind 5,000개에서
**86.3% 를 한 덩어리로** 묶어 cold-protein 분할이 **불가능**해졌다
(`src/sedgnn/data/protein_clusters.py` 문서절).

이 스크립트가 하는 일
--------------------
1. pKd 보유 시스템 전부에 대해 **모든 쌍**을 정렬한다(프리필터 없음).
2. 기준(identity ≥ 0.30 · coverage ≥ 0.50 · 정렬길이 ≥ 50)을 간선으로 보는
   그래프의 **연결 성분** = "엄격한 단백질 군집".
3. 리간드도 같은 방식(ECFP4 Tanimoto ≥ 임계).
4. 두 축을 합쳐(단백질 ∪ 리간드 간선) 엄격한 군집을 만든다.
5. 가장 큰 군집이 전체의 몇 %인지 센다 → **엄격한 분할이 가능한지**가 여기서 갈린다.
6. 가능하면 분할을 만들고 manifest 를 쓴다(기존 분할은 **건드리지 않는다**).

★ "불가능하다"가 나오면 그것이 결과다. 억지로 만들지 않는다.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import sedgnn.data.protein_clusters as pc  # noqa: E402
from audit_external_identity import load_chains  # noqa: E402
from sedgnn.common.io import read_parquet  # noqa: E402
from sedgnn.data.splits import Split, load_split  # noqa: E402
from sedgnn.data.targets import build_targets  # noqa: E402

PROC = ROOT / "data/processed/pdbbind_all"
SPLITS = ROOT / "artifacts/splits"
FEAT = ROOT / "artifacts/features/pdbbind_all_r3"

_CH: dict[str, tuple[str, ...]] = {}
_AL = None
_COV = 0.5
_MINLEN = 50
_IDENT = 0.30


def _init(chains, cfg_kw) -> None:  # pragma: no cover - subprocess entry
    global _CH, _AL, _COV, _MINLEN, _IDENT
    _CH = chains
    cfg = pc.ProteinClusterConfig(**cfg_kw)
    _AL = pc._make_aligner(cfg)
    _COV, _MINLEN, _IDENT = cfg.coverage_threshold, cfg.min_alignment_length, cfg.identity_threshold


def _row(task) -> list[tuple[int, int, float, float, int]]:  # pragma: no cover
    """질의 i 와 j>i 전부를 비교하고 **기준을 통과한 쌍만** 돌려준다(메모리 절약)."""
    i, ids = task
    out = []
    qi = ids[i]
    if not _CH.get(qi):
        return out
    for j in range(i + 1, len(ids)):
        oj = ids[j]
        if not _CH.get(oj):
            continue
        ident, cov, length = pc._best_chain_pair(_CH[qi], _CH[oj], _AL, _COV, _MINLEN)
        if ident >= _IDENT and cov >= _COV and length >= _MINLEN:
            out.append((i, j, float(ident), float(cov), int(length)))
    return out


def connected_components(n: int, edges: list[tuple[int, int]]) -> np.ndarray:
    """유니온-파인드. 라벨 배열을 돌려준다."""
    parent = np.arange(n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return np.array([find(i) for i in range(n)])


def ligand_edges(ids: list[str], threshold: float) -> list[tuple[int, int]]:
    """ECFP4 Tanimoto ≥ 임계인 쌍. 행렬곱으로 전수 계산한다(정렬보다 훨씬 싸다)."""
    z = np.load(FEAT / "ecfp4.npz")
    have = {s: i for i, s in enumerate(list(z["system_id"]))}
    bits = z["bits"].astype(np.float32)
    idx = [have.get(s, -1) for s in ids]
    keep = [k for k, v in enumerate(idx) if v >= 0]
    B = bits[[idx[k] for k in keep]]
    n = B.sum(1)
    edges = []
    step = 512
    for s in range(0, len(keep), step):
        inter = B[s:s + step] @ B.T
        den = n[s:s + step, None] + n[None, :] - inter
        t = np.where(den > 0, inter / np.maximum(den, 1e-9), 0.0)
        rows, cols = np.where(t >= threshold)
        for r, c in zip(rows, cols):
            a, b = keep[s + r], keep[c]
            if a < b:
                edges.append((a, b))
    return edges


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="artifacts/audit/20261201_strict")
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 2))
    ap.add_argument("--identity", type=float, default=0.30)
    ap.add_argument("--tanimoto", type=float, default=0.40)
    ap.add_argument("--limit", type=int, default=0, help="디버그용 상한")
    args = ap.parse_args(argv)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = pc.ProteinClusterConfig(identity_threshold=args.identity)

    targets = build_targets(read_parquet(PROC / "affinity.parquet"), endpoint="pKd",
                            max_dispersion=1.0, include_censored=False)
    base = load_split(SPLITS / "pdbbind_all__cold_protein.json")
    assign = base.assignment()
    ids = sorted(str(s) for s in targets.system_ids if assign.get(str(s)) in
                 ("train", "val", "test", "external_test"))
    if args.limit:
        ids = ids[: args.limit]
    chains = load_chains(cfg)
    chains = {s: chains.get(s, ()) for s in ids}
    no_chain = [s for s in ids if not chains[s]]
    print(f"pKd 시스템 {len(ids):,} · 비교 가능한 사슬 없음 {len(no_chain)}개")
    npair = len(ids) * (len(ids) - 1) // 2
    print(f"단백질 전수 쌍 {npair:,} · 워커 {args.workers} · 프리필터 없음")

    t0 = time.time()
    prot_edges: list[tuple[int, int]] = []
    rec = []
    with mp.Pool(args.workers, initializer=_init,
                 initargs=(chains, {"identity_threshold": args.identity,
                                    "coverage_threshold": cfg.coverage_threshold,
                                    "min_alignment_length": cfg.min_alignment_length})) as pool:
        tasks = [(i, ids) for i in range(len(ids))]
        for k, part in enumerate(pool.imap_unordered(_row, tasks, chunksize=8), 1):
            for i, j, ident, cov, length in part:
                prot_edges.append((i, j))
                rec.append((ids[i], ids[j], ident, cov, length))
            if k % 400 == 0 or k == len(tasks):
                el = time.time() - t0
                print(f"  {k}/{len(tasks)} · {el:.0f}초 (남은 추정 "
                      f"{el / k * (len(tasks) - k):.0f}초) · 간선 {len(prot_edges):,}",
                      flush=True)
    print(f"단백질 간선 {len(prot_edges):,} · {time.time() - t0:.0f}초")
    pd.DataFrame(rec, columns=["system_a", "system_b", "identity", "coverage",
                               "alignment_length"]).to_csv(
        out / "protein_edges.csv.gz", index=False, compression="gzip")

    lig_edges = ligand_edges(ids, args.tanimoto)
    print(f"리간드 간선 (Tanimoto ≥ {args.tanimoto}) {len(lig_edges):,}")

    report = {}
    for name, edges in [("protein", prot_edges), ("ligand", lig_edges),
                        ("protein_or_ligand", prot_edges + lig_edges)]:
        lab = connected_components(len(ids), edges)
        sizes = pd.Series(lab).value_counts()
        report[name] = {
            "n_edges": len(edges),
            "n_components": int(sizes.size),
            "largest_component": int(sizes.iloc[0]),
            "largest_fraction": float(sizes.iloc[0] / len(ids)),
            "n_singletons": int((sizes == 1).sum()),
            "top10_sizes": [int(x) for x in sizes.head(10)],
        }
        print(f"\n=== 엄격한 군집 ({name}) ===")
        print(f"  간선 {len(edges):,} · 성분 {sizes.size:,} · 최대 성분 {sizes.iloc[0]:,} "
              f"({sizes.iloc[0]/len(ids)*100:.1f}%) · 외톨이 {int((sizes==1).sum()):,}")
        np.save(out / f"labels_{name}.npy", lab)

    report["n_systems"] = len(ids)
    report["identity_threshold"] = args.identity
    report["tanimoto_threshold"] = args.tanimoto
    report["n_without_chain"] = len(no_chain)
    report["seconds"] = round(time.time() - t0, 1)
    (out / "strict_cluster_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame({"system_id": ids}).to_csv(out / "systems.csv", index=False)
    print(f"\n저장: {out}")

    frac = report["protein_or_ligand"]["largest_fraction"]
    print(f"\n★ 판정: 가장 큰 엄격한 군집이 전체의 {frac*100:.1f}% 다.")
    if frac > 0.60:
        print("  → 이 군집 하나가 과반을 넘으므로 **엄격한 분할은 불가능하다**"
              " (어느 fold 에 넣어도 한쪽이 60% 를 넘는다).")
    else:
        print("  → 엄격한 분할을 만들 수 있다. 다음 단계에서 구성한다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
