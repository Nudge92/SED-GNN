"""엄격한 **평가** 분할 — 기존 fold 를 유지하고 위반하는 train 을 덜어낸다.

왜 이 방식인가
--------------
`strict_split.py` 가 측정한 결과: identity ≥0.30 또는 Tanimoto ≥0.40 을 간선으로 보는
**단일 연결** 군집에서 가장 큰 성분이 전체의 **98.2%**(3,999/4,072)다. 즉
"어떤 fold 쌍도 기준을 넘지 않는" 분할은 **구성 자체가 불가능하다** — 데이터를
한 덩어리로 묶어 버린다.

그래서 할 수 있는 것은 다른 질문이다:

  **"평가셋만 엄격하게 깨끗하게 하면 학습 데이터가 얼마나 남는가?"**

기존 `cold_protein` 분할의 fold 를 **그대로 두고**, train 중에서 val/test/external 과
기준을 넘는 시스템을 **덜어낸다**. 평가셋은 건드리지 않는다(그래야 기존 숫자와
비교할 수 있다).

★ 기존 분할·기존 결과는 **삭제하지 않는다.** 새 manifest 를 다른 이름으로 쓴다.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from sedgnn.data.splits import Split, load_split  # noqa: E402

STRICT = ROOT / "artifacts/audit/20261201_strict"
SPLITS = ROOT / "artifacts/splits"
FEAT = ROOT / "artifacts/features/pdbbind_all_r3"


def ligand_pairs(ids: list[str], threshold: float) -> list[tuple[str, str]]:
    z = np.load(FEAT / "ecfp4.npz")
    have = {s: i for i, s in enumerate(list(z["system_id"]))}
    bits = z["bits"].astype(np.float32)
    keep = [(k, have[s]) for k, s in enumerate(ids) if s in have]
    B = bits[[j for _, j in keep]]
    n = B.sum(1)
    out = []
    step = 512
    for s in range(0, len(keep), step):
        inter = B[s:s + step] @ B.T
        den = n[s:s + step, None] + n[None, :] - inter
        t = np.where(den > 0, inter / np.maximum(den, 1e-9), 0.0)
        rr, cc = np.where(t >= threshold)
        for r, c in zip(rr, cc):
            a, b = keep[s + r][0], keep[c][0]
            if a < b:
                out.append((ids[a], ids[b]))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--identity", type=float, default=0.30)
    ap.add_argument("--tanimoto", type=float, default=0.40)
    ap.add_argument("--out", default="artifacts/audit/20261201_strict")
    ap.add_argument("--dataset", default="pdbbind_all")
    args = ap.parse_args(argv)

    out = ROOT / args.out
    base = load_split(SPLITS / f"{args.dataset}__cold_protein.json")
    assign = base.assignment()
    ids = pd.read_csv(STRICT / "systems.csv").system_id.astype(str).tolist()
    idset = set(ids)
    fold_of = {s: assign.get(s, "?") for s in ids}

    # 단백질 간선 (전수 측정 결과 재사용)
    pe = pd.read_csv(STRICT / "protein_edges.csv.gz")
    pe = pe[(pe.identity >= args.identity)]
    prot_edges = [(a, b) for a, b in zip(pe.system_a.astype(str), pe.system_b.astype(str))
                  if a in idset and b in idset]
    lig_edges = ligand_pairs(ids, args.tanimoto)
    print(f"시스템 {len(ids):,} · 단백질 간선 {len(prot_edges):,} · "
          f"리간드 간선 {len(lig_edges):,}")

    EVAL = ("val", "test", "external_test")
    rows = []
    for name, edges in [("단백질만", prot_edges), ("리간드만", lig_edges),
                        ("단백질 ∪ 리간드", prot_edges + lig_edges)]:
        bad: set[str] = set()
        for a, b in edges:
            fa, fb = fold_of.get(a), fold_of.get(b)
            if fa == "train" and fb in EVAL:
                bad.add(a)
            elif fb == "train" and fa in EVAL:
                bad.add(b)
        tr = [s for s in ids if fold_of[s] == "train"]
        kept = [s for s in tr if s not in bad]
        rows.append(dict(기준=name, train_원래=len(tr), 덜어낸_train=len(bad),
                         train_남음=len(kept),
                         남은_비율=round(len(kept) / max(1, len(tr)) * 100, 1)))
        if name == "단백질 ∪ 리간드":
            strict_train = kept
    t = pd.DataFrame(rows)
    print("\n=== 평가셋을 엄격하게 하면 train 이 얼마나 남나 ===")
    print(t.to_string(index=False))

    # 새 분할 manifest (기존 것은 건드리지 않는다)
    split = Split(
        scheme="strict_eval",
        train=sorted(strict_train),
        val=sorted(s for s in ids if fold_of[s] == "val"),
        test=sorted(s for s in ids if fold_of[s] == "test"),
        discarded=sorted(set(ids) - set(strict_train)
                         - {s for s in ids if fold_of[s] in EVAL}),
        external_test=sorted(base.external_test),
        stats={
            "built_from": "cold_protein",
            "identity_threshold": args.identity,
            "tanimoto_threshold": args.tanimoto,
            "note": ("평가 fold 는 cold_protein 그대로. train 중 val/test/external 과 "
                     "기준을 넘는 시스템을 덜어냈다. ★ '엄격한 분할'(어떤 fold 쌍도 "
                     "기준 미달)은 단일 연결 군집이 98.2% 를 한 덩어리로 묶어 "
                     "구성 불가능함을 측정했다"),
            "pruned_from_train": int(len(rows[-1]["덜어낸_train"]) if False
                                     else rows[-1]["덜어낸_train"]),
        },
    )
    payload = {
        "scheme": split.scheme, "train": split.train, "val": split.val, "test": split.test,
        "discarded": split.discarded, "external_test": split.external_test,
        "counts": {k: len(v) for k, v in
                   dict(train=split.train, val=split.val, test=split.test,
                        discarded=split.discarded, external_test=split.external_test).items()},
        "stats": split.stats, "split_hash": split.hash,
    }
    mf = SPLITS / f"{args.dataset}__strict_eval.json"
    mf.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    load_split(mf)                                     # 해시 검증
    t.to_csv(out / "strict_eval_counts.csv", index=False)
    (out / "strict_eval_summary.json").write_text(json.dumps({
        "counts": payload["counts"], "rows": rows,
        "manifest": str(mf.relative_to(ROOT)),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {mf.name}")
    print(json.dumps(payload["counts"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
