"""검증(val) ↔ 외부 평가셋 유사성을 보완한 분할 (항목 4).

문제
----
Phase 1 의 전수 측정에서 **external 107개 중 10개가 val 과 단백질 동일성 ≥0.9**
(1개는 1.000)였다. val 은 조기 종료와 모델 선택에 쓰이므로 이것은 **선택 수준의
누출 통로**다 — 학습 라벨이 흘러간 것은 아니지만 "external 에서 가장 좋은 모델"을
고르는 과정이 external 과 비슷한 데이터를 봤다.

보완
----
**val 에서** external 과 기준을 넘는 시스템을 덜어낸다. external 은 건드리지 않는다
(그래야 기존 external 숫자와 비교할 수 있다). train 도 건드리지 않는다
(train↔external 은 이미 깨끗하다 — 최대 identity 0.440).

기준은 분할에 쓴 것과 같다: identity ≥0.30 & coverage ≥0.50 & 정렬길이 ≥50,
또는 리간드 ECFP4 Tanimoto ≥0.40. **두 문턱(0.30 / 0.90)의 결과를 다 센다.**

★ 기존 분할·결과는 **건드리지 않는다.** 새 manifest 를 다른 이름으로 쓴다.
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
    for s in range(0, len(keep), 512):
        inter = B[s:s + 512] @ B.T
        den = n[s:s + 512, None] + n[None, :] - inter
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
    ap.add_argument("--out", default="artifacts/audit/20261201_valclean")
    ap.add_argument("--dataset", default="pdbbind_all")
    args = ap.parse_args(argv)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    base = load_split(SPLITS / f"{args.dataset}__cold_protein.json")
    assign = base.assignment()
    ids = pd.read_csv(STRICT / "systems.csv").system_id.astype(str).tolist()
    idset = set(ids)
    fold = {s: assign.get(s, "?") for s in ids}

    pe = pd.read_csv(STRICT / "protein_edges.csv.gz")
    pe = pe[(pe.system_a.astype(str).isin(idset)) & (pe.system_b.astype(str).isin(idset))]
    lig = ligand_pairs(ids, args.tanimoto)

    rows = []
    bad_sets: dict[str, set[str]] = {}
    for label, thr, use_lig in [
        ("단백질 ≥0.90", 0.90, False),
        (f"단백질 ≥{args.identity:.2f}", args.identity, False),
        (f"단백질 ≥{args.identity:.2f} 또는 리간드 ≥{args.tanimoto:.2f}", args.identity, True),
    ]:
        bad: set[str] = set()
        sub = pe[pe.identity >= thr]
        for a, b in zip(sub.system_a.astype(str), sub.system_b.astype(str)):
            if fold.get(a) == "val" and fold.get(b) == "external_test":
                bad.add(a)
            elif fold.get(b) == "val" and fold.get(a) == "external_test":
                bad.add(b)
        if use_lig:
            for a, b in lig:
                if fold.get(a) == "val" and fold.get(b) == "external_test":
                    bad.add(a)
                elif fold.get(b) == "val" and fold.get(a) == "external_test":
                    bad.add(b)
        nval = sum(1 for s in ids if fold[s] == "val")
        rows.append(dict(기준=label, val_원래=nval, 덜어낸_val=len(bad),
                         val_남음=nval - len(bad),
                         남은_비율=round((nval - len(bad)) / max(1, nval) * 100, 1)))
        bad_sets[label] = bad

    t = pd.DataFrame(rows)
    print("=== val 에서 external 과 비슷한 것을 덜어내면 ===")
    print(t.to_string(index=False))
    t.to_csv(out / "val_clean_counts.csv", index=False)

    # 가장 엄격한 기준(단백질 또는 리간드)으로 분할을 만든다
    key = rows[-1]["기준"]
    drop = bad_sets[key]
    val_keep = sorted(s for s in ids if fold[s] == "val" and s not in drop)
    split = Split(
        scheme="valclean",
        train=sorted(s for s in ids if fold[s] == "train"),
        val=val_keep,
        test=sorted(s for s in ids if fold[s] == "test"),
        discarded=sorted(set(base.discarded) | drop),
        external_test=sorted(base.external_test),
        stats={
            "built_from": "cold_protein",
            "criterion": key,
            "identity_threshold": args.identity,
            "tanimoto_threshold": args.tanimoto,
            "n_val_dropped": len(drop),
            "note": ("val 에서 external 과 기준을 넘는 시스템을 덜어냈다. train·test·"
                     "external 은 건드리지 않았다. val 은 조기 종료·모델 선택에 쓰이므로 "
                     "선택 수준 누출 통로를 막는 것이 목적이다"),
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
    mf = SPLITS / f"{args.dataset}__valclean.json"
    mf.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    load_split(mf)
    (out / "val_clean_summary.json").write_text(json.dumps({
        "counts": payload["counts"], "rows": rows, "criterion_used": key,
        "n_val_dropped": len(drop), "manifest": str(mf.relative_to(ROOT)),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {mf.name} (기준: {key})")
    print(json.dumps(payload["counts"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
