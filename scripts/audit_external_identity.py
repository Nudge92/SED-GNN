"""외부 평가셋의 **30% 단백질 동일성 기준**을 프리필터 없이 전수로 확인한다.

왜 다시 재는가
--------------
기존 감사(`audit_fold_similarity.py`)는 `*_protein_pairs.parquet` 를 읽는다. 그 표는
**프리필터를 통과한 쌍만** 담고 있다 — 통과하지 못한 쌍은 애초에 정렬되지 않았으므로
표에 없고, 표를 세면 위반 건수가 **하한**으로만 나온다. 프리필터 재현율은 실측 대상이지
가정할 것이 아니다(다른 프로젝트에서 blastp 기본값이 동족체 9%를 놓쳤다).

그래서 여기서는 외부셋(pKd 107개)에 대해 train·val·test 전부와 **모든 쌍**을 정렬한다.
107 × 3,963 = 424,041쌍. 프리필터는 쓰지 않는다.

같은 기준·같은 정렬기를 쓴다 (`ProteinClusterConfig` 기본값):
identity ≥ 0.30 · coverage ≥ 0.50 · alignment_length ≥ 50 · BLOSUM62 local.

출력
----
`max_identity.csv`      외부 시스템 107개 × 상대 fold별 최대 identity 와 그 상대
`violations.csv`        기준을 통과한 쌍 전부
`summary.json`          문턱별 시스템 수 · 프리필터가 놓친 건수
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

import sedgnn.data.protein_clusters as pc  # noqa: E402

_CH: dict[str, tuple[str, ...]] = {}
_AL = None
_COV = 0.5
_MINLEN = 50


def _init(chains: dict[str, tuple[str, ...]], cfg_kw: dict) -> None:  # pragma: no cover
    global _CH, _AL, _COV, _MINLEN
    _CH = chains
    cfg = pc.ProteinClusterConfig(**cfg_kw)
    _AL = pc._make_aligner(cfg)
    _COV, _MINLEN = cfg.coverage_threshold, cfg.min_alignment_length


def _one(task: tuple[str, tuple[str, ...]]) -> list[tuple[str, str, float, float, int]]:  # pragma: no cover
    q, others = task
    out = []
    for o in others:
        ident, cov, length = pc._best_chain_pair(_CH[q], _CH[o], _AL, _COV, _MINLEN)
        out.append((q, o, float(ident), float(cov), int(length)))
    return out


def load_chains(cfg: pc.ProteinClusterConfig) -> dict[str, tuple[str, ...]]:
    side = pd.read_parquet(ROOT / "data/processed/pdbbind_all/systems_side.parquet")
    seqs: dict[str, object] = {}
    for sid, raw in zip(side.system_id.astype(str), side.chain_sequences):
        try:
            seqs[sid] = json.loads(str(raw))
        except Exception:
            seqs[sid] = {}
    # ★ chain_sequences 는 JSON 문자열이다. 파싱하지 않고 넘기면 정렬기가 '{' 때문에
    #   예외를 내고 identity 0 이 된다 — 그러면 "위반 0건"이라는 **거짓 안심**이 나온다.
    #   (작성 중 실제로 이 실수를 했고, 쌍당 0.0 ms 라는 비현실적인 속도로 들켰다.)
    return {sid: pc._chains_of(seqs, sid, cfg) for sid in seqs}


def folds_from_predictions() -> dict[str, list[str]]:
    pred = pd.read_parquet(ROOT / "artifacts/models/pdbbind_all/cold_protein/predictions.parquet")
    used = pred[pred.model == "static_ligand"][["system_id", "fold"]].drop_duplicates()
    return {f: sorted(sub.system_id.astype(str)) for f, sub in used.groupby("fold")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="artifacts/audit/20261130_phase1")
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 2))
    ap.add_argument("--limit-ext", type=int, default=0, help="디버그: 외부 시스템 수 제한")
    ap.add_argument("--query", choices=["external_test", "train", "val", "test"],
                    default="external_test",
                    help="질의로 쓸 fold. train 을 주면 양성 대조가 된다 — 같은 fold 안에는"
                         " 동족체가 설계상 남아 있으므로 identity 1.0 이 나와야 하고,"
                         " 안 나오면 **측정이 고장난 것**이다")
    ap.add_argument("--control-n", type=int, default=0,
                    help="질의를 N 개로 표집(0=전부). 큰 fold 를 쓸 때만")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = pc.ProteinClusterConfig()
    folds = folds_from_predictions()
    ext = list(folds[args.query])
    if args.control_n and args.control_n < len(ext):
        rng = np.random.default_rng(args.seed)
        ext = sorted(rng.choice(ext, size=args.control_n, replace=False).tolist())
        print(f"★ 질의 fold `{args.query}` 에서 {len(ext)}개 표집 (seed {args.seed})")
    ext = sorted(ext)[: args.limit_ext or None]
    if args.query == "train":
        print("★ 양성 대조 모드: 같은 fold 안이므로 identity 1.0 이 나와야 한다")
    others = {k: folds[k] for k in ("train", "val", "test")}
    chains = load_chains(cfg)
    # ★ 비교할 사슬이 없는 시스템이 있다 — `MIN_CHAIN_LENGTH`(30잔기) 를 넘는 사슬이
    #   하나도 없으면 **서열로는 군집화 자체가 불가능**하다. 그런 시스템은 어떤
    #   군집에도 붙지 못하고 fold 에 그냥 남는다 = 서열 기준 분할이 적용되지 않는다.
    #   멈추지 않고 세어서 보고한다(세지 않으면 "위반 0건"이 그 시스템까지 포함한
    #   것처럼 읽힌다).
    empty = [s for s in ext if not chains.get(s)]
    if empty:
        print(f"★ 비교 가능한 사슬(≥{pc.MIN_CHAIN_LENGTH}잔기)이 없는 질의 시스템 "
              f"{len(empty)}개 → 측정 불가로 분리: {empty[:5]}")
        ext = [s for s in ext if chains.get(s)]
    allo_empty = sum(1 for v in others.values() for s in v if not chains.get(s))

    allo = sorted({s for v in others.values() for s in v if chains.get(s)})
    # 질의가 상대 목록에 들어 있으면 자기 자신과 정렬해 identity 1.0 이 나온다(무의미)
    self_hits = sorted(set(ext) & set(allo))
    npair = len(ext) * len(allo)
    print(f"외부 {len(ext)} × 상대 {len(allo)} = {npair:,}쌍 · 워커 {args.workers} · 프리필터 없음")
    need = {s: chains[s] for s in set(ext) | set(allo)}
    tasks = [(q, tuple(o for o in allo if o != q)) for q in ext]
    if self_hits:
        print(f"  (질의 {len(self_hits)}개는 상대 목록에도 있어 자기 자신을 뺐다)")
    t0 = time.time()
    rows: list[tuple[str, str, float, float, int]] = []
    with mp.Pool(args.workers, initializer=_init,
                 initargs=(need, {"coverage_threshold": cfg.coverage_threshold,
                                  "min_alignment_length": cfg.min_alignment_length})) as pool:
        for i, part in enumerate(pool.imap_unordered(_one, tasks), 1):
            rows.extend(part)
            if i % 10 == 0 or i == len(tasks):
                el = time.time() - t0
                print(f"  {i}/{len(tasks)} 외부 시스템 · {el:.0f}초 "
                      f"(남은 추정 {el / i * (len(tasks) - i):.0f}초)", flush=True)
    pair = pd.DataFrame(rows, columns=["external", "other", "identity", "coverage", "alignment_length"])
    fold_of = {s: f for f, v in folds.items() for s in v}
    pair["other_fold"] = pair.other.map(fold_of)
    print(f"\n정렬 {len(pair):,}쌍 · {time.time() - t0:.0f}초")

    passes = (pair.identity >= cfg.identity_threshold) & (pair.coverage >= cfg.coverage_threshold) \
        & (pair.alignment_length >= cfg.min_alignment_length)
    viol = pair[passes].sort_values("identity", ascending=False)
    tag = "" if args.query == "external_test" else f"_query_{args.query}"
    viol.to_csv(out / f"violations{tag}.csv", index=False)

    # 외부 시스템별 최대 identity (기준 통과한 쌍 중에서)
    recs = []
    for f in ("train", "val", "test"):
        sub = pair[(pair.other_fold == f) & (pair.coverage >= cfg.coverage_threshold)
                   & (pair.alignment_length >= cfg.min_alignment_length)]
        best = sub.sort_values("identity").groupby("external").tail(1).set_index("external")
        for e in ext:
            if e in best.index:
                r = best.loc[e]
                recs.append(dict(external=e, other_fold=f, max_identity=float(r.identity),
                                 nearest=r.other, coverage=float(r.coverage),
                                 alignment_length=int(r.alignment_length)))
            else:
                recs.append(dict(external=e, other_fold=f, max_identity=0.0, nearest="",
                                 coverage=0.0, alignment_length=0))
    mx = pd.DataFrame(recs)
    mx.to_csv(out / f"max_identity{tag}.csv", index=False)

    print(f"\n=== 질의 fold `{args.query}` {len(ext)}개의 단백질 동일성 (전수 · 프리필터 없음) ===")
    tbl = []
    for f in ("train", "val", "test"):
        a = mx[mx.other_fold == f].max_identity.to_numpy()
        tbl.append(dict(상대=f, n=len(a), 중앙=float(np.median(a)),
                        ge_0_30=int((a >= 0.30).sum()), ge_0_50=int((a >= 0.50).sum()),
                        ge_0_90=int((a >= 0.90).sum()), eq_1_00=int((a >= 0.999).sum()),
                        최대=float(a.max())))
    t = pd.DataFrame(tbl)
    print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # 프리필터가 놓친 위반 건수
    cache = pd.read_parquet(ROOT / "artifacts/splits/pdbbind_all_protein_pairs.parquet")
    cached = {(a, b) for a, b in zip(cache.system_a.astype(str), cache.system_b.astype(str))}
    cached |= {(b, a) for a, b in cached}
    in_cache = [(r.external, r.other) in cached for r in viol.itertuples()]
    missed = int(len(in_cache) - sum(in_cache))
    print(f"\n★ 기준 통과 쌍 {len(viol):,}건 중 프리필터 캐시에 **없던** 것: {missed:,}건 "
          f"({missed / max(1, len(viol)) * 100:.1f}%)")
    print("  = 캐시만 세면 이만큼 놓친다. 전수로 재야 하는 이유.")

    (out / f"external_identity_summary{tag}.json").write_text(json.dumps({
        "query_fold": args.query, "n_query": len(ext),
        "n_query_without_comparable_chain": len(empty),
        "query_without_comparable_chain": empty,
        "n_others_without_comparable_chain": allo_empty, "n_pairs_aligned": int(len(pair)),
        "criterion": {"identity": cfg.identity_threshold, "coverage": cfg.coverage_threshold,
                      "min_alignment_length": cfg.min_alignment_length},
        "per_fold": t.to_dict(orient="records"),
        "n_violating_pairs": int(len(viol)),
        "n_violating_pairs_absent_from_prefilter_cache": missed,
        "seconds": round(time.time() - t0, 1),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
