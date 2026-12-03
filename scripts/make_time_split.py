"""시간 기준 분할 — "학습 컷오프 이후에 공개된 복합체"로 평가한다 (Phase 4).

왜
--
`cold_protein` 분할은 **비슷한 단백질**을 학습과 평가에 같이 두지 않는다. 그래도
빠진 질문이 하나 있다: **"이 모델을 2014년에 만들었다면 그 뒤에 나온 구조에서
작동했을까?"** 실제 사용 상황이 그렇다 — 모델은 과거 데이터로 만들고 미래 분자에 쓴다.

어떻게
------
군집 단위로 자른다. **군집 전원이 컷오프 이후에 공개된** 단백질 군집만 test 로 보낸다.
그래서 test 는 train 과 **시간으로도, 단백질 군집으로도** 떨어져 있다.

* test  = min(release_year) > 컷오프 인 군집 (CASF external 군집은 제외)
* train = release_year ≤ 컷오프 이고 test 군집이 아닌 것
* val   = train 군집에서 떼어 낸 15% (군집 단위 · seed 고정)
* discarded = 컷오프 이후지만 **옛 군집**에 속한 것 = "같은 표적의 새 구조".
  시간 규칙을 엄격히 지키려고 버린다.
* external_test = 원래 CASF 목록 그대로 둔다

★★ 두 가지 한계를 먼저 적는다.

1. **새 독립 평가셋이 아니다.** 실측(2026-11-30): test 중 pKd 라벨이 있는 466개는
   **전부** 예전 fold 에 있던 것이다 — train 128 · val 173 · test 165 ·
   완전 새것 **0개**. 모델 입장에서는 깨끗하지만(이 분할에서 학습에 안 쓴다)
   **연구자가 이미 본** 복합체다. 그래서 결과는 **탐색적**으로만 적는다.
2. ★ **이 분할의 external 숫자는 읽으면 안 된다.** external 은 system_id 로만
   예약되고 **군집으로는 예약되지 않는다**. 실측: external 285개 중 **237개(83.2%)**
   가 train 과 단백질 군집을 공유한다(cold_protein 에서는 0개). 그래서 같은 모델의
   external MAE 가 1.2366 → **1.0560** 으로 좋아진다. 모델이 좋아진 게 아니라
   **비슷한 단백질을 학습에 허용한 것**이다.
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

from sedgnn.data.splits import Split, load_split  # noqa: E402

PROC = ROOT / "data/processed/pdbbind_all"
SPLITS = ROOT / "artifacts/splits"


def build_time_split(
    systems: pd.DataFrame,
    registry: pd.DataFrame,
    external: set[str],
    cutoff: int,
    val_cluster_frac: float = 0.15,
    seed: int = 0,
) -> tuple[Split, dict]:
    """순수 함수 — 파일을 읽지도 쓰지도 않는다. 그래서 테스트할 수 있다.

    `systems`: system_id, release_year · `registry`: system_id, protein_group
    """
    d = systems.merge(registry[["system_id", "protein_group"]], on="system_id", how="left")
    if d.protein_group.isna().any():
        raise ValueError(f"군집이 없는 시스템 {int(d.protein_group.isna().sum())}개")
    ext_clusters = set(d[d.system_id.isin(external)].protein_group)
    first_year = d.groupby("protein_group").release_year.min()
    new_clusters = set(first_year.index[first_year > cutoff]) - ext_clusters

    is_ext = d.system_id.isin(external)
    in_new = d.protein_group.isin(new_clusters)
    test = sorted(d.system_id[in_new & ~is_ext])
    old_pool = d[~in_new & ~is_ext]
    train_all = sorted(old_pool.system_id[old_pool.release_year <= cutoff])
    discarded = sorted(old_pool.system_id[old_pool.release_year > cutoff])

    # val 은 **군집 단위**로 뗀다. 시스템 단위로 떼면 같은 단백질이 train·val 양쪽에
    # 남아서 조기 종료·모델 선택이 낙관적으로 기운다.
    grp = d.set_index("system_id").protein_group
    tr_clusters = sorted(set(grp.reindex(train_all)))
    rng = np.random.default_rng(seed)
    # ★ `max(1, ...)` 로 쓰면 비율 0 을 줘도 군집 1개를 val 로 떼어 간다 —
    #   "val 없이" 를 요청했는데 학습 데이터가 줄어든다. 테스트가 잡았다.
    k = 0 if (val_cluster_frac <= 0 or not tr_clusters) else max(
        1, int(round(len(tr_clusters) * val_cluster_frac))
    )
    pick = rng.permutation(len(tr_clusters))[:k]
    val_clusters = {tr_clusters[i] for i in pick}
    val = sorted(s for s in train_all if grp[s] in val_clusters)
    train = sorted(s for s in train_all if grp[s] not in val_clusters)

    split = Split(
        scheme=f"time{cutoff}", train=train, val=val, test=test,
        discarded=discarded, external_test=sorted(external),
        stats={
            "cutoff_year": cutoff, "val_cluster_frac": val_cluster_frac, "seed": seed,
            "n_new_clusters": len(new_clusters),
            "note": ("군집 전원이 컷오프 이후인 군집만 test. ★ 새 독립 평가셋이 아니다 — "
                     "pKd 라벨 보유분은 전부 예전 fold 에 있던 시스템이다. "
                     "★ 이 분할의 external 은 군집으로 예약되지 않아 오염돼 있다"),
        },
    )

    # ---- 누출 검사 (실패하면 분할을 쓰지 않는다)
    cluster_of = {name: set(grp[s] for s in ids) for name, ids in
                  {"train": train, "val": val, "test": test}.items()}
    for a in ("val", "test"):
        shared = cluster_of[a] & cluster_of["train"]
        if shared:
            raise ValueError(f"{a} 와 train 이 단백질 군집 {len(shared)}개를 공유한다")
    yr = d.set_index("system_id").release_year
    bad_year = [s for s in test if yr[s] <= cutoff]
    if bad_year:
        raise ValueError(f"test 에 컷오프 이전 구조 {len(bad_year)}개")
    overlap = (set(train) & set(val)) | (set(train) & set(test)) | (set(val) & set(test))
    if overlap:
        raise ValueError(f"fold 끼리 시스템 {len(overlap)}개 겹친다")

    # external 오염 정도를 **측정해서 돌려준다** (주장하지 않고 수치로 남긴다)
    tr_clusters_all = cluster_of["train"] | cluster_of["val"]
    ext_shared = ext_clusters & tr_clusters_all
    ext_contaminated = sum(1 for s in external if grp.get(s) in ext_shared)
    info = {
        "n_new_clusters": len(new_clusters),
        "external_protein_clusters_shared_with_train": len(ext_shared),
        "external_systems_contaminated": int(ext_contaminated),
        "external_total": len(external),
    }
    return split, info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cutoff", type=int, default=2014)
    ap.add_argument("--val-cluster-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", default="pdbbind_all")
    args = ap.parse_args(argv)

    systems = pd.read_parquet(PROC / "systems.parquet", columns=["system_id", "release_year"])
    registry = pd.read_parquet(SPLITS / f"{args.dataset}_registry.parquet")
    base = load_split(SPLITS / f"{args.dataset}__cold_protein.json")

    split, info = build_time_split(
        systems, registry, set(base.external_test), args.cutoff,
        args.val_cluster_frac, args.seed,
    )
    counts = {k: len(v) for k, v in dict(
        train=split.train, val=split.val, test=split.test,
        discarded=split.discarded, external_test=split.external_test).items()}
    payload = {
        "scheme": split.scheme, "train": split.train, "val": split.val, "test": split.test,
        "discarded": split.discarded, "external_test": split.external_test,
        "counts": counts, "stats": {**split.stats, **info}, "split_hash": split.hash,
    }
    out = SPLITS / f"{args.dataset}__{split.scheme}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    load_split(out)          # 되읽어 해시 검증 (불변성 계약)

    print(f"저장: {out.name}")
    print(json.dumps(counts, ensure_ascii=False, indent=2))
    print(f"새 군집 {info['n_new_clusters']:,} · 군집 가로지름 0 · 연도 위반 0 · fold 겹침 0")
    print(f"\n★ external 오염(이 분할): 군집 {info['external_protein_clusters_shared_with_train']}개 공유 → "
          f"{info['external_systems_contaminated']}/{info['external_total']}개 "
          f"({info['external_systems_contaminated'] / max(1, info['external_total']) * 100:.1f}%) "
          "→ **이 분할의 external 숫자는 읽지 말 것**")
    old = base.assignment()
    seen = pd.Series([old.get(s, "?") for s in split.test]).value_counts()
    print("\n★ test 가 예전에 어느 fold 였나 (연구자 수준 노출):")
    print(seen.to_string())
    print(f"  완전히 새로 보는 것: {int(seen.get('discarded', 0)):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
