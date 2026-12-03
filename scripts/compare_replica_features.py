#!/usr/bin/env python
"""복제본 3개로 MD 열 105개가 채워진 뒤, MD 가 실제로 돕는가.

배경
----
복제본이 1개일 때 `md_*__between_replica_std` 105열은 **전 데이터 결측**이었다.
그래서 "MD 는 돕지 않는다"는 판정은 **md 열 107개만 가지고** 낸 것이었다.
복제본 3개를 등재하고 재featurize 하니 212개가 다 찼다(+`fus_*` 9개).
이 스크립트는 같은 판정 기계로 두 가지를 본다.

  (가) 같은 저장소 안에서  — `static_ligand_md` vs `static_ligand` 등
  (나) 저장소끼리        — 같은 모델의 1복제본 예측 vs 3복제본 예측
                           (열을 105개 더 줬는데 예측이 달라졌는가)

쓰는 법:
    python scripts/compare_replica_features.py \
        --old artifacts/models/pdbbind_all/cold_protein \
        --new artifacts/models/pdbbind_all_r3/cold_protein \
        --features artifacts/features/pdbbind_all_r3 \
        --registry artifacts/splits/pdbbind_all_registry.parquet \
        --out-dir artifacts/audit/20261130_replicas
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from distill_verdicts_fdr import bh_fdr, cluster_sign_permutation  # noqa: E402
from seed_spread import md_cohort, verdicts  # noqa: E402

# 같은 저장소 안의 비교: (이름, 대상, 기준) — ΔMAE < 0 이면 대상이 낫다
WITHIN = [
    ("A MD추가", "static_ligand_md", "static_ligand"),
    ("B 전체열", "full_tabular", "static_ligand"),
    ("C MD단독", "md_only", "train_median"),
    ("D 에너지추가", "static_ligand_energy", "static_ligand"),
    ("E 에너지음성대조", "static_ligand_energy_SHUFFLED", "static_ligand_energy"),
]
# 저장소끼리 비교할 모델
ACROSS = ["static_ligand_md", "full_tabular", "md_only", "static_ligand"]
FOLDS = ("test", "external_test")


def _load(d: pathlib.Path) -> pd.DataFrame:
    p = pd.read_parquet(d / "predictions.parquet")
    p = p[p.cohort == "full"].copy()
    p["ae"] = (p.y_true - p.y_pred).abs()
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True, help="복제본 1개 모델 디렉터리")
    ap.add_argument("--new", required=True, help="복제본 3개 모델 디렉터리")
    ap.add_argument("--features", required=True)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    old, new = _load(pathlib.Path(a.old)), _load(pathlib.Path(a.new))
    md_ok = md_cohort(a.features)
    group = pd.read_parquet(a.registry).set_index("system_id").protein_group

    # ── 1) MAE 비교 표 ───────────────────────────────────────────────────
    def mae(df: pd.DataFrame, tag: str) -> pd.DataFrame:
        avg = (df.groupby(["model", "fold", "system_id"], as_index=False)
                 .agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean")))
        avg["ae"] = (avg.y_true - avg.y_pred).abs()
        r = avg[avg.fold.isin(FOLDS)].groupby(["model", "fold"]).ae.mean().rename(tag)
        return r

    tbl = pd.concat([mae(old, "복제본1"), mae(new, "복제본3")], axis=1)
    tbl["차이"] = tbl.복제본3 - tbl.복제본1
    tbl = tbl.reset_index().sort_values(["fold", "복제본3"])
    tbl.to_csv(out / "replica_mae_compare.csv", index=False)

    # ── 2) 저장소 안의 축 (예측평균 / 시드별) ─────────────────────────────
    def within(df: pd.DataFrame, tag: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        avg = (df.groupby(["model", "fold", "system_id"], as_index=False)
                 .agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean")))
        avg["ae"] = (avg.y_true - avg.y_pred).abs()
        v1 = verdicts(avg[["model", "fold", "system_id", "ae"]], group, md_ok,
                      by_seed=False, seed=a.seed, axes=WITHIN, folds=FOLDS)
        v2 = verdicts(df[["model", "fold", "seed", "system_id", "ae"]], group, md_ok,
                      by_seed=True, seed=a.seed, axes=WITHIN, folds=FOLDS)
        for v in (v1, v2):
            v.insert(0, "저장소", tag)
        return v1, v2

    o1, o2 = within(old, "복제본1")
    n1, n2 = within(new, "복제본3")
    pd.concat([o1, n1], ignore_index=True).to_csv(out / "within_predavg.csv", index=False)
    pd.concat([o2, n2], ignore_index=True).to_csv(out / "within_perseed.csv", index=False)

    # ── 3) 저장소끼리: 같은 모델의 예측이 달라졌는가 ──────────────────────
    def pooled(df: pd.DataFrame) -> pd.DataFrame:
        g = (df.groupby(["model", "fold", "system_id"], as_index=False)
               .agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean")))
        g["ae"] = (g.y_true - g.y_pred).abs()
        return g

    po, pn = pooled(old), pooled(new)
    rows = []
    for m in ACROSS:
        for fold in FOLDS:
            t = pn[(pn.model == m) & (pn.fold == fold)].set_index("system_id")
            b = po[(po.model == m) & (po.fold == fold)].set_index("system_id")
            ids = t.index.intersection(b.index)
            if len(ids) < 10:
                continue
            pred_diff = float(np.abs(t.loc[ids].y_pred - b.loc[ids].y_pred).max())
            for scope in ("전체", "MD보유"):
                sel = ids if scope == "전체" else ids[ids.isin(md_ok)]
                if len(sel) < 10:
                    continue
                delta = (t.loc[sel].ae - b.loc[sel].ae).to_numpy(float)
                g = group.loc[sel].to_numpy()
                obs, dmae, p = cluster_sign_permutation(delta, g, seed=a.seed)
                rows.append(dict(모델=m, 범위=scope, fold=fold, n=len(sel),
                                 군집=int(pd.unique(g).size), 예측최대차=pred_diff,
                                 군집평균=obs, 참ΔMAE=dmae, p=p))
    across = pd.DataFrame(rows)
    across["p_BH"] = bh_fdr(across.p.to_numpy())
    across["BH유의"] = np.where(across.p_BH < 0.05, "YES", "")
    across["방향"] = np.where(across.참ΔMAE < 0, "3복제본이 낫다", "3복제본이 못하다")
    across = across.sort_values("p_BH").reset_index(drop=True)
    across.to_csv(out / "across_stores.csv", index=False)

    # ── 출력 ────────────────────────────────────────────────────────────
    fmt = lambda v: f"{v:.4f}"  # noqa: E731
    print("── 1) MAE: 복제본 1개 vs 3개 (시드 3개 예측평균) ──")
    print(tbl.to_string(index=False, float_format=fmt))
    print("\n── 2) 저장소 안의 축 · 예측평균 ──")
    cols = ["저장소", "비교", "범위", "fold", "n", "참ΔMAE", "p", "p_BH", "BH유의", "방향"]
    both = pd.concat([o1, n1], ignore_index=True).sort_values(["비교", "범위", "fold", "저장소"])
    print(both[cols].to_string(index=False, float_format=fmt))
    print("\n── 3) 저장소끼리: 열 105개를 더 준 효과 ──")
    print(across.to_string(index=False, float_format=fmt))
    nsig = int((across.p_BH < 0.05).sum())
    print(f"\n저장소끼리 비교 {len(across)}건 · BH 유의 {nsig}건")
    print(f"산출물 → {out}")


if __name__ == "__main__":
    main()
