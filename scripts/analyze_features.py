#!/usr/bin/env python
"""Feature 진단 — 결측률·분산·분포·중복. **train fold 만** 본다.

Phase 3 앞부분. val/test 를 보면 그 자체가 선택 누수다.
SHAP 은 `shap` 패키지를 쓰지 않는다(numpy 2 와 세그폴트 이력) — XGBoost 내장
`pred_contribs`(TreeSHAP)로 낸다.
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="artifacts/features/pdbbind_all")
    ap.add_argument("--models", default="artifacts/models/pdbbind_all/cold_protein")
    ap.add_argument("--out", default="artifacts/audit/20261130_features")
    a = ap.parse_args()

    fdir, mdir = ROOT / a.features, ROOT / a.models
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    feat = pd.read_parquet(fdir / "features.parquet")
    pred = pd.read_parquet(mdir / "predictions.parquet")
    train_ids = set(pred[(pred.model == "static_ligand") & (pred.fold == "train")].system_id)
    tr = feat[feat.system_id.isin(train_ids)].copy()
    print(f"train fold {len(tr):,} 행 · 열 {len(feat.columns):,}")

    skip = {"system_id", "source", "graph_path"}
    cols = [c for c in feat.columns if c not in skip and not c.startswith("ecfp4_")]
    # ★ bool 열(has_*)을 그대로 두면 quantile 이 "boolean subtract" 로 터진다
    num = tr[cols].apply(pd.to_numeric, errors="coerce").astype("float64")

    rows = []
    for c in cols:
        s = num[c]
        nn = int(s.notna().sum())
        v = s.dropna()
        rows.append(dict(
            column=c, group=c.split("_")[0], n_nonnull=nn,
            missing_rate=1.0 - nn / len(tr),
            n_unique=int(v.nunique()),
            std=float(v.std()) if nn > 1 else np.nan,
            p01=float(v.quantile(0.01)) if nn else np.nan,
            p50=float(v.quantile(0.50)) if nn else np.nan,
            p99=float(v.quantile(0.99)) if nn else np.nan,
        ))
    stats = pd.DataFrame(rows)
    stats["flag"] = np.where(stats.n_nonnull == 0, "전량 결측",
                     np.where(stats["n_unique"] <= 1, "상수",
                     np.where(stats.missing_rate > 0.8, "결측 80%↑", "")))
    stats.to_csv(out / "feature_stats.csv", index=False)

    print("\n=== 그룹별 요약 (train fold) ===")
    g = stats.groupby("group").agg(
         열=("column", "size"), 전량결측=("flag", lambda s: (s == "전량 결측").sum()),
         상수=("flag", lambda s: (s == "상수").sum()),
         결측80이상=("flag", lambda s: (s == "결측 80%↑").sum()),
         결측률중앙값=("missing_rate", "median"))
    print(g.sort_values("열", ascending=False).to_string(float_format=lambda x: f"{x:.3f}"))
    print("\n쓸 수 없는 열(전량 결측/상수):", int((stats.flag.isin(["전량 결측", "상수"])).sum()))
    bad = stats[stats.flag.isin(["전량 결측", "상수"])]
    if len(bad):
        print(bad.groupby(["group", "flag"]).size().to_string())

    # ---- 중복: 같은 그룹 안에서 |Spearman| >= 0.95 ----
    usable = stats[(stats.n_nonnull > 0) & (stats["n_unique"] > 1)].column.tolist()
    pairs = []
    for grp, sub in stats[stats.column.isin(usable)].groupby("group"):
        cs = sub.column.tolist()
        if len(cs) < 2:
            continue
        cm = num[cs].corr(method="spearman").abs()
        iu = np.triu_indices(len(cs), 1)
        for i, j in zip(*iu):
            r = cm.iat[i, j]
            if pd.notna(r) and r >= 0.95:
                pairs.append(dict(group=grp, a=cs[i], b=cs[j], abs_spearman=float(r)))
    dup = pd.DataFrame(pairs).sort_values("abs_spearman", ascending=False) if pairs else pd.DataFrame()
    dup.to_csv(out / "redundant_pairs.csv", index=False)
    print(f"\n=== |Spearman| >= 0.95 쌍 (그룹 내) : {len(dup):,} ===")
    if len(dup):
        print(dup.group.value_counts().to_string())
        print("\n가장 센 10쌍:")
        print(dup.head(10).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        # 그룹별로 몇 개까지 줄일 수 있나 (연결 성분)
        import collections
        for grp, sub in dup.groupby("group"):
            parent: dict[str, str] = {}
            def find(x):
                parent.setdefault(x, x)
                while parent[x] != x:
                    parent[x] = parent[parent[x]]; x = parent[x]
                return x
            for _, r in sub.iterrows():
                ra, rb = find(r.a), find(r.b)
                if ra != rb:
                    parent[ra] = rb
            members = [c for c in usable if c.split("_")[0] == grp]
            comps = collections.Counter(find(c) for c in members)
            print(f"  {grp}: 쓸 수 있는 열 {len(members)} → 중복 묶음으로 보면 {len(comps)}개")

    print(f"\n저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
