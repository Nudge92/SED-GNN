"""두 예측 저장소를 같은 모델 이름끼리 비교한다 — 군집 부호 순열검정 + BH-FDR.

  python scripts/compare_pred_stores.py --a <A디렉터리> --b <B디렉터리> \
      --label-a attention --label-b mean --out <결과.csv>

A·B 각각 `distill_predictions.parquet` 를 담고 있어야 한다.
음수 = A 가 B 보다 오차 작음.
"""
from __future__ import annotations
import argparse, pathlib
import numpy as np, pandas as pd

B_PERM = 20_000
FOLDS = ("test", "external_test")


def cluster_sign_permutation(delta, groups, *, n_perm=B_PERM, seed=0):
    codes, inv = np.unique(groups, return_inverse=True)
    cl = np.array([delta[inv == i].mean() for i in range(len(codes))])
    obs = float(cl.mean())
    rng = np.random.default_rng(seed)
    flips = rng.choice([-1.0, 1.0], size=(n_perm, len(cl)))
    stats = (flips * cl).mean(axis=1)
    n_ge = int((np.abs(stats) >= abs(obs) - 1e-15).sum())
    # ★ 관측 통계가 정확히 0 이면 (1+n_perm)/n_perm = 1.00005 가 되어 1 을 넘는다.
    #   추정량 자체는 보수적이라 맞지만, p>1 은 뜻이 없으므로 1 로 자른다.
    return obs, float(delta.mean()), min(1.0, (1 + n_ge) / n_perm), len(cl)


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n); run = 1.0
    for k in range(n - 1, -1, -1):
        run = min(run, p[o[k]] * n / (k + 1)); q[o[k]] = run
    return q


def load(d: pathlib.Path) -> pd.DataFrame:
    p = pd.read_parquet(d / "distill_predictions.parquet")
    if "cohort" in p.columns:
        p = p[p.cohort == "full"]
    g = (p.groupby(["model", "fold", "system_id"], as_index=False)
          .agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean")))
    g["ae"] = (g.y_true - g.y_pred).abs()
    return g


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--label-a", default="A"); ap.add_argument("--label-b", default="B")
    ap.add_argument("--registry", default="artifacts/splits/pdbbind_all_registry.parquet")
    ap.add_argument("--features", default="artifacts/features/pdbbind_all")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    A, Bd = load(pathlib.Path(a.a)), load(pathlib.Path(a.b))
    group = pd.read_parquet(a.registry).set_index("system_id").protein_group
    feat = pd.read_parquet(pathlib.Path(a.features) / "features.parquet")[["system_id", "has_md"]]
    audit = pd.read_csv(pathlib.Path(a.features) / "dynamic_nodes_audit.csv")
    md_ok = set(feat[feat.has_md.astype(bool)].system_id) & set(audit[audit.status == "ok"].system_id)

    rows = []
    for m in sorted(set(A.model) & set(Bd.model)):
        for fold in FOLDS:
            x = A[(A.model == m) & (A.fold == fold)].set_index("system_id")
            y = Bd[(Bd.model == m) & (Bd.fold == fold)].set_index("system_id")
            common = x.index.intersection(y.index)
            for scope in ("전체", "MD보유"):
                ids = common if scope == "전체" else common.intersection(md_ok)
                if len(ids) < 10:
                    continue
                d = (x.ae.loc[ids] - y.ae.loc[ids]).to_numpy()
                cm, dmae, p, k = cluster_sign_permutation(d, group.loc[ids].to_numpy())
                rows.append(dict(모델=m, fold=fold, 범위=scope, n=len(ids), 군집수=k,
                                 **{f"MAE_{a.label_a}": round(x.ae.loc[ids].mean(), 4),
                                    f"MAE_{a.label_b}": round(y.ae.loc[ids].mean(), 4)},
                                 군집평균=round(cm, 4), 참ΔMAE=round(dmae, 4), p=p))
    out = pd.DataFrame(rows)
    out["p_BH"] = bh(out.p.to_numpy()).round(4)
    out["판정"] = np.where(out.p_BH < 0.05,
                          np.where(out.참ΔMAE < 0, f"{a.label_a} 유의하게 좋음",
                                   f"{a.label_b} 유의하게 좋음"), "구분 안 됨")
    print(out.to_string(index=False))
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"\n저장 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
