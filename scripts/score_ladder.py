"""정적 GNN 데이터 사다리 채점 — 3시드 (사전등록 docs/13 R1).

묻는 것
-------
"데이터를 늘리면 좋아지는가" — f025 → f050 → f100 (학습셋 25% / 50% / 100%).
**옛 사다리는 시드 1개**였다. 시드 폭이 효과보다 큰 것을 이 저장소에서 이미
봤으므로, 1시드 사다리로는 "늘려도 안 된다"를 말할 수 없었다.

내는 것
-------
  1. 게이트 0 — 학습 성립 검사(예측 SD ÷ 라벨 SD ≥ 0.10). 상수를 답한 시드는
     성능 비교에서 빼고, **뺐다는 사실과 목록을 남긴다.**
  2. 사다리 표 — 칸(fold)마다 시드별 MAE · 예측평균 MAE · 시드 폭 · 군집 부트스트랩 CI
  3. 짝지은 비교 — f100 vs f050, f100 vs f025, f050 vs f025.
     같은 시스템에서의 차이 → 군집 부호 순열검정 + BH-FDR, **예측평균과 시드별 둘 다**.
  4. 효과 ÷ 시드폭 — 효과가 시드폭보다 작으면 "시드 운과 구분되지 않는다".

★ 유의하지 않은 결과를 "효과가 없다는 증명"으로 쓰지 않는다. "이 표본에서는
  구분되지 않았다"로 쓴다.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from distill_verdicts_fdr import bh_fdr, cluster_sign_permutation  # noqa: E402
from sedgnn.evaluation.metrics import grouped_bootstrap  # noqa: E402

RUNGS = ["static_gnn_f025", "static_gnn_f050", "static_gnn_f100"]
AXES = [("L1 100% vs 50%", "static_gnn_f100", "static_gnn_f050"),
        ("L2 100% vs 25%", "static_gnn_f100", "static_gnn_f025"),
        ("L3 50% vs 25%", "static_gnn_f050", "static_gnn_f025")]
FOLDS = ("test", "external_test")
MIN_RATIO = 0.10


def load(models: pathlib.Path) -> pd.DataFrame:
    frames = []
    for name in RUNGS:
        p = models / f"gnn_predictions__{name}.parquet"
        if not p.exists():
            print(f"★ 없음: {p}")
            continue
        d = pd.read_parquet(p)
        d["model"] = name
        frames.append(d)
    if not frames:
        raise FileNotFoundError(f"{models} 에 사다리 예측이 없다")
    out = pd.concat(frames, ignore_index=True)
    out["ae"] = (out.y_true - out.y_pred).abs()
    return out


def learning_check(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, fold, seed), g in pred.groupby(["model", "fold", "seed"]):
        lsd, psd = float(g.y_true.std()), float(g.y_pred.std())
        rows.append(dict(model=m, fold=fold, seed=int(seed), n=len(g),
                         라벨SD=lsd, 예측SD=psd,
                         비율=psd / lsd if lsd else np.nan,
                         학습성립="YES" if (lsd and psd / lsd >= MIN_RATIO) else "NO"))
    return pd.DataFrame(rows).sort_values(["fold", "model", "seed"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="artifacts/models/pdbbind_all_remote/cold_protein")
    ap.add_argument("--registry", default="artifacts/splits/pdbbind_all_registry.parquet")
    ap.add_argument("--out", default="artifacts/audit/20261201_ladder")
    ap.add_argument("--n-bootstrap", type=int, default=2000)
    a = ap.parse_args(argv)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    pred = load(ROOT / a.models)
    reg = pd.read_parquet(ROOT / a.registry)
    grp = reg.set_index("system_id")["protein_group"].astype(str).to_dict()

    print("=== 0. 코호트 확인 (칸마다 세 단이 같은 시스템을 보는가) ===")
    for fold in FOLDS:
        sets = {m: frozenset(g.system_id) for m, g in
                pred[pred.fold == fold].groupby("model")}
        same = len(set(sets.values())) == 1
        print(f"  {fold:14s} " + " ".join(f"{m.split('_')[-1]}={len(s)}"
                                          for m, s in sorted(sets.items()))
              + f"   완전동일={same}")
        if not same:
            # ★ 사다리는 **학습셋만** 줄이므로 test/external 은 같아야 한다
            raise SystemExit(f"★ {fold} 에서 단끼리 시스템 집합이 다르다 — 비교 불가")

    print("\n=== 1. 게이트 0 — 학습 성립 검사 ===")
    lc = learning_check(pred)
    print(lc[lc.fold.isin(FOLDS)].to_string(index=False,
                                            float_format=lambda x: f"{x:.4f}"))
    lc.to_csv(out / "learning_check.csv", index=False)
    drop = lc[(lc.학습성립 == "NO") & (lc.fold.isin(FOLDS))]
    if len(drop):
        print(f"  ★ 상수에 가까운 모델·시드 {len(drop)}건 — 아래 비교에서 제외한다")
        print(drop[["model", "fold", "seed", "비율"]].to_string(index=False))
    else:
        print("  전부 통과 (제외 0건)")
    # ★ 제외는 **fold 단위**다. 같은 모델이 test 는 멀쩡하고 external 만 상수일 수 있다
    #   (실제로 그랬다). 모델 전체를 빼면 test 비교까지 2시드로 줄어든다.
    excl = {(r.model, r.fold, int(r.seed)) for r in drop.itertuples()}

    # 짝지은 비교는 **세 단이 모두 통과한 시드**로만 한다. 한쪽 팔만 시드를 빼면
    # 비교가 기울기 때문이다. 어느 시드를 썼는지 표에 남긴다.
    usable: dict[str, list[int]] = {}
    for fold in FOLDS:
        seeds = sorted(pred[pred.fold == fold].seed.unique())
        usable[fold] = [int(s) for s in seeds
                        if all((m, fold, int(s)) not in excl for m in RUNGS)]
        print(f"  짝지은 비교에 쓸 시드({fold}): {usable[fold]}"
              + ("" if len(usable[fold]) == len(seeds)
                 else f"  ← {len(seeds)}개 중 {len(usable[fold])}개"))

    print("\n=== 2. 사다리 표 (게이트 0 통과한 시드만) ===")
    rows = []
    for (m, fold), g0 in pred[pred.fold.isin(FOLDS)].groupby(["model", "fold"]):
        g = g0[[(m, fold, int(s)) not in excl for s in g0.seed]]
        if g.empty:
            rows.append(dict(단=m.replace("static_gnn_", ""), fold=fold, 시드수=0,
                             시드별MAE="전부 제외", 예측평균MAE=np.nan,
                             CI하=np.nan, CI상=np.nan, 시드폭=np.nan,
                             n=0, 군집=0, 제외시드=str(sorted(
                                 int(s) for s in g0.seed.unique()))))
            continue
        per = g.groupby("seed").ae.mean()
        avg = g.groupby("system_id").agg(y_true=("y_true", "first"),
                                         y_pred=("y_pred", "mean"))
        ae = (avg.y_true - avg.y_pred).abs().to_numpy()
        gs = np.array([grp.get(s, s) for s in avg.index])
        bs = grouped_bootstrap({"ae": ae}, gs, lambda d: float(d["ae"].mean()),
                               n_resamples=a.n_bootstrap, seed=0)
        dropped = sorted(int(s) for s in g0.seed.unique()
                         if (m, fold, int(s)) in excl)
        rows.append(dict(
            단=m.replace("static_gnn_", ""), fold=fold, 시드수=len(per),
            시드별MAE=" ".join(f"{v:.4f}" for v in per.sort_index()),
            예측평균MAE=float(ae.mean()), CI하=bs.lower, CI상=bs.upper,
            시드폭=float(per.max() - per.min()), n=len(avg), 군집=len(set(gs)),
            제외시드=str(dropped) if dropped else "-"))
    tab = pd.DataFrame(rows).sort_values(["fold", "단"])
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    tab.to_csv(out / "ladder_table.csv", index=False)

    print("\n=== 3. 짝지은 비교 (예측평균 / 시드별) ===")
    recs = []
    for mode in ("예측평균", "시드별"):
        for fold in FOLDS:
            sub = pred[(pred.fold == fold) & (pred.seed.isin(usable[fold]))]
            for label, hi, lo in AXES:
                if mode == "예측평균":
                    piv = sub.pivot_table(index="system_id", columns="model",
                                          values="y_pred", aggfunc="mean")
                    yt = sub.groupby("system_id").y_true.first()
                    if hi not in piv or lo not in piv:
                        continue
                    ok = piv[[hi, lo]].dropna().index
                    d = ((piv.loc[ok, hi] - yt[ok]).abs()
                         - (piv.loc[ok, lo] - yt[ok]).abs()).to_numpy()
                    gs = np.array([grp.get(s, s) for s in ok])
                    _, true_d, p = cluster_sign_permutation(d, gs, seed=0)
                    recs.append(dict(방식=mode, fold=fold, 축=label, 시드="평균",
                                     ΔMAE=true_d, p=p, n=len(d)))
                else:
                    for seed in sorted(sub.seed.unique()):
                        s2 = sub[sub.seed == seed]
                        piv = s2.pivot_table(index="system_id", columns="model",
                                             values="y_pred")
                        yt = s2.groupby("system_id").y_true.first()
                        if hi not in piv or lo not in piv:
                            continue
                        ok = piv[[hi, lo]].dropna().index
                        d = ((piv.loc[ok, hi] - yt[ok]).abs()
                             - (piv.loc[ok, lo] - yt[ok]).abs()).to_numpy()
                        gs = np.array([grp.get(s, s) for s in ok])
                        _, true_d, p = cluster_sign_permutation(d, gs, seed=0)
                        recs.append(dict(방식=mode, fold=fold, 축=label,
                                         시드=int(seed), ΔMAE=true_d, p=p, n=len(d)))
    v = pd.DataFrame(recs)
    if len(v):
        v["p_BH"] = bh_fdr(v.p.to_numpy())
        v["방향"] = np.where(v.ΔMAE < 0, "데이터↑가 좋다", "데이터↑가 나쁘다")
        v["유의"] = np.where(v.p_BH < 0.05, "예", "아니오(구분 안 됨)")
        print(v.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        v.to_csv(out / "ladder_verdicts.csv", index=False)

        print("\n=== 4. 효과 ÷ 시드폭 (external_test, 예측평균) ===")
        base = tab[(tab.fold == "external_test")].set_index("단")
        worst_spread = float(base.시드폭.max())
        ext = v[(v.fold == "external_test") & (v.방식 == "예측평균")]
        for r in ext.itertuples():
            ratio = abs(r.ΔMAE) / worst_spread if worst_spread else np.nan
            print(f"  {r.축:16s} |ΔMAE|={abs(r.ΔMAE):.4f}  시드폭(최대)={worst_spread:.4f}"
                  f"  비={ratio:.2f}  → "
                  + ("시드 운보다 크다" if ratio >= 1 else "**시드 운과 구분되지 않는다**"))

    print(f"\n저장: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
