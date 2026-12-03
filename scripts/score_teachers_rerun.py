"""교사 재학습 채점 — 사전등록 docs/13_GPU재학습_사전등록.md 의 게이트 그대로.

게이트 0 (학습 성립): 예측 표준편차 ÷ 라벨 표준편차 ≥ 0.10.
    통과 못한 시드는 성능 비교에서 빼되, **빼냈다는 사실과 목록을 남긴다.**
게이트 1 (정상 학습): 시드마다 학습오차 첫/끝, best epoch, val 곡선, 예측 분포.
게이트 2 (결론 변화): `static_ligand` 와 external 에서 짝 비교.
    군집 부트스트랩 2,000회 + BH-FDR. 구간이 0 을 포함하면 "구분 안 됨"으로
    쓰고 "효과 없음"으로 쓰지 않는다.

옛 실행과 새 실행을 나란히 찍어 **결론이 바뀌었는지**를 한 줄로 답한다.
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

from sedgnn.evaluation.metrics import grouped_bootstrap  # noqa: E402

SPLITS = ROOT / "artifacts/splits"
OLD = ROOT / "artifacts/models/pdbbind_all/cold_protein"
TAB = ROOT / "artifacts/models/pdbbind_all_r3/cold_protein"
N_BOOT = 2000
MIN_RATIO = 0.10
BASELINE = "static_ligand"


def _groups(ids):
    reg = pd.read_parquet(SPLITS / "pdbbind_all_registry.parquet")
    g = reg.set_index("system_id")["protein_group"].to_dict()
    return [str(g.get(s, s)) for s in ids]


def _bh(p):
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(p)
    out = np.full(p.shape, np.nan)
    q = p[ok]
    if q.size == 0:
        return out
    order = np.argsort(q)
    n = q.size
    adj = np.empty(n)
    run = 1.0
    for i in range(n - 1, -1, -1):
        run = min(run, q[order[i]] * n / (i + 1))
        adj[order[i]] = run
    out[ok] = adj
    return out


def learning_check(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, f, s), g in pred.groupby(["model", "fold", "seed"]):
        ysd = float(np.std(g.y_true))
        psd = float(np.std(g.y_pred))
        rows.append(dict(model=m, fold=f, seed=int(s), n=len(g),
                         label_sd=round(ysd, 4), pred_sd=round(psd, 4),
                         ratio=round(psd / max(ysd, 1e-9), 4),
                         pred_min=round(float(g.y_pred.min()), 3),
                         pred_max=round(float(g.y_pred.max()), 3),
                         mae=round(float(np.mean(np.abs(g.y_true - g.y_pred))), 4)))
    t = pd.DataFrame(rows)
    t["학습성립"] = t.ratio >= MIN_RATIO
    return t


def paired(a: pd.DataFrame, b: pd.DataFrame, seed: int = 0):
    """a − b 의 짝 차이. 음수면 a 가 낫다."""
    aa = a.groupby("system_id").y_pred.mean()
    bb = b.groupby("system_id").y_pred.mean()
    yt = a.groupby("system_id").y_true.mean()
    common = sorted(set(aa.index) & set(bb.index) & set(yt.index))
    if len(common) < 5:
        return None
    ea = np.abs(yt[common].to_numpy(float) - aa[common].to_numpy(float))
    eb = np.abs(yt[common].to_numpy(float) - bb[common].to_numpy(float))
    d = ea - eb
    r = grouped_bootstrap({"d": d}, _groups(list(common)),
                          lambda z: float(np.mean(z["d"])), n_resamples=N_BOOT, seed=seed)
    # 군집 부호 순열검정 (n 이 작을 때 1회 섞기를 쓰지 않는다)
    gg = np.asarray(_groups(list(common)))
    rng = np.random.default_rng(seed)
    per_g = {u: float(np.mean(d[gg == u])) for u in np.unique(gg)}
    vals = np.array(list(per_g.values()))
    obs = float(np.mean(vals))
    draws = np.array([float(np.mean(vals * rng.choice([-1.0, 1.0], size=vals.size)))
                      for _ in range(5000)])
    p = float((np.abs(draws) >= abs(obs)).mean())
    return r, len(common), p, len(per_g)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="artifacts/models/pdbbind_all_b32v2/cold_protein")
    ap.add_argument("--out", default="artifacts/audit/20261201_teachers_b32v2")
    ap.add_argument("--fold", default="external_test")
    args = ap.parse_args(argv)

    new_dir = ROOT / args.models
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    f = new_dir / "distill_predictions.parquet"
    if not f.exists():
        print(f"아직 없다: {f}")
        return 1
    new = pd.read_parquet(f)
    old = pd.read_parquet(OLD / "distill_predictions.parquet")

    # ---- 게이트 0 ----
    print("=== 게이트 0: 학습 성립 검사 (예측SD ÷ 라벨SD ≥ 0.10) ===")
    for name, p in (("옛 실행(epoch 40 · 조기종료 없음)", old),
                    ("새 실행(epoch 150 · 조기종료 patience 40)", new)):
        lc = learning_check(p)
        bad = lc[~lc.학습성립]
        print(f"\n--- {name} ---")
        piv = lc[lc.fold.isin(["val", args.fold])].pivot_table(
            index=["model", "fold"], columns="seed", values="ratio")
        print(piv.round(3).to_string())
        print(f"  상수 예측(ratio<{MIN_RATIO}): {len(bad)}/{len(lc)}")
        if len(bad):
            print("  " + ", ".join(f"{r.model}/{r.fold}/s{r.seed}={r.ratio:.4f}"
                                   for r in bad.itertuples()))
        lc.to_csv(out / f"learning_check_{'old' if p is old else 'new'}.csv", index=False)

    lc_new = learning_check(new)
    # 시드 단위 판정: 그 시드가 어느 fold 에서든 상수면 그 시드를 뺀다
    bad_seeds = {(r.model, r.seed) for r in lc_new[~lc_new.학습성립].itertuples()}
    print(f"\n비교에서 제외할 (모델,시드): {sorted(bad_seeds) if bad_seeds else '없음'}")

    # ---- 게이트 1 ----
    print("\n=== 게이트 1: 정상 학습 확인 (학습오차·검증오차·예측분포) ===")
    sm = json.load(open(new_dir / "distill_summary.json"))
    rows = []
    for v in sm["report"]["variants"]:
        for s in v["seeds"]:
            rows.append(dict(
                model=v["name"], seed=s["seed"],
                학습오차_첫=round(s.get("train_loss_first", float("nan")), 4),
                학습오차_끝=round(s.get("train_loss_last", float("nan")), 4),
                돈_epoch=s.get("n_epochs_ran"),
                best_epoch=s.get("best_epoch"),
                best_val_MAE=round(s.get("best_val_mae", float("nan")), 4),
            ))
    h = pd.DataFrame(rows)
    print(h.to_string(index=False))
    h.to_csv(out / "training_health.csv", index=False)
    # ★ NaN 비교는 언제나 False 다. 그대로 두면 기록이 없는 옛 실행에서도
    #   "모두 줄었다"가 찍힌다 — 돌지 않은 검사가 조용히 통과로 보이는 경우다.
    known = h[np.isfinite(h.학습오차_첫) & np.isfinite(h.학습오차_끝)]
    unknown = len(h) - len(known)
    stuck = known[known.학습오차_끝 >= known.학습오차_첫]
    if unknown:
        print(f"  확인 불가 {unknown}/{len(h)} 시드 — 이 실행에는 학습·검증 오차 "
              f"기록이 없다 (옛 distill 경로는 history 를 남기지 않았다)")
    if len(known) == 0:
        print("  ★ 게이트 1 판정 불가: 비교할 기록이 하나도 없다")
    elif len(stuck):
        print(f"  ★ 학습오차가 줄지 않은 시드 {len(stuck)}/{len(known)}: "
              + ", ".join(f"{r.model}/s{r.seed}" for r in stuck.itertuples()))
    else:
        print(f"  학습오차는 기록이 있는 {len(known)}개 시드 전부에서 줄었다")

    # ---- 게이트 2 ----
    print(f"\n=== 게이트 2: {BASELINE} 와의 짝 비교 ({args.fold}) ===")
    tab = pd.read_parquet(TAB / "predictions.parquet")
    base = tab[(tab.model == BASELINE) & (tab.fold == args.fold)]
    if "cohort" in base.columns:
        base = base[base.cohort == "full"]

    res = []
    for label, p, drop in (("옛", old, False), ("새(전체시드)", new, False),
                           ("새(실패시드 제외)", new, True)):
        pp = p[p.fold == args.fold]
        for m in sorted(pp.model.unique()):
            g = pp[pp.model == m]
            if drop:
                g = g[~g.seed.isin([s for mm, s in bad_seeds if mm == m])]
                if g.empty:
                    res.append(dict(실행=label, model=m, 상태="남은 시드 0"))
                    continue
            r = paired(g, base)
            if r is None:
                continue
            b, n, pv, ng = r
            res.append(dict(실행=label, model=m, n짝=n, 군집=ng, 시드수=g.seed.nunique(),
                            차이=round(b.statistic, 4), CI하=round(b.lower, 4),
                            CI상=round(b.upper, 4), p순열=round(pv, 4)))
    # ── 게이트 2b: **시드별** 판정 ────────────────────────────────────────
    #  ★ 이 저장소에서 부트스트랩 판정이 시드 처리 방식에 따라 뒤집힌 적이 있다
    #    (예측평균 = 구분됨 / 시드별 = 구분 안 됨). 그래서 둘 다 낸다.
    #    문서의 "3/3 시드에서 진다" 같은 문장은 이 표로만 뒷받침할 수 있다.
    per = []
    for label, p, drop in (("옛", old, False), ("새", new, False)):
        pp = p[p.fold == args.fold]
        for m in sorted(pp.model.unique()):
            for sd in sorted(pp[pp.model == m].seed.unique()):
                g = pp[(pp.model == m) & (pp.seed == sd)]
                if drop and (m, sd) in bad_seeds:
                    continue
                # ★ 기준선도 **같은 시드**로 맞춘다. 한쪽만 시드 1개이고 다른 쪽이
                #   3시드 평균이면 비교가 기운다(평균 쪽이 유리하다). 기준선에
                #   그 시드가 없으면 전체를 쓰고 그 사실을 표에 남긴다.
                bs = base[base.seed == sd] if "seed" in base.columns else base
                matched = len(bs) > 0
                if not matched:
                    bs = base
                r = paired(g, bs)
                if r is None:
                    continue
                b, n, pv, ng = r
                per.append(dict(실행=label, model=m, seed=int(sd), n짝=n, 군집=ng,
                                차이=round(b.statistic, 4), CI하=round(b.lower, 4),
                                CI상=round(b.upper, 4), p순열=round(pv, 4),
                                기준선시드="같음" if matched else "전체평균",
                                게이트0="실패" if (m, sd) in bad_seeds else "통과"))
    pt = pd.DataFrame(per)
    if len(pt):
        # ★ BH 는 **한 실행 안에서** 보정한다. 옛·새를 한 가족으로 묶으면
        #   새 실행의 p_BH 가 '옛 실행에 무엇이 들어 있었는지' 에 따라 달라진다
        #   (옛 문서의 p_BH 와 숫자가 어긋난 원인이 이것이었다).
        pt["p_BH"] = np.nan
        for lab, g in pt.groupby("실행"):
            pt.loc[g.index, "p_BH"] = np.round(_bh(g.p순열.to_numpy()), 4)
        pt["방향"] = np.where(pt.차이 > 0, f"{BASELINE} 보다 못함", f"{BASELINE} 보다 나음")
        pt["유의"] = np.where(pt.p_BH < 0.05, "예", "아니오")
        print(f"\n=== 게이트 2b: 시드별 판정 ({args.fold}) ===")
        print(pt.to_string(index=False))
        pt.to_csv(out / "verdicts_per_seed.csv", index=False)
        print("\n  시드 방향·유의 일치 요약")
        for (label, m), g in pt.groupby(["실행", "model"]):
            same_dir = g.방향.nunique() == 1
            n_sig = int((g.유의 == "예").sum())
            print(f"    {label:4s} {m:32s} 방향일치={same_dir}  "
                  f"BH유의 {n_sig}/{len(g)} 시드  "
                  f"차이 {g.차이.min():+.4f}~{g.차이.max():+.4f}")

    t = pd.DataFrame(res)
    for label in t.실행.dropna().unique():
        sub = t[t.실행 == label].copy()
        if "p순열" in sub:
            sub["p_BH"] = np.round(_bh(sub.p순열.to_numpy()), 4)
            ci_sep = (sub.CI하 > 0) | (sub.CI상 < 0)
            p_sep = sub.p_BH.notna() & (sub.p_BH < 0.05)
            side = np.where(sub.차이 < 0, f"{BASELINE} 보다 나음",
                            f"{BASELINE} 보다 못함")
            # ★ AND 로 묶으면 '부트스트랩은 구분, 순열은 아님' 이 조용히
            #   "구분 안 됨" 으로 보인다. 엇갈림은 엇갈림으로 적는다.
            sub["판정"] = np.select(
                [ci_sep & p_sep, ci_sep & ~p_sep, ~ci_sep & p_sep],
                [side, np.char.add("엇갈림(CI만): ", side.astype(str)),
                 np.char.add("엇갈림(순열만): ", side.astype(str))],
                default="구분 안 됨")
        print(f"\n--- {label} ---")
        print(sub.drop(columns=["실행"]).to_string(index=False))
        t.loc[sub.index, ["p_BH", "판정"]] = sub[["p_BH", "판정"]]
    t.to_csv(out / "verdicts_vs_static_ligand.csv", index=False)

    # ---- 결론이 바뀌었나 ----
    print("\n=== 결론 변화 ===")
    piv = t.pivot_table(index="model", columns="실행", values="차이")
    print(piv.round(4).to_string())
    jud = t.pivot_table(index="model", columns="실행", values="판정", aggfunc="first")
    print()
    print(jud.to_string())
    print(f"\n저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
