"""Phase 2 판정 — 사전 등록(`docs/08_Phase2_사전등록.md`)한 기준 그대로.

판정 기계는 **복사하지 않고** `seed_spread.verdicts` 를 재사용한다(축만 갈아끼운다).
판정 코드를 복사하면 사본마다 다르게 틀린다 — 이 저장소에서 이미 겪었다.

세 가지를 낸다:
  1. 학습 성립 검사 (사전등록 §7.2 의 ④-a) — 상수를 예측하는 변종은 비교하지 않는다
  2. 성적표 — 예측평균 MAE + 시드별 + 시드 폭 + 군집 부트스트랩 CI
  3. 판정 — 짝지은 군집 부호 순열검정 + BH-FDR, **예측평균과 시드별 둘 다**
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

from phase1_scoreboard import scoreboard  # noqa: E402
from seed_spread import verdicts  # noqa: E402

MODELS = {
    "A": "p2_static_crystal",
    "B": "p2_md_summary",
    "C1": "p2_frame_f1",
    "C6": "p2_frame_f6",
}
#: 사전 등록한 비교축. (이름, 대상, 기준) — 음수 = 대상이 더 좋다
AXES = [
    ("P1 프레임수 6vs1", MODELS["C6"], MODELS["C1"]),
    ("P2 구조출처 MDvs결정", MODELS["C1"], MODELS["A"]),
    ("P3 프레임전체 6vs결정", MODELS["C6"], MODELS["A"]),
    ("P4 MD요약", MODELS["B"], MODELS["A"]),
    ("P5 프레임vs요약", MODELS["C6"], MODELS["B"]),
]
FOLDS = ("test", "external_test")
#: GNN 시드 폭 (3시드 실측 · MODEL_COMPARISON §5.2). 효과가 이보다 작으면 잡음 안이다
SEED_SPREAD_REF = {"test": 0.0663, "external_test": 0.2084}


def load(pred_dir: pathlib.Path, tag: str = "") -> pd.DataFrame:
    frames = []
    for key, name in MODELS.items():
        p = pred_dir / f"gnn_predictions__{name}{tag}.parquet"
        if not p.exists():
            print(f"★ 없음: {p.name}")
            continue
        d = pd.read_parquet(p)
        d["variant"] = key
        d["model"] = name          # tag 를 떼서 축 이름과 맞춘다
        frames.append(d)
    if not frames:
        raise FileNotFoundError(f"{pred_dir} 에 Phase 2 예측 파일이 없다")
    out = pd.concat(frames, ignore_index=True)
    out["ae"] = (out.y_true - out.y_pred).abs()
    return out


def learning_check(pred: pd.DataFrame, floor_frac: float = 0.10) -> pd.DataFrame:
    """④-a: 예측이 시스템에 따라 변하는가. 상수 예측은 모델 성능이 아니다.

    ★ 단위를 둘 다 낸다. 시드 3개의 예측을 **먼저 평균하면** 예측 표준편차가
      줄어들어 비율이 낮게 나오고, 반대로 한 시드만 상수여도 나머지 두 시드가
      가려 준다. 어느 쪽이냐에 따라 판정이 실제로 뒤집혔다(변종 A external:
      예측평균 0.100 통과 ↔ 시드별 0.158/0.075/0.085 중 둘이 탈락).
      그래서 둘 다 적고, 하나라도 떨어지면 그 칸은 해석하지 않는다.
    """
    rows = []
    for (model, fold), g in pred.groupby(["model", "fold"]):
        avg = g.groupby("system_id").agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
        label_sd = float(avg.y_true.std())
        pred_sd = float(avg.y_pred.std())
        rows.append(dict(
            단위="예측평균", model=model, fold=fold, seed=-1, n=len(avg),
            라벨표준편차=label_sd, 예측표준편차=pred_sd,
            비율=pred_sd / label_sd if label_sd else np.nan,
            상관=float(np.corrcoef(avg.y_true, avg.y_pred)[0, 1]) if pred_sd > 0 else np.nan,
            학습성립="YES" if (label_sd and pred_sd / label_sd >= floor_frac) else "NO",
        ))
        for seed, gs in g.groupby("seed"):
            a = gs.groupby("system_id").agg(y_true=("y_true", "first"),
                                            y_pred=("y_pred", "mean"))
            lsd, psd = float(a.y_true.std()), float(a.y_pred.std())
            rows.append(dict(
                단위="시드별", model=model, fold=fold, seed=int(seed), n=len(a),
                라벨표준편차=lsd, 예측표준편차=psd,
                비율=psd / lsd if lsd else np.nan,
                상관=float(np.corrcoef(a.y_true, a.y_pred)[0, 1]) if psd > 0 else np.nan,
                학습성립="YES" if (lsd and psd / lsd >= floor_frac) else "NO",
            ))
    return pd.DataFrame(rows).sort_values(["단위", "fold", "model", "seed"])


def gate0_flag(lc: pd.DataFrame) -> set[tuple[str, str]]:
    """게이트 0 을 **못 넘은 (모델, fold)** 짝. 어느 단위에서든 떨어지면 포함한다."""
    bad = lc[lc.학습성립 == "NO"]
    return {(r.model, r.fold) for r in bad.itertuples()}


def annotate_gate0(v: pd.DataFrame, bad: set[tuple[str, str]],
                   axes: list[tuple[str, str, str]]) -> pd.DataFrame:
    """판정표의 각 줄에 '두 팔이 게이트 0 을 넘었는가' 를 붙인다.

    ★ 줄을 지우지 않는다. 지우면 "비교를 해 봤더니 어땠는지" 가 사라져 나중에
      같은 비교를 또 하게 된다. 대신 **해석 금지** 표시를 달고, 머리기사 요약
      에서는 뺀다.
    """
    by_label = {lab: (hi, lo) for lab, hi, lo in axes}
    marks = []
    for r in v.itertuples():
        lab = next((k for k in by_label if r.비교.startswith(k.split()[0])), None)
        if lab is None:
            marks.append("?"); continue
        hi, lo = by_label[lab]
        f = r.fold
        a, b = (hi, f) in bad, (lo, f) in bad
        marks.append("양쪽 학습실패" if a and b else "대상 학습실패" if a
                     else "기준 학습실패" if b else "통과")
    out = v.copy()
    out["게이트0"] = marks
    return out


def centred_difference(pred: pd.DataFrame, a: str, b: str, fold: str = "test") -> dict:
    """④-b: 두 모델의 차이가 **상수 오프셋**인지. 상수면 입력이 쓰이지 않은 것이다."""
    sub = pred[pred.fold == fold]
    piv = sub.pivot_table(index="system_id", columns="model", values="y_pred")
    if a not in piv or b not in piv:
        return {"상태": "모델 없음"}
    x, y = piv[a].to_numpy(float), piv[b].to_numpy(float)
    raw = np.abs(x - y)
    cen = np.abs((x - x.mean()) - (y - y.mean()))
    return {
        "최대차": float(raw.max()), "중앙차": float(np.median(raw)),
        "중심화_최대차": float(cen.max()), "중심화_중앙차": float(np.median(cen)),
        "상수오프셋인가": bool(cen.max() < 0.01),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred-dir", default="artifacts/audit/20261130_phase2")
    ap.add_argument("--tag", default="")
    ap.add_argument("--registry", default="artifacts/splits/pdbbind_all_registry.parquet")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    pred_dir = ROOT / args.pred_dir
    out = ROOT / (args.out or args.pred_dir)
    pred = load(pred_dir, args.tag)
    registry = pd.read_parquet(ROOT / args.registry)
    group = registry.set_index("system_id").protein_group.astype(str)

    print("=== 0. 코호트 확인 (네 변종이 같은 시스템을 썼는가) ===")
    sets = {m: set(g[g.fold == "test"].system_id) for m, g in pred.groupby("model")}
    sizes = {m: len(s) for m, s in sets.items()}
    same = len(set(map(frozenset, sets.values()))) == 1
    print(f"  test 시스템 수: {sizes} · 완전 동일: {same}")
    if not same:
        raise SystemExit("★ 변종끼리 시스템 집합이 다르다 — 비교가 성립하지 않는다")

    print("\n=== 1. 학습 성립 검사 (사전등록 ④-a) ===")
    lc = learning_check(pred)
    print(lc.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    lc.to_csv(out / f"learning_check{args.tag}.csv", index=False)
    bad = gate0_flag(lc)
    if bad:
        print(f"\n  ★ 게이트 0 탈락 (모델, fold) {len(bad)}쌍 — 이 칸이 들어간 비교는"
              " **해석하지 않는다**:")
        for m, f in sorted(bad):
            u = lc[(lc.model == m) & (lc.fold == f) & (lc.학습성립 == "NO")]
            detail = ", ".join(f"{r.단위}{'' if r.seed < 0 else f' 시드{r.seed}'}"
                               f"={r.비율:.3f}" for r in u.itertuples())
            print(f"      {m:20s} {f:14s} {detail}")
    else:
        print("\n  게이트 0: 전부 통과")

    print("\n=== 2. C1 vs C6 차이가 상수 오프셋인가 (④-b) ===")
    cd = {f: centred_difference(pred, MODELS["C6"], MODELS["C1"], f) for f in FOLDS}
    print(json.dumps(cd, ensure_ascii=False, indent=2))

    print("\n=== 3. 성적표 ===")
    long = pred.rename(columns={"variant": "run"}).copy()
    long["run"] = long.model.map({v: k for k, v in MODELS.items()})
    long["family"] = "gnn"
    long["feature_store"] = "pdbbind_all_r3"
    long["source_file"] = "phase2"
    sb = scoreboard(long, registry, n_bootstrap=2000, ci_folds=FOLDS)
    cols = ["model", "run", "fold", "mae_predavg", "mae_ci_low", "mae_ci_high",
            "mae_seed_values", "mae_seedspread", "n_systems", "n_groups"]
    show = sb[sb.fold.isin(FOLDS)][cols].sort_values(["fold", "mae_predavg"])
    print(show.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    sb.to_csv(out / f"scoreboard_phase2{args.tag}.csv", index=False)

    print("\n=== 4. 판정 — 예측평균 ===")
    ae_avg = (pred.groupby(["model", "fold", "system_id"])
              .agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean")).reset_index())
    ae_avg["ae"] = (ae_avg.y_true - ae_avg.y_pred).abs()
    v_avg = verdicts(ae_avg[["model", "fold", "system_id", "ae"]], group, set(),
                     by_seed=False, seed=0, axes=AXES, folds=FOLDS)
    v_avg = annotate_gate0(v_avg, bad, AXES)
    print(v_avg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    v_avg.to_csv(out / f"verdicts_predavg{args.tag}.csv", index=False)

    print("\n=== 5. 판정 — 시드별 ===")
    v_seed = verdicts(pred[["model", "fold", "seed", "system_id", "ae"]], group, set(),
                      by_seed=True, seed=0, axes=AXES, folds=FOLDS)
    v_seed = annotate_gate0(v_seed, bad, AXES)
    print(v_seed.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    v_seed.to_csv(out / f"verdicts_perseed{args.tag}.csv", index=False)

    print("\n=== 6. 효과 크기 vs 시드 폭 (사전등록 조건 ②) ===")
    rows = []
    for r in v_avg.itertuples():
        ref = SEED_SPREAD_REF.get(r.fold, np.nan)
        rows.append(dict(비교=r.비교, fold=r.fold, 참ΔMAE=r.참ΔMAE,
                         시드폭기준=ref, 잡음초과=abs(r.참ΔMAE) > ref,
                         BH유의=r.BH유의, p_BH=r.p_BH, 게이트0=r.게이트0))
    cmp = pd.DataFrame(rows)
    print(cmp.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    cmp.to_csv(out / f"effect_vs_seedspread{args.tag}.csv", index=False)

    agree = (v_seed.groupby(["비교", "fold"])["방향"].nunique() == 1)
    print("\n=== 7. 3시드 방향 일치 (조건 ③) ===")
    print(f"  일치 {int(agree.sum())} / {len(agree)} 조합")

    print("\n=== 8. 머리기사 — 게이트 0 을 통과한 비교만 ===")
    ok = v_avg[v_avg.게이트0 == "통과"]
    print(f"  해석 가능한 비교: {len(ok)} / {len(v_avg)}")
    if len(ok):
        print(ok[["비교", "fold", "참ΔMAE", "p_BH", "BH유의", "방향"]]
              .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    skipped = v_avg[v_avg.게이트0 != "통과"]
    if len(skipped):
        print(f"  해석하지 않은 비교 {len(skipped)}건 "
              "(학습이 성립하지 않은 변종이 들어 있다):")
        print(skipped[["비교", "fold", "게이트0"]].to_string(index=False))
    write = {
        "cohort_same_across_variants": bool(same),
        "test_systems": sizes,
        "gate0_failed_model_fold": sorted(f"{m}|{f}" for m, f in bad),
        "n_interpretable_predavg": int((v_avg.게이트0 == "통과").sum()),
        "n_not_interpretable_predavg": int((v_avg.게이트0 != "통과").sum()),
        "centred_difference": cd,
        "n_verdicts_predavg": int(len(v_avg)),
        "n_significant_predavg": int((v_avg.BH유의 == "YES").sum()),
        "n_significant_predavg_interpretable": int(
            ((v_avg.BH유의 == "YES") & (v_avg.게이트0 == "통과")).sum()),
        "n_verdicts_perseed": int(len(v_seed)),
        "n_significant_perseed": int((v_seed.BH유의 == "YES").sum()),
        "n_axes_exceeding_seed_spread": int(cmp.잡음초과.sum()),
        "n_direction_consistent": int(agree.sum()),
        "n_direction_combos": int(len(agree)),
    }
    (out / f"phase2_summary{args.tag}.json").write_text(
        json.dumps(write, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
