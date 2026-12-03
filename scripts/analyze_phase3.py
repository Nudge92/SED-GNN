"""Phase 3 판정 — 에너지 보조 학습이 도움이 되는가, 그리고 **왜** 인가.

판정 기계는 `seed_spread.verdicts` 를 재사용한다(축만 갈아끼운다).

세 비교축
---------
| 축 | 비교 | 답하는 질문 |
|---|---|---|
| E1 | `on` vs `off` | 보조 학습 전체 효과 |
| E2 | `on` vs `shuffled` | 그 효과가 **에너지 정보**인가, 그냥 **정규화**인가 |
| E3 | `on` vs `no_extra` | pKd 없는 복합체 1,542개를 더 쓴 효과 |

★ E2 가 핵심이다. 보조 손실은 출력을 하나 더 맞히게 하므로 **정보가 없어도**
과적합을 줄여 성능이 올라갈 수 있다. 섞은 정답으로도 같이 올라가면 그 이득은
에너지 정보가 아니다.

학습 성립 검사도 같이 한다(Phase 2 와 같은 기준) — 상수를 예측하는 모델의 MAE 는
모델 성능이 아니다.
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

from analyze_phase2 import annotate_gate0, gate0_flag, learning_check  # noqa: E402
from phase1_scoreboard import scoreboard  # noqa: E402
from seed_spread import verdicts  # noqa: E402

MODELS = {
    "off": "p3_aux_off",
    "on": "p3_aux_on",
    "shuffled": "p3_aux_shuffled",
    "no_extra": "p3_aux_no_extra",
}
AXES = [
    ("E1 보조학습 on vs off", MODELS["on"], MODELS["off"]),
    ("E2 ★정보인가 정규화인가", MODELS["on"], MODELS["shuffled"]),
    ("E3 pKd없는 복합체 추가", MODELS["on"], MODELS["no_extra"]),
]
FOLDS = ("test", "external_test")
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
        d["model"] = name          # tag 를 떼서 축 이름과 맞춘다 (Phase 2 와 같게)
        frames.append(d)
    if not frames:
        raise FileNotFoundError(f"{pred_dir} 에 Phase 3 예측이 없다")
    out = pd.concat(frames, ignore_index=True)
    out["ae"] = (out.y_true - out.y_pred).abs()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred-dir", default="artifacts/audit/20261130_phase3")
    ap.add_argument("--tag", default="", help='예: _remote (시드별 파일을 합친 뒤)')
    ap.add_argument("--registry", default="artifacts/splits/pdbbind_all_registry.parquet")
    args = ap.parse_args(argv)

    out = ROOT / args.pred_dir
    pred = load(out, args.tag)
    registry = pd.read_parquet(ROOT / args.registry)
    group = registry.set_index("system_id").protein_group.astype(str)

    print("=== 0. 코호트 확인 ===")
    sets = {m: set(g[g.fold == "test"].system_id) for m, g in pred.groupby("model")}
    print("  test 시스템 수:", {m: len(s) for m, s in sets.items()})
    same = len(set(map(frozenset, sets.values()))) == 1
    print("  완전 동일:", same)
    if not same:
        raise SystemExit("★ 변종끼리 시스템 집합이 다르다 — 비교 불가")

    print("\n=== 1. 학습 성립 검사 ===")
    lc = learning_check(pred)
    print(lc[lc.fold.isin(FOLDS)].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    lc.to_csv(out / f"learning_check{args.tag}.csv", index=False)
    bad = gate0_flag(lc)
    if bad:
        print(f"  ★ 게이트 0 탈락 (모델, fold) {len(bad)}쌍 — 들어간 비교는 해석하지 않는다:")
        for m, f in sorted(bad):
            u = lc[(lc.model == m) & (lc.fold == f) & (lc.학습성립 == "NO")]
            print(f"      {m:20s} {f:14s} " + ", ".join(
                f"{r.단위}{'' if r.seed < 0 else f' 시드{r.seed}'}={r.비율:.3f}"
                for r in u.itertuples()))
    else:
        print("  게이트 0: 전부 통과")

    print("\n=== 2. 성적표 ===")
    long = pred.copy()
    long["run"] = long.variant
    long["family"] = "gnn"
    long["feature_store"] = "pdbbind_all_r3"
    long["source_file"] = "phase3"
    sb = scoreboard(long, registry, n_bootstrap=2000, ci_folds=FOLDS)
    cols = ["model", "fold", "mae_predavg", "mae_ci_low", "mae_ci_high",
            "mae_seed_values", "mae_seedspread", "n_systems", "n_groups"]
    print(sb[sb.fold.isin(FOLDS)][cols].sort_values(["fold", "mae_predavg"])
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    sb.to_csv(out / f"scoreboard_phase3{args.tag}.csv", index=False)

    print("\n=== 3. 판정 — 예측평균 ===")
    ae_avg = (pred.groupby(["model", "fold", "system_id"])
              .agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean")).reset_index())
    ae_avg["ae"] = (ae_avg.y_true - ae_avg.y_pred).abs()
    v_avg = verdicts(ae_avg[["model", "fold", "system_id", "ae"]], group, set(),
                     by_seed=False, seed=0, axes=AXES, folds=FOLDS)
    v_avg = annotate_gate0(v_avg, bad, AXES)
    print(v_avg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    v_avg.to_csv(out / f"verdicts_predavg{args.tag}.csv", index=False)

    print("\n=== 4. 판정 — 시드별 ===")
    v_seed = verdicts(pred[["model", "fold", "seed", "system_id", "ae"]], group, set(),
                      by_seed=True, seed=0, axes=AXES, folds=FOLDS)
    v_seed = annotate_gate0(v_seed, bad, AXES)
    print(v_seed.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    v_seed.to_csv(out / f"verdicts_perseed{args.tag}.csv", index=False)

    print("\n=== 5. 효과 크기 vs 시드 폭 ===")
    rows = [dict(비교=r.비교, fold=r.fold, 참ΔMAE=r.참ΔMAE, 시드폭기준=SEED_SPREAD_REF.get(r.fold),
                 잡음초과=abs(r.참ΔMAE) > SEED_SPREAD_REF.get(r.fold, np.inf),
                 BH유의=r.BH유의, p_BH=r.p_BH, 게이트0=r.게이트0)
            for r in v_avg.itertuples()]
    cmp = pd.DataFrame(rows)
    print(cmp.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    cmp.to_csv(out / f"effect_vs_seedspread{args.tag}.csv", index=False)

    agree = v_seed.groupby(["비교", "fold"])["방향"].nunique() == 1
    print(f"\n=== 6. 3시드 방향 일치: {int(agree.sum())} / {len(agree)} ===")

    ok = v_avg[v_avg.게이트0 == "통과"]
    print(f"\n=== 6b. 머리기사 — 해석 가능한 비교 {len(ok)} / {len(v_avg)} ===")
    if len(ok):
        print(ok[["비교", "fold", "참ΔMAE", "p_BH", "BH유의", "방향"]]
              .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if len(v_avg) - len(ok):
        print(v_avg[v_avg.게이트0 != "통과"][["비교", "fold", "게이트0"]]
              .to_string(index=False))

    # 보조 헤드가 실제로 에너지를 맞히는가 — 보조 학습이 '작동'했다는 직접 증거
    print("\n=== 7. 참고: 학습 요약의 보조 설정 ===")
    for key, name in MODELS.items():
        f = out / f"gnn_train_summary__{name}{args.tag}_s0.json"
        if not f.exists():          # 태그 없는 옛 판본
            f = out / f"gnn_train_summary__{name}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        print(f"  {key:9s} λ={d.get('aux_weight')} 섞기={d.get('aux_shuffled')} "
              f"보조전용={d.get('n_aux_only_train_systems')} "
              f"train(pKd)={d.get('n_train_with_pkd')} "
              f"파라미터={d.get('n_parameters'):,}")

    write = {
        "cohort_same": bool(same),
        "gate0_failed_model_fold": sorted(f"{m}|{f}" for m, f in bad),
        "n_interpretable_predavg": int((v_avg.게이트0 == "통과").sum()),
        "n_not_interpretable_predavg": int((v_avg.게이트0 != "통과").sum()),
        "n_verdicts_predavg": int(len(v_avg)),
        "n_significant_predavg": int((v_avg.BH유의 == "YES").sum()),
        "n_verdicts_perseed": int(len(v_seed)),
        "n_significant_perseed": int((v_seed.BH유의 == "YES").sum()),
        "n_axes_exceeding_seed_spread": int(cmp.잡음초과.sum()),
        "n_direction_consistent": int(agree.sum()),
        "n_direction_combos": int(len(agree)),
    }
    (out / f"phase3_summary{args.tag}.json").write_text(json.dumps(write, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print(f"\n저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
