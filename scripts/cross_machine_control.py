"""같은 설정을 두 기계에서 돌린 결과를 맞대, **하드웨어·판본 교란의 크기**를 잰다.

왜 필요한가
-----------
이번 재검증에서 Phase 2·3·사다리·교사를 빌린 4090(torch 2.8.0+cu128)에서 돌렸고,
옛 결과는 로컬 RTX 4060 Ti(torch 2.6.0+cu124)에서 나왔다. 그래서 "숫자가 달라진
것이 수정 때문인지 기계 때문인지" 를 가릴 수 없다 — 지금까지는 그렇게만 적었다.

그런데 **공짜 대조가 생겼다**: Phase 2 변종 A 를 로컬에서 3시드로 이미 끝냈고
(`_b32`), 원격에서도 같은 변종·같은 시드로 다시 돈다(`_remote`). 설정이 같고
기계만 다르므로, 두 결과의 차이가 **기계·판본 효과의 크기**다.

이 값을 알면 다른 비교에 쓸 눈금이 생긴다. 어떤 모델 간 차이가 이 교란보다
작으면 "기계 차이와 구분되지 않는다" 고 말해야 한다.

★ 주의: 이것은 '하드웨어 효과' 를 **분리** 하지 않는다. GPU·드라이버·torch·cuDNN·
  비결정성이 한 덩어리로 섞여 있다. 그 덩어리의 **크기 상한**을 주는 것이다.
  (같은 기계 같은 시드로도 0.8715 vs 0.5226 이 나온 적이 있다 — 비결정성만으로.)
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sedgnn.evaluation.metrics import grouped_bootstrap  # noqa: E402

P2 = ROOT / "artifacts/audit/20261130_phase2"
SPLITS = ROOT / "artifacts/splits"
OUT = ROOT / "artifacts/audit/20261201_cross_machine"
N_BOOT = 2000
MIN_RATIO = 0.10


def groups(ids):
    reg = pd.read_parquet(SPLITS / "pdbbind_all_registry.parquet")
    g = reg.set_index("system_id")["protein_group"].to_dict()
    return [str(g.get(s, s)) for s in ids]


def load(tag: str, model: str) -> pd.DataFrame:
    f = P2 / f"gnn_predictions__{model}_{tag}.parquet"
    return pd.read_parquet(f) if f.exists() else pd.DataFrame()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="p2_static_crystal")
    ap.add_argument("--local-tag", default="b32")
    ap.add_argument("--remote-tag", default="remote")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)

    a = load(args.local_tag, args.model)
    b = load(args.remote_tag, args.model)
    if a.empty or b.empty:
        print(f"아직 둘 다 없다: 로컬 {len(a)}행 · 원격 {len(b)}행")
        print("  (원격 Phase 2 가 끝난 뒤 다시 돌려라)")
        return 1

    rows = []
    for fold in ("val", "test", "external_test"):
        ga, gb = a[a.fold == fold], b[b.fold == fold]
        if ga.empty or gb.empty:
            continue
        for seed in sorted(set(ga.seed) & set(gb.seed)):
            sa, sb = ga[ga.seed == seed], gb[gb.seed == seed]
            ysd = float(np.std(sa.y_true))
            rows.append(dict(
                fold=fold, seed=int(seed), n=len(sa),
                로컬_MAE=round(float(np.mean(np.abs(sa.y_true - sa.y_pred))), 4),
                원격_MAE=round(float(np.mean(np.abs(sb.y_true - sb.y_pred))), 4),
                로컬_학습성립=round(float(np.std(sa.y_pred)) / max(ysd, 1e-9), 3),
                원격_학습성립=round(float(np.std(sb.y_pred)) / max(ysd, 1e-9), 3),
            ))
    t = pd.DataFrame(rows)
    t["차이"] = (t.원격_MAE - t.로컬_MAE).round(4)
    print("=== 같은 설정·같은 시드 · 기계만 다름 ===")
    print(t.to_string(index=False))
    t.to_csv(OUT / "per_seed.csv", index=False)

    print("\n=== 짝 비교 (같은 시스템에서 원격 − 로컬) ===")
    vr = []
    for fold in sorted(t.fold.unique()):
        ga = a[a.fold == fold].groupby("system_id")
        gb = b[b.fold == fold].groupby("system_id")
        yt = ga.y_true.mean()
        pa, pb = ga.y_pred.mean(), gb.y_pred.mean()
        common = sorted(set(pa.index) & set(pb.index))
        if len(common) < 10:
            continue
        ea = np.abs(yt[common].to_numpy(float) - pa[common].to_numpy(float))
        eb = np.abs(yt[common].to_numpy(float) - pb[common].to_numpy(float))
        r = grouped_bootstrap({"d": eb - ea}, groups(list(common)),
                              lambda z: float(np.mean(z["d"])), n_resamples=N_BOOT)
        vr.append(dict(fold=fold, n=len(common), 차이=round(r.statistic, 4),
                       CI하=round(r.lower, 4), CI상=round(r.upper, 4),
                       판정="구분됨" if (r.lower > 0 or r.upper < 0) else "구분 안 됨"))
    v = pd.DataFrame(vr)
    print(v.to_string(index=False))
    v.to_csv(OUT / "paired.csv", index=False)

    print("\n=== 이 값을 어떻게 쓰나 ===")
    if len(t):
        span = float(np.abs(t.차이).max())
        print(f"  기계·판본 교란의 크기(최대 |시드별 MAE 차|): {span:.4f}")
        print(f"  → 모델 간 차이가 {span:.4f} 보다 작으면 '기계 차이와 구분되지 않는다'")
        print("    고 적어야 한다. 이것은 교란의 **상한**이다 — GPU·드라이버·torch·")
        print("    비결정성이 한 덩어리로 섞여 있고 분리하지 않았다.")
    ext = v[v.fold == "external_test"]
    if len(ext):
        row = ext.iloc[0]
        print(f"\n  external 짝 비교: {row.차이:+.4f} [{row.CI하:+.4f}, {row.CI상:+.4f}] → {row.판정}")
        if row.판정 == "구분 안 됨":
            print("    기계를 바꿨어도 external 숫자는 구분되지 않았다. 이 표본에서는")
            print("    교란이 작다는 뜻이다 — '효과가 없다' 는 증명은 아니다.")
    print(f"\n저장: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
