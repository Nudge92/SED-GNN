"""항목 4·5 집계: val 정리 분할과 크기 맞춘 무작위 대조(다중 시드).

항목 4 — val ↔ external 유사성
    val 은 조기 종료와 모델 선택에 쓰인다. external 과 비슷한 시스템이 val 에
    남아 있으면 "external 에서 가장 좋은 모델"을 고르는 과정이 external 을 닮은
    데이터를 본다. `valclean` 은 val 에서 그런 시스템을 덜어낸 분할이다
    (train·test·external 은 건드리지 않았다 — 그래야 숫자를 맞댈 수 있다).

항목 5 — 엄격 분할의 '데이터가 줄어서'와 '덜 비슷해서'를 가른다
    `strict_eval` 은 external 과 비슷한 train 을 쳐내 411개가 남은 분할이다.
    `size411_random*` 은 **크기만 맞춘** 무작위 대조다 — 같은 411개지만
    유사도를 기준으로 고르지 않았다. 둘의 차이가 '유사성 제거'의 몫이고,
    cold_protein 과 무작위 대조의 차이가 '데이터 양'의 몫이다.
    시드 3개(0,1,2)를 돌려 대조 자체의 폭을 센다.

판정: 군집(단백질 그룹) 부트스트랩 2,000회. 신뢰구간이 0 을 포함하면
"구분되지 않았다"로 쓴다 — "효과가 없다"로 쓰지 않는다.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sedgnn.evaluation.metrics import grouped_bootstrap  # noqa: E402

MODELS = pathlib.Path(ROOT / "artifacts/models/pdbbind_all_r3")
SPLITS = ROOT / "artifacts/splits"
OUT = ROOT / "artifacts/audit/20261201_items45"
MODEL = "static_ligand"
COHORT = "full"
N_BOOT = 2000


def _groups(ids: list[str]) -> list[str]:
    reg = pd.read_parquet(SPLITS / "pdbbind_all_registry.parquet")
    g = reg.set_index("system_id")["protein_group"].to_dict()
    return [str(g.get(s, s)) for s in ids]


def _external(scheme: str) -> pd.DataFrame:
    f = MODELS / scheme / "predictions.parquet"
    if not f.exists():
        return pd.DataFrame()
    p = pd.read_parquet(f)
    p = p[(p.model == MODEL) & (p.fold == "external_test")]
    if "cohort" in p.columns:
        p = p[p.cohort == COHORT]
    return p


def _mae_ci(p: pd.DataFrame, seed: int = 0):
    ids = p.system_id.astype(str).tolist()
    vals = {"e": np.abs(p.y_true.to_numpy(float) - p.y_pred.to_numpy(float))}
    r = grouped_bootstrap(vals, _groups(ids), lambda d: float(np.mean(d["e"])),
                          n_resamples=N_BOOT, seed=seed)
    return r


def _paired_ci(a: pd.DataFrame, b: pd.DataFrame, seed: int = 0):
    """같은 시스템에서의 짝 차이 (a - b). 음수면 a 가 낫다."""
    aa = a.groupby("system_id").y_pred.mean()
    bb = b.groupby("system_id").y_pred.mean()
    yt = a.groupby("system_id").y_true.mean()
    common = sorted(set(aa.index) & set(bb.index))
    if not common:
        return None
    ea = np.abs(yt[common].to_numpy(float) - aa[common].to_numpy(float))
    eb = np.abs(yt[common].to_numpy(float) - bb[common].to_numpy(float))
    r = grouped_bootstrap({"d": ea - eb}, _groups(list(common)),
                          lambda d: float(np.mean(d["d"])), n_resamples=N_BOOT, seed=seed)
    return r, len(common)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    schemes = ["cold_protein", "valclean", "strict_eval",
               "size411_random", "size411_random_s1", "size411_random_s2"]

    rows = []
    preds = {}
    for s in schemes:
        p = _external(s)
        if p.empty:
            rows.append(dict(분할=s, 상태="예측 없음"))
            continue
        preds[s] = p
        r = _mae_ci(p)
        # 중앙값 기준선: external 라벨의 중앙값을 쓰지 않는다 (그건 누수다).
        # train 라벨의 중앙값으로 external 을 맞힌 값과 비교한다.
        rows.append(dict(
            분할=s, n=len(p), n시드=p.seed.nunique() if "seed" in p else 1,
            external_MAE=round(r.statistic, 4),
            CI하=round(r.lower, 4), CI상=round(r.upper, 4),
            군집수=r.n_groups, 상태=r.status,
        ))
    t = pd.DataFrame(rows)
    print("=== 외부셋(107개) 에서의 static_ligand · 분할별 ===")
    print(t.to_string(index=False))
    t.to_csv(OUT / "external_by_split.csv", index=False)

    print("\n=== 항목 4: val 정리가 external 숫자를 바꿨나 (짝 비교) ===")
    pr = []
    if "valclean" in preds and "cold_protein" in preds:
        res = _paired_ci(preds["valclean"], preds["cold_protein"])
        if res:
            r, n = res
            pr.append(dict(비교="valclean − cold_protein", n짝=n,
                           차이=round(r.statistic, 4), CI하=round(r.lower, 4),
                           CI상=round(r.upper, 4),
                           판정="구분됨" if (r.lower > 0 or r.upper < 0) else "구분 안 됨"))
    print(pd.DataFrame(pr).to_string(index=False) if pr else "비교 불가")

    print("\n=== 항목 5: 마진 분해 (무작위 대조 3시드) ===")
    mr = []
    base = "cold_protein"
    for s in ["size411_random", "size411_random_s1", "size411_random_s2", "strict_eval"]:
        if s not in preds or base not in preds:
            continue
        res = _paired_ci(preds[s], preds[base])
        if res:
            r, n = res
            mr.append(dict(분할=s, n짝=n, vs_cold_protein=round(r.statistic, 4),
                           CI하=round(r.lower, 4), CI상=round(r.upper, 4),
                           판정="구분됨" if (r.lower > 0 or r.upper < 0) else "구분 안 됨"))
    mt = pd.DataFrame(mr)
    print(mt.to_string(index=False) if len(mt) else "비교 불가")
    if len(mt):
        rnd = mt[mt.분할.str.startswith("size411_random")]
        if len(rnd):
            print(f"\n무작위 대조 3시드 손해: "
                  f"{', '.join(f'{v:+.4f}' for v in rnd.vs_cold_protein)}  "
                  f"→ 평균 {rnd.vs_cold_protein.mean():+.4f} · 폭 "
                  f"{rnd.vs_cold_protein.max()-rnd.vs_cold_protein.min():.4f}")
        st = mt[mt.분할 == "strict_eval"]
        if len(st) and len(rnd):
            tot = float(st.vs_cold_protein.iloc[0])
            size = float(rnd.vs_cold_protein.mean())
            print(f"엄격 분할 총 손해 {tot:+.4f} = 데이터양 {size:+.4f} "
                  f"+ 유사성제거 {tot-size:+.4f}")
            if tot != 0:
                print(f"  → 양의 몫 {size/tot*100:.0f}% · 유사성 몫 {(tot-size)/tot*100:.0f}%")
    # ---- 중앙값 기준 마진 틀 (포트폴리오가 쓰는 눈금) ----
    # 기준선: **train 라벨**의 중앙값으로 external 을 전부 맞힌다.
    # external 라벨의 중앙값을 쓰면 그 자체가 누수다.
    print("\n=== 항목 5 (중앙값 기준 마진 틀) ===")
    from sedgnn.data.splits import load_split
    from sedgnn.data.targets import build_targets
    import json as _json
    med_rows = []
    for s in ["cold_protein", "size411_random", "size411_random_s1",
              "size411_random_s2", "strict_eval"]:
        if s not in preds:
            continue
        sp = load_split(SPLITS / f"pdbbind_all__{s}.json")
        pr_ = preds[s]
        yt = pr_.groupby("system_id").y_true.mean()
        yp = pr_.groupby("system_id").y_pred.mean()
        ids = sorted(yt.index)
        # train 라벨 중앙값
        tr = pr_  # external 예측에는 train 라벨이 없으므로 metrics 쪽에서 읽는다
        # train 라벨 중앙값은 **그 분할의 train fold 예측 파일**에서 센다.
        # external 라벨은 절대 쓰지 않는다 (그건 누수다).
        allp = pd.read_parquet(MODELS / s / "predictions.parquet")
        trf = allp[(allp.model == MODEL) & (allp.fold == "train")]
        if "cohort" in trf.columns:
            trf = trf[trf.cohort == COHORT]
        med = float(trf.groupby("system_id").y_true.mean().median())
        assert np.isfinite(med), f"{s}: train 라벨 중앙값을 낼 수 없다"
        e_model = np.abs(yt[ids].to_numpy(float) - yp[ids].to_numpy(float))
        e_med = np.abs(yt[ids].to_numpy(float) - float(med))
        r = grouped_bootstrap({"d": e_med - e_model}, _groups(list(ids)),
                              lambda d: float(np.mean(d["d"])), n_resamples=N_BOOT)
        _ts = _json.load(open(MODELS / s / "train_summary.json"))
        n_fit = int(_ts["fold_sizes"]["train"])          # 라벨 있는 학습 개수
        n_manifest = len(sp.train)                       # manifest 의 train (라벨 없는 것 포함)
        med_rows.append(dict(분할=s, 학습_라벨있음=n_fit, manifest_train=n_manifest,
                             train중앙값=round(float(med), 3),
                             중앙값대비마진=round(r.statistic, 4),
                             CI하=round(r.lower, 4), CI상=round(r.upper, 4),
                             판정="중앙값보다 나음" if r.lower > 0 else "구분 안 됨"))
    md = pd.DataFrame(med_rows)
    print(md.to_string(index=False) if len(md) else "계산 불가")
    if len(md):
        md.to_csv(OUT / "margin_vs_median.csv", index=False)
        base_m = float(md[md.분할 == "cold_protein"].중앙값대비마진.iloc[0])
        rnd_m = md[md.분할.str.startswith("size411_random")].중앙값대비마진
        st_m = md[md.분할 == "strict_eval"].중앙값대비마진
        if len(rnd_m) and len(st_m):
            st_v = float(st_m.iloc[0])
            print(f"\n  cold_protein(2410) 마진 {base_m:+.4f}")
            print(f"  무작위411 3시드    {', '.join(f'{v:+.4f}' for v in rnd_m)}"
                  f"  (평균 {rnd_m.mean():+.4f} · 폭 {rnd_m.max()-rnd_m.min():.4f})")
            print(f"  엄격411            {st_v:+.4f}")
            lost = base_m - st_v
            lost_size_mean = base_m - float(rnd_m.mean())
            lost_size_min = base_m - float(rnd_m.max())
            lost_size_max = base_m - float(rnd_m.min())
            # ★ 분모는 **총 마진**(cold_protein 의 중앙값 대비 우위)으로 통일한다.
            #   '잃은 마진' 을 분모로 쓰면 같은 데이터로 다른 백분율이 나와
            #   옛 보고와 어긋나 보인다.
            print(f"\n  총 마진 {base_m:+.4f} 를 셋으로 나눈다 (분모 = 총 마진):")
            print(f"    ① 데이터양이 줄어서  {lost_size_mean:+.4f} "
                  f"({lost_size_mean/base_m*100:.0f}%)"
                  f"  — 대조 시드에 따라 {lost_size_min/base_m*100:.0f}~"
                  f"{lost_size_max/base_m*100:.0f}%")
            print(f"    ② 비슷한 학습데이터가 사라져서 {lost-lost_size_mean:+.4f} "
                  f"({(lost-lost_size_mean)/base_m*100:.0f}%)")
            print(f"    ③ 남은 진짜 일반화  {st_v:+.4f} "
                  f"({st_v/base_m*100:.0f}%)  CI {float(st_m.iloc[0]):.4f} 는 위 표 참조")
            print(f"    합계 확인: {lost_size_mean + (lost-lost_size_mean) + st_v:+.4f}"
                  f" = {base_m:+.4f}")
            print("\n  ★ 대조 시드 폭이 데이터양 몫과 비슷하다 — 1시드 분해는 "
                  "시드에 따라 갈린다. 범위를 함께 보고한다.")

    if len(mt):
        mt.to_csv(OUT / "margin_decomposition.csv", index=False)
    if pr:
        pd.DataFrame(pr).to_csv(OUT / "item4_valclean.csv", index=False)
    print(f"\n저장: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
