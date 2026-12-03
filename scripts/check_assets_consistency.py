"""PORTFOLIO_ASSETS 의 그림·CSV 가 **최종 산출물과 같은 숫자**인지 확인한다.

왜 필요한가
-----------
그림은 PNG 라서 안을 볼 수 없다. 그래서 `build_portfolio_assets.py` 는 그림마다
**그 그림을 그린 데이터프레임을 CSV 로 함께** 저장한다. 이 스크립트는 그 CSV 를
**원본 산출물과 대조**한다. 그림이 옛 결과로 그려졌는데 문서만 갱신되는 사고를
막는 것이 목적이다(이 저장소에서 fig11 이 이미 한 번 조용히 깨졌다).

검사
----
  1. 짝 맞음   : figures/*.png 마다 tables/*.csv 가 있는가 (양쪽 다)
  2. 신선도    : CSV 가 그 그림의 **원본 산출물보다 새로운가**
  3. 값 일치   : 지정한 그림은 원본 파일의 숫자와 소수 4자리까지 같은가
  4. 빠짐      : MISSING.txt 가 비어 있는가

종료코드 1 = 어긋난 것이 있다. 공개 전 게이트로 쓸 수 있다.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
ASSETS = ROOT / "PORTFOLIO_ASSETS"

#: 그림이름 → (원본 산출물 경로, 대조 설명). 원본이 CSV 보다 새로우면 '낡음'.
SOURCES: dict[str, list[str]] = {
    "05_모델별_MAE_RMSE": ["artifacts/audit/20261130_phase1/scoreboard.csv"],
    "06_MD_추가효과": ["artifacts/audit/20261130_phase1/scoreboard.csv"],
    "07_에너지_추가효과": ["artifacts/audit/20261130_phase1/scoreboard.csv"],
    "10_학습곡선": ["artifacts/models/pdbbind_all/cold_protein"],
    "11_GNN_예측붕괴": ["artifacts/audit/20261130_phase2/fix_vs_original.csv",
                   "artifacts/audit/20261201_diagnose/batch_sweep.csv",
                   "artifacts/audit/20261130_phase2/learning_check_remote.csv"],
    "12_유사도_성능관계": ["artifacts/audit/20261130_phase1/max_identity.csv"],
}

#: 값 대조 — (그림, 원본, 그림CSV 열, 원본 열, 맞출 키). 숫자가 실제로 같은지 본다.
VALUE_CHECKS = [
    ("11_GNN_예측붕괴", "artifacts/audit/20261130_phase2/learning_check_remote.csv",
     "배치32·3시드", "예측평균"),
]


def newest(p: pathlib.Path) -> float:
    if p.is_dir():
        files = [f for f in p.rglob("*") if f.is_file()]
        return max((f.stat().st_mtime for f in files), default=0.0)
    return p.stat().st_mtime if p.exists() else 0.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", default="PORTFOLIO_ASSETS")
    a = ap.parse_args(argv)
    base = ROOT / a.assets
    figs = {p.stem: p for p in sorted((base / "figures").glob("*.png"))}
    tabs = {p.stem: p for p in sorted((base / "tables").glob("*.csv"))}
    bad: list[str] = []

    print(f"=== 1. 짝 맞음 (그림 {len(figs)} · 표 {len(tabs)}) ===")
    only_fig = sorted(set(figs) - set(tabs))
    only_tab = sorted(set(tabs) - set(figs))
    for n in only_fig:
        bad.append(f"표가 없는 그림: {n}")
    for n in only_tab:
        print(f"  (그림 없는 표: {n} — 표만 있는 항목일 수 있다)")
    print(f"  짝 맞은 것 {len(set(figs) & set(tabs))}개 · 표 없는 그림 {len(only_fig)}개")

    print("\n=== 2. 신선도 (CSV 가 원본보다 새로운가) ===")
    rows = []
    for name, srcs in SOURCES.items():
        if name not in tabs:
            bad.append(f"대조 대상인데 표가 없다: {name}")
            continue
        t_csv = tabs[name].stat().st_mtime
        for s in srcs:
            p = ROOT / s
            if not p.exists():
                rows.append(dict(그림=name, 원본=s, 상태="원본 없음"))
                bad.append(f"원본 없음: {s} ({name})")
                continue
            t_src = newest(p)
            ok = t_csv >= t_src - 1          # 1초 여유
            rows.append(dict(그림=name, 원본=s, 상태="최신" if ok else "★낡음",
                             차이_초=round(t_csv - t_src)))
            if not ok:
                bad.append(f"그림이 원본보다 낡았다: {name} ← {s} "
                           f"({int(t_src - t_csv)}초 뒤처짐)")
    print(pd.DataFrame(rows).to_string(index=False) if rows else "  대조 대상 없음")

    print("\n=== 3. 값 일치 ===")
    for fig, src, tag, unit in VALUE_CHECKS:
        if fig not in tabs or not (ROOT / src).exists():
            bad.append(f"값 대조 불가: {fig} ← {src}")
            continue
        d = pd.read_csv(tabs[fig])
        o = pd.read_csv(ROOT / src)
        sub = d[d.예산 == tag] if "예산" in d.columns else pd.DataFrame()
        o = o[o.단위 == unit] if "단위" in o.columns else o
        if sub.empty or o.empty:
            bad.append(f"값 대조 대상이 비었다: {fig} (태그 {tag} / 단위 {unit})")
            continue
        o = o.assign(모델=o.model.str.replace("p2_", "", regex=False))
        # ★ 그림은 test·external 만 싣는다(train·val 은 일부러 안 그린다).
        #   원본 전체와 outer join 하면 그 둘이 '빠짐' 으로 잡혀 **거짓 경보**가 난다.
        #   그림이 실제로 담은 fold 로만 대조한다.
        folds = sorted(sub.fold.dropna().unique())
        o = o[o.fold.isin(folds)]
        m = sub.merge(o[["모델", "fold", "비율"]], on=["모델", "fold"], how="outer",
                      indicator=True)
        miss = m[m._merge != "both"]
        diff = m[(m._merge == "both") & ((m.SD비 - m.비율).abs() > 1e-4)]
        print(f"  {fig} ← {src}: 짝 {len(m) - len(miss)}개 · 빠짐 {len(miss)} · "
              f"값 다름 {len(diff)}")
        if len(miss):
            print(miss[["모델", "fold", "_merge"]].to_string(index=False))
            bad.append(f"{fig}: 짝이 맞지 않는 행 {len(miss)}개")
        if len(diff):
            print(diff[["모델", "fold", "SD비", "비율"]].to_string(index=False))
            bad.append(f"{fig}: 값이 다른 행 {len(diff)}개")

    print("\n=== 4. 빠짐 목록 ===")
    mf = base / "MISSING.txt"
    txt = mf.read_text(encoding="utf-8").strip() if mf.exists() else ""
    # ★ 이 파일은 비어 있지 않고 "없음" 문장을 담는다(사람이 읽는 파일이므로).
    #   그 문장을 '빠짐 있음' 으로 읽으면 거짓 경보가 난다.
    if txt in {"만들지 못한 자료 없음", "없음", "-"}:
        txt = ""
    if txt:
        print(txt)
        bad.append(f"MISSING.txt 가 비어 있지 않다 ({len(txt.splitlines())}줄)")
    else:
        print("  비어 있다 ✓")

    print()
    if bad:
        print(f"★ 어긋난 것 {len(bad)}건")
        for b in bad:
            print(f"  - {b}")
        return 1
    print(f"그림 {len(figs)} · 표 {len(tabs)} · 어긋난 것 0건")
    return 0


if __name__ == "__main__":
    sys.exit(main())
