"""문서에 적힌 성능 수치가 **실제 산출물과 맞는지** 기계로 확인한다.

왜 필요한가
-----------
같은 모델의 test MAE 가 문서마다 다르게 적혀 있었다 (2026-11-30 실측):

    FINAL_REPORT / LIMITATIONS / docs/06   teacher_sed  1.277
    MODEL_COMPARISON §5                    teacher_sed  1.2766 · 1.2426
    고친 집계(이번 Phase 1)                teacher_sed  1.2625 · 1.2426

세 숫자가 다 맞다 — **다른 양**이기 때문이다. 1.277 은 시드 1개 판본(시드0),
1.2766 은 3시드 중 시드0, 1.2625 는 3시드의 시드평균, 1.2426 은 3시드 예측평균.
그래서 금지할 것은 "틀린 숫자"가 아니라 **무엇인지 안 적힌 숫자**다.

규칙
----
모델 이름이 나오는 줄의 1.0~1.9 범위 숫자는 셋 중 하나여야 한다:

1. 현재 산출물에서 계산되는 값(예측평균 / 시드평균 / 시드별 / CI 경계) 중 하나, 또는
2. 그 줄에 **판본 표시**가 있다(`시드0`, `1시드`, `v0.`, `정정`, `옛`, 취소선 등), 또는
3. 화이트리스트(`ALLOW_LINES`)에 등재된 줄 — 왜 예외인지 사유를 적는다.

종료코드 1 = 어긋난 줄이 있다. 공개 전 게이트로 쓸 수 있다.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCOREBOARD = ROOT / "artifacts/audit/20261130_phase1/scoreboard.csv"

DOCS = [
    "README.md", "FINAL_REPORT.md", "LIMITATIONS.md", "MODEL_COMPARISON.md",
    "FINAL_AUDIT.md", "STATUS.md", "DATA_ANALYSIS.md", "FEATURE_ANALYSIS.md",
    "docs/06_결과_전체기록.md",
    "docs/07_Phase1_정리검증.md",
    "docs/09_쉬운개발기록.md",
    "docs/10_Phase2_결과.md",
    "docs/12_Phase4_최종.md",
    "docs/11_Phase3_결과.md",
    "docs/13_GPU재학습_사전등록.md",
    "docs/14_GPU재학습_결과.md",
    "docs/15_모델_입력과_학습방법_쉬운설명.md",
    "PPT_SOURCE.md", "SED-GNN_Development_Specs/TASKS.md",
    "FINAL_VERIFICATION.md", "CURRENT_STATUS.md", "PORTFOLIO_STUDY_GUIDE.md",
    "SED-GNN_Development_Specs/README.md",
    "SED-GNN_Development_Specs/CHANGELOG.md",
    "SED-GNN_Development_Specs/EXPERIMENTS.md",
]

#: 판본이 표시된 줄로 보는 표지. 하나만 있으면 과거 판본 인용으로 인정한다
VERSION_MARKS = [
    "시드0", "시드 0", "1시드", "시드 1개", "v0.", "정정", "옛", "~~", "이전",
    "11-29", "11-28", "구판", "폐기", "철회", "과거", "당시", "예전",
    "재표본 500", "500회",
]

#: ★ 이 자리에 "0.xxx 칸이 있는 표 행은 건너뛴다"는 규칙을 뒀다가 **표 행 전체가
#: 조용히 검사에서 빠졌다**(2026-11-30). Spearman 칸 하나 때문에 MAE·CI 가 안
#: 검사된다. 지금은 범위(1.00~1.95)로만 걸러고, 줄 단위로는 구분할 수 없는
#: 값만 예외로 둔다.
#:   * "1.000" — p값이나 상관계수가 정확히 1.000 인 칸과 구분 불가
ALLOW_TOKENS = {"1.000"}

#: 부분집합 분석 절(전체 MAE 와 다른 양을 다룬다). 절 제목으로 판단한다
SUBSET_HEADING = re.compile(r"크기|분위|Q[1-4]|사분|오차 분석|구간별|per-size")

#: **다른 분할에서 다시 학습한** 절. 점수판(기본 분할)의 값과 같을 이유가 없다.
#: 부분집합과 같은 이유로 건너뛰지만, 왜 건너뛰는지는 다르므로 따로 둔다
#: (2026-12-01: FINAL_VERIFICATION §1.4 의 엄격 분할 표 9줄이 여기 걸렸다).
SCOPE_HEADING = re.compile(r"엄격한? ?(평가 )?분할|strict_?eval|다른 분할|분할별|"
                           r"valclean|size411|시간 분할|time2014")

_EXTRA: dict[str, set[float]] = {}
NUM = re.compile(r"(?<![\d.])([01]\.\d{3,4})(?![\d])")
LO, HI = 1.00, 1.95


#: 점수판에 없는 **측정된** 값을 담은 추가 파일. (경로, 모델열, 값열)
#: 코호트를 제한해서 다시 잰 MAE 같은 것 — 손으로 옮긴 숫자가 아니라 산출물이므로
#: 게이트가 알고 있어야 한다. 모르면 "문서가 틀렸다"는 거짓 경보가 난다.
EXTRA_SOURCES = [
    ("artifacts/audit/20261130_phase2/cohort_context.csv", "모델", "MAE"),
    ("artifacts/audit/20261130_phase4/time2014_test.csv", "model", "mae_pooled"),
    ("artifacts/audit/20261130_phase4/time2014_external.csv", "model", "mae_pooled"),
    ("artifacts/audit/20261130_phase3/cohort_context.csv", "모델", "MAE"),
    ("artifacts/audit/20261130_phase4/time2014_test.csv", "model", "mae_ci_low"),
    ("artifacts/audit/20261130_phase4/time2014_test.csv", "model", "mae_ci_high"),
]

#: 모델 이름에 붙은 꼬리표를 떼어 낸다: "static_ligand_md(표형·같은 시스템)" -> 본 이름
_SUFFIX = re.compile(r"\s*\(.*\)$")


def _extra_values(root: pathlib.Path) -> dict[str, set[float]]:
    out: dict[str, set[float]] = {}
    for rel, mcol, vcol in EXTRA_SOURCES:
        path = root / rel
        if not path.exists():
            continue
        d = pd.read_csv(path)
        if mcol not in d.columns or vcol not in d.columns:
            continue
        for m, v in zip(d[mcol].astype(str), d[vcol]):
            if pd.isna(v):
                continue
            out.setdefault(_SUFFIX.sub("", m).strip(), set()).add(float(v))
    return out


def allowed_values(sb: pd.DataFrame) -> dict[str, set[str]]:
    """모델 -> 그 모델에 대해 문서가 적어도 되는 숫자 문자열 집합."""
    out: dict[str, set[str]] = {}
    global _EXTRA
    _EXTRA = _extra_values(ROOT)
    for model, sub in sb.groupby("model"):
        vals: set[float] = set()
        for _, r in sub.iterrows():
            for col in ("mae_predavg", "mae_seedmean", "mae_seedmin", "mae_seedmax",
                        "mae_ci_low", "mae_ci_high", "rmse_predavg"):
                v = r.get(col)
                if pd.notna(v):
                    vals.add(float(v))
            if isinstance(r.get("mae_seed_values"), str):
                vals.update(float(x) for x in r["mae_seed_values"].split(";"))
        s: set[str] = set()
        for v in vals | _EXTRA.get(str(model), set()):
            s.add(f"{v:.4f}")
            s.add(f"{v:.3f}")
            # 반올림 표기 차이를 허용한다 (1.2426 -> 1.243 / 1.242)
            s.add(f"{v - 5e-4:.3f}")
            s.add(f"{v + 5e-4:.3f}")
        out[model] = s
    return out


def scan(docs: list[str], allowed: dict[str, set[str]]) -> tuple[pd.DataFrame, list[str]]:
    models = sorted(allowed, key=len, reverse=True)
    rows, skipped_sections = [], []
    for rel in docs:
        path = ROOT / rel
        if not path.exists():
            rows.append(dict(file=rel, line=0, status="파일 없음", text="", model="", number=""))
            continue
        skip_at_level: int | None = None   # 이 깊이 이하가 건너뛰는 구간
        for i, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if text.startswith("#"):
                level = len(text) - len(text.lstrip("#"))
                heading = text.lstrip("# ").strip()
                # ★ 절 제목에 판본이 적혀 있으면 그 절 전체가 판본 표시된 것으로 본다.
                #   표 50줄마다 "재표본 500회"를 적는 것은 읽기 어렵고, 독자도 제목을
                #   보고 읽는다. 대신 건너뛴 절을 전부 출력해서 **숨지 않게** 한다.
                # ★ 하위 절은 상위 절의 표시를 물려받는다. `## 1. 분자 크기별` 아래의
                #   `### 1.2` 가 다시 검사 대상이 되면 같은 부분집합을 두 규칙으로
                #   다루게 된다(실제로 그래서 오탐 3건이 났다).
                if skip_at_level is not None and level > skip_at_level:
                    continue
                skip_at_level = None
                marked = any(mark in heading for mark in VERSION_MARKS)
                scoped = bool(SCOPE_HEADING.search(heading))
                if bool(SUBSET_HEADING.search(heading)) or marked or scoped:
                    skip_at_level = level
                    why = ("판본 표시" if marked else
                           "다른 분할" if scoped else "부분집합")
                    skipped_sections.append(f"{rel}:L{i} [{why}] {heading}")
            in_subset = skip_at_level is not None
            if in_subset:
                continue
            hits = [m for m in models if m in text]
            if not hits:
                continue
            if any(mark in text for mark in VERSION_MARKS):
                continue
            nums = [n for n in NUM.findall(text)
                    if LO <= float(n) <= HI and n not in ALLOW_TOKENS]
            if not nums:
                continue
            ok = set()
            for m in hits:
                ok |= allowed[m]
            bad = [n for n in nums if n not in ok]
            if bad:
                rows.append(dict(file=rel, line=i, status="불일치",
                                 model="|".join(hits[:2]), number=",".join(bad),
                                 text=text.strip()[:140]))
    return pd.DataFrame(rows), skipped_sections


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scoreboard", default=str(SCOREBOARD))
    ap.add_argument("--out", default="artifacts/audit/20261130_phase1/report_number_check.csv")
    args = ap.parse_args(argv)

    sb = pd.read_csv(args.scoreboard)
    allowed = allowed_values(sb)
    bad, skipped = scan(DOCS, allowed)
    if skipped:
        print(f"부분집합 절 {len(skipped)}개는 건너뜀 (전체 MAE 와 다른 양):")
        for s_ in skipped:
            print(f"  - {s_}")
        print()
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    bad.to_csv(out, index=False)
    if bad.empty:
        print(f"문서 {len(DOCS)}개 · 어긋난 줄 0건")
        return 0
    print(f"★ 어긋난 줄 {len(bad)}건 (판본 표시도 없고 현재 산출물과도 다름)\n")
    for f, sub in bad.groupby("file"):
        print(f"--- {f} ({len(sub)}건)")
        for r in sub.itertuples():
            print(f"  L{r.line:<5} [{r.number}] {r.model}\n        {r.text}")
    print(f"\n저장: {out}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
