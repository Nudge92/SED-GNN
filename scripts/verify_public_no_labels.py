"""공개 사본에 **개별 실험 결합친화도 값이 들어 있지 않은지** 독립적으로 확인한다.

왜 따로 짜는가
--------------
`build_public_release.py` 가 스스로 "라벨 0건" 이라고 보고한다. 그런데 **빠뜨린
경로나 느슨한 조건 때문에 통과한 것**과 **정말 없는 것**을 그 보고로는 구분할 수 없다.
그래서 **만들어진 결과물만 보고** 다시 센다(빌더 코드를 읽지 않는다).

전제 (중요)
-----------
★ **익명화했다는 이유로 재배포가 허용된다고 판단하지 않는다.** PDBbind 의 실험
친화도는 재배포 허가가 확인되지 않았다. 그러므로 이 검사의 기준은 "되돌릴 수
있는가" 가 아니라 **"개별 복합체의 실험값이 어떤 형태로든 들어 있는가"** 다.
해시로 가린 식별자 옆에 실험값이 있어도 **탈락**으로 센다 — 값 자체가 데이터다.

무엇을 찾나
-----------
  A. 표 파일(csv/parquet/json)에서 **식별자 열**과 **실험값 열**이 같이 있는 경우
  B. 식별자 열이 없어도 **실험값 열**이 행 단위로 들어 있는 경우(순서만 알면 붙는다)
  C. 본문(md/txt)에서 `PDB ID + 숫자` 가 한 줄에 같이 나오는 경우
  D. zip 안에서도 같은 검사 (디렉터리와 zip 이 다를 수 있다)

종료코드 1 = 후보가 있다.
"""
from __future__ import annotations

import argparse
import io
import json
import pathlib
import re
import sys
import zipfile

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]

#: 개별 실험 측정값이 들어가는 열 이름
LABEL_COLS = {"y_true", "value", "pkd", "pki", "pic50", "affinity", "label",
              "measurement", "exp_value", "experimental"}
#: 복합체를 가리키는 열 이름 (해시로 가린 것도 포함 — 값이 붙어 있으면 탈락)
ID_COLS = {"system_id", "pdb_id", "complex_id", "system", "pdb", "code",
           "system_hash", "id"}
#: 본문에서 PDB ID 처럼 보이는 토큰.
#: ★ 뒤 3자에 **글자가 하나는 있어야** 한다. 이 조건이 없으면 `2026`(연도)·
#:   `2016`·`5784`(쪽수·개수)가 전부 걸려 **거짓 양성이 20여 건** 나왔다.
#:   전부 숫자인 PDB ID 도 존재하지만, 그런 토큰은 아래 DIGIT_ID 로 **PDB 문맥에서만**
#:   본다(느슨하게 풀지 않고 조건을 나눈다).
PDB_TOKEN = re.compile(r"\b[0-9](?=[a-z0-9]{3}\b)(?=[0-9a-z]*[a-z])[a-z0-9]{3}\b", re.I)
#: 전부 숫자인 4자 토큰 — 같은 줄에 PDBbind 문맥이 있을 때만 식별자로 본다
DIGIT_ID = re.compile(r"\b[1-9][0-9]{3}\b")
PDB_CONTEXT = re.compile(r"pdb\s*(code|id)|pdbbind|complex", re.I)
#: pKd 범위의 숫자 (2.0~14.0, 소수 1자리 이상)
PKD_NUM = re.compile(r"\b(?:[2-9]|1[0-4])\.\d+\b")

SKIP_TEXT = {"MANIFEST.csv", "SCAN_AFTER_BUILD.csv", "SUMMARY.json", "MISSING.txt"}

#: ★ 예외 — **사유를 적어서** 허용한다(정규식을 느슨하게 하지 않는다).
#:   `prediction`·`in_training_set` 열이 보이는 블록은 **우리 모델의 출력**이고
#:   실험 측정값이 아니다. 그 줄의 PDB 코드는 공개 식별자이며, 함께 적힌 숫자는
#:   모델이 낸 예측이다(`in_training_set=False` = 그 라벨을 본 적이 없다).
#:   실험값이 섞여 들어오면 열 이름이 `y_true`·`value` 로 나타나므로 A·B 검사가 잡는다.
PREDICTION_BLOCK = re.compile(r"in_training_set|^\s*prediction\b|\bprediction\s*$", re.M)
#: 줄 단위 예외 — 그 줄 자체가 "예측값" 임을 밝히고 있는 경우.
#:   예: "예측 실행 예시 | `1a28:STR → 7.174` (둘 다 `in_training_set=False`)"
#:   `in_training_set=False` 는 **그 라벨을 본 적이 없다**는 표시이므로 실험값일 수 없다.
PREDICTION_LINE = re.compile(r"in_training_set\s*=\s*False|예측 실행 예시|예측값", re.I)
#: 집계값만 담은 열 이름(개별 측정이 아니다) — 평균·중앙값·오차 등
AGG_HINT = re.compile(r"mae|rmse|mean|median|std|ci_|p_bh|spearman|pearson|margin|"
                      r"마진|중앙값|평균|비율|차이|delta|Δ", re.I)


def _prediction_line_numbers(text: str) -> set[int]:
    """예측 출력이 적힌 코드 블록의 줄 번호. 그 블록 안은 실험값이 아니다."""
    lines = text.splitlines()
    out: set[int] = set()
    start = None
    for i, line in enumerate(lines, 1):
        if line.lstrip().startswith("```"):
            if start is None:
                start = i
            else:
                block = "\n".join(lines[start - 1:i])
                if PREDICTION_BLOCK.search(block):
                    out.update(range(start, i + 1))
                start = None
    return out


def table_findings(name: str, df: pd.DataFrame) -> list[str]:
    cols = {str(c).lower() for c in df.columns}
    ids = ID_COLS & cols
    labs = {c for c in cols if c in LABEL_COLS}
    out = []
    if labs and ids:
        out.append(f"식별자({sorted(ids)}) + 실험값({sorted(labs)}) 동시 존재 · {len(df)}행")
    elif labs:
        # 집계표의 'value' 같은 것은 제외하되, 행 수가 많으면 개별값으로 본다
        if len(df) > 20:
            out.append(f"실험값 열({sorted(labs)}) {len(df)}행 (식별자 없음 — 순서로 붙을 수 있다)")
    return out


def scan_bytes(name: str, data: bytes) -> list[str]:
    suf = pathlib.PurePath(name).suffix.lower()
    base = pathlib.PurePath(name).name
    try:
        if suf == ".csv":
            return table_findings(name, pd.read_csv(io.BytesIO(data)))
        if suf == ".parquet":
            return [f"parquet 파일 자체가 들어 있다 ({len(data)} B) — 공개 사본에는 없어야 한다"]
        if suf == ".json":
            obj = json.loads(data.decode("utf-8", "replace"))
            if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                return table_findings(name, pd.DataFrame(obj))
            txt = json.dumps(obj, ensure_ascii=False)
            keys = {k.lower() for k in re.findall(r'"([^"]+)"\s*:', txt)}
            if (keys & LABEL_COLS) and (keys & ID_COLS):
                return [f"JSON 에 식별자+실험값 키가 함께 있다 ({sorted(keys & LABEL_COLS)})"]
            return []
        if suf in {".md", ".txt"} and base not in SKIP_TEXT:
            out = []
            text = data.decode("utf-8", "replace")
            pred_lines = _prediction_line_numbers(text)
            for i, line in enumerate(text.splitlines(), 1):
                if i in pred_lines or PREDICTION_LINE.search(line):
                    continue            # 예측 출력 (위 PREDICTION_* 사유)
                if AGG_HINT.search(line):
                    continue            # 집계 수치가 적힌 줄
                toks = PDB_TOKEN.findall(line)
                if not toks and PDB_CONTEXT.search(line):
                    toks = DIGIT_ID.findall(line)
                nums = PKD_NUM.findall(line)
                if toks and nums:
                    out.append(f"L{i}: PDB ID {toks[:3]} 와 숫자 {nums[:3]} 가 같은 줄")
            return out[:5]
    except pd.errors.EmptyDataError:
        return []                                # 빈 CSV(헤더조차 없음) = 내용 없음
    except Exception as e:                       # 그 밖의 읽기 실패는 숨기지 않는다
        return [f"읽기 실패: {type(e).__name__}: {e}"]
    return []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", nargs="*", default=["PUBLIC_RELEASE"])
    ap.add_argument("--zips", nargs="*",
                    default=["SED-GNN_PUBLIC.zip", "SED-GNN_PORTFOLIO_COMPLETE.zip"])
    a = ap.parse_args(argv)
    bad: list[tuple[str, str, str]] = []
    n_files = 0

    for d in a.dirs:
        p = ROOT / d
        if not p.exists():
            print(f"[건너뜀] {d} 없음")
            continue
        print(f"=== 디렉터리 {d} ===")
        for f in sorted(p.rglob("*")):
            if not f.is_file():
                continue
            n_files += 1
            for hit in scan_bytes(str(f.relative_to(p)), f.read_bytes()):
                bad.append((d, str(f.relative_to(p)), hit))
        print(f"  파일 {n_files}개 검사")

    for z in a.zips:
        p = ROOT / z
        if not p.exists():
            print(f"[건너뜀] {z} 없음")
            continue
        print(f"=== zip {z} ===")
        with zipfile.ZipFile(p) as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
            for n in names:
                n_files += 1
                for hit in scan_bytes(n, zf.read(n)):
                    bad.append((z, n, hit))
        print(f"  파일 {len(names)}개 검사")

    print()
    if bad:
        print(f"★★ 개별 실험값 후보 {len(bad)}건 — 공개하면 안 된다")
        t = pd.DataFrame(bad, columns=["대상", "경로", "내용"])
        print(t.to_string(index=False))
        out = ROOT / "artifacts/audit/20261201_finalize"
        out.mkdir(parents=True, exist_ok=True)
        t.to_csv(out / "public_label_scan.csv", index=False)
        return 1
    print(f"검사 {n_files}개 · 개별 실험 친화도 값 **0건** ✅")
    print("  (기준: 익명화 여부와 무관하게 '값이 들어 있는가' 로 판정했다)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
