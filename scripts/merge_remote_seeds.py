"""원격에서 **시드마다 따로 돌린** 예측 파일을 변종별 한 파일로 합친다.

왜 필요한가
-----------
로컬에서는 한 번 실행에 3시드를 돌려 `gnn_predictions__<변종>.parquet` 한 개에
`seed` 열로 3개가 들어간다. 원격에서는 처리량을 올리려고 **시드를 따로 작업으로
띄웠다** — 그래서 `<변종>_remote_s0/_s1/_s2` 세 파일이 되고, `model` 열에도
`_s0` 가 박힌다. 채점 스크립트는 "한 변종 = 한 파일 = 3시드" 를 기대하므로
그대로는 축 이름이 어긋나 비교가 안 된다.

이 스크립트는 세 파일을 합쳐 `<변종>_remote.parquet` 을 만들고 `model` 을
`<변종>_remote` 로 통일한다. **원본 세 파일은 지우지 않는다.**

검사 (하나라도 어긋나면 멈춘다)
-------------------------------
  1. 시드가 0,1,2 로 서로 다른가 (같은 시드를 두 번 세면 시드폭이 0 이 된다)
  2. 세 시드의 (fold, system_id) 집합이 **완전히 같은가** — 다르면 짝지은 비교
     가 성립하지 않는다
  3. 같은 system_id 의 라벨 y_true 가 시드끼리 같은가
  4. 합친 행 수 = 세 파일 행 수의 합
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]

#: (디렉터리, 변종 이름들, 파일 접두어)
TARGETS = [
    ("artifacts/audit/20261130_phase2",
     ["p2_static_crystal", "p2_md_summary", "p2_frame_f1", "p2_frame_f6"]),
    ("artifacts/audit/20261130_phase3",
     ["p3_aux_off", "p3_aux_on", "p3_aux_shuffled", "p3_aux_no_extra"]),
    ("artifacts/models/pdbbind_all_remote/cold_protein",
     ["static_gnn_f025", "static_gnn_f050", "static_gnn_f100"]),
]


def merge_one(d: pathlib.Path, name: str, tag: str, seeds: list[int],
              dry: bool) -> dict:
    parts = []
    for s in seeds:
        suf = f"_{tag}_s{s}" if tag else f"_s{s}"
        p = d / f"gnn_predictions__{name}{suf}.parquet"
        if not p.exists():
            return {"변종": name, "상태": f"없음({p.name})"}
        parts.append((s, pd.read_parquet(p)))

    # 1) 시드가 서로 다른가
    got = [sorted(x.seed.unique()) for _, x in parts]
    if [len(g) for g in got] != [1] * len(parts) or [g[0] for g in got] != seeds:
        raise SystemExit(f"★ {name}: 파일 안의 seed 가 기대와 다르다 {got}")

    # 2) 코호트가 같은가
    keys = [set(zip(x.fold, x.system_id)) for _, x in parts]
    if len({frozenset(k) for k in keys}) != 1:
        a, b = keys[0], keys[1]
        raise SystemExit(f"★ {name}: 시드끼리 시스템 집합이 다르다 "
                         f"(차이 {len(a ^ b)}개) — 짝지은 비교 불가")

    # 3) 라벨이 같은가
    base = parts[0][1].set_index(["fold", "system_id"]).y_true
    for s, x in parts[1:]:
        y = x.set_index(["fold", "system_id"]).y_true.reindex(base.index)
        if not (y - base).abs().max() < 1e-9:
            raise SystemExit(f"★ {name}: 시드 {s} 의 라벨이 다르다")

    out = pd.concat([x for _, x in parts], ignore_index=True)
    out["model"] = f"{name}_{tag}" if tag else name
    # 4) 행 수
    if len(out) != sum(len(x) for _, x in parts):
        raise SystemExit(f"★ {name}: 행 수가 맞지 않는다")

    dst = d / f"gnn_predictions__{name}_{tag}.parquet" if tag else \
        d / f"gnn_predictions__{name}.parquet"
    if not dry:
        out.to_parquet(dst, index=False)
    return {"변종": name, "상태": "합침" if not dry else "합칠_수_있음",
            "행": len(out), "시드": len(parts),
            "시스템": out.system_id.nunique(), "파일": dst.name}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="remote")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    seeds = [int(x) for x in a.seeds.split(",")]

    rows = []
    for rel, names in TARGETS:
        d = ROOT / rel
        if not d.exists():
            print(f"  [건너뜀] {rel} 없음")
            continue
        # 사다리는 파일 이름에 tag 가 없다 (디렉터리 이름에 들어 있다)
        tag = "" if "pdbbind_all_remote" in rel else a.tag
        for n in names:
            r = merge_one(d, n, tag, seeds, a.dry_run)
            r["위치"] = rel
            rows.append(r)
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    bad = t[t["상태"].str.startswith("없음")]
    if len(bad):
        print(f"\n★ 합치지 못한 변종 {len(bad)}개 — 위 '상태' 를 보라")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
