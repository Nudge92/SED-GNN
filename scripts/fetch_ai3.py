"""AI3 (AWS Open Data, s3://ai3data) 내려받기 — 공개 버킷이라 HTTPS 로 충분하다.

받는 것은 세 종류로 나뉘고, 비용이 세 자리수 다르다.

    energy   version1/BFE_data/average_energy.csv       0.7 MB  복제본 평균 성분
             version2/BFE_data/model{0..4}/{5개}.csv     125 MB  ★ 프레임 0~39 성분 시계열
    v1       version1/<pdbid>.tar.gz                    10.4 GiB  초기 용매화 구조 1프레임
    v2       version2/<pdbid>.tar.gz                   1213 GiB  궤적 (복합체당 ~78 MiB)

★ 에너지 성분이 평균뿐이라는 프로젝트 페이지 설명은 틀렸다. 버킷에는 성분별·복제본별
  CSV 가 따로 있고, 그래서 AGENTS.md 6.3 의 "프레임 정렬된 성분 시계열"이 가능하다.
  단 **프레임 j 열이 궤적의 어느 프레임인지는 아직 증거가 없다.** 확인 전에는
  frame_uid 로 묶지 않는다(잘못된 MD-에너지 매핑 방지).

라이선스: AI3 License v1.0 (Apache 2.0 계열). 재배포 허용, 저작권·귀속 고지 유지 필요,
인용 의무 있음. data/raw/ai3/NOTICE.md 참조.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://ai3data.s3.amazonaws.com/"
COMPONENTS = ("BFE", "EEL", "ENPOLAR", "EPB", "VDWAALS")
MODELS = tuple(f"model{i}" for i in range(5))


def fetch(key: str, dest: Path, expect: int | None = None, retries: int = 4) -> tuple[str, int, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expect is None or dest.stat().st_size == expect):
        return key, dest.stat().st_size, "skip"
    for attempt in range(retries):
        try:
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(BASE + key, timeout=300) as r, tmp.open("wb") as fh:
                while chunk := r.read(1 << 20):
                    fh.write(chunk)
            size = tmp.stat().st_size
            if expect is not None and size != expect:
                tmp.unlink(missing_ok=True)
                raise OSError(f"size {size} != expected {expect}")
            tmp.replace(dest)
            return key, size, "ok"
        except Exception as exc:
            if attempt == retries - 1:
                return key, 0, f"fail:{type(exc).__name__}:{exc}"
            time.sleep(2 ** attempt)
    return key, 0, "fail"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["energy", "v1", "v2"])
    ap.add_argument("--out", default="data/raw/ai3")
    ap.add_argument("--ids", help="JSON list of pdb ids (v1/v2 only). 없으면 전체")
    ap.add_argument("--sizes", help="JSON {key: size} from the bucket listing, for verification")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    sizes = json.loads(Path(args.sizes).read_text()) if args.sizes else {}

    if args.what == "energy":
        keys = ["version1/BFE_data/average_energy.csv"]
        keys += [f"version2/BFE_data/{m}/{c}.csv" for m in MODELS for c in COMPONENTS]
    else:
        prefix = "version1" if args.what == "v1" else "version2"
        ids = json.loads(Path(args.ids).read_text()) if args.ids else None
        if ids is None:
            ids = sorted(
                k.split("/")[1][:-7] for k in sizes if k.startswith(prefix + "/") and k.endswith(".tar.gz")
            )
        keys = [f"{prefix}/{i}.tar.gz" for i in ids]
    if args.limit:
        keys = keys[: args.limit]

    planned = sum(sizes.get(k, 0) for k in keys)
    print(f"{args.what}: 객체 {len(keys):,}개, 예상 {planned/2**30:.2f} GiB -> {out}", flush=True)
    if args.dry_run:
        return 0

    t0 = time.time()
    done = {"ok": 0, "skip": 0, "fail": 0}
    got = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(fetch, k, out / k.split("/", 1)[1], sizes.get(k) or None) for k in keys
        ]
        for n, fut in enumerate(futs, 1):
            key, size, status = fut.result()
            done["ok" if status == "ok" else ("skip" if status == "skip" else "fail")] += 1
            got += size if status == "ok" else 0
            if status.startswith("fail"):
                print(f"  FAIL {key}: {status}", file=sys.stderr, flush=True)
            if n % 200 == 0 or n == len(futs):
                el = time.time() - t0
                print(f"  {n:,}/{len(futs):,}  받음 {got/2**30:.2f} GiB  "
                      f"{got/2**20/max(el,1e-9):.1f} MiB/s  경과 {el/60:.1f}분", flush=True)

    manifest = out / f"download_manifest_{args.what}.json"
    manifest.write_text(json.dumps({
        "what": args.what, "n_keys": len(keys), "counts": done,
        "bytes_downloaded": got, "seconds": time.time() - t0,
        "source": "s3://ai3data (https://registry.opendata.aws/ai3/)",
        "accessed": time.strftime("%Y-%m-%d"),
        "license": "AI3 License v1.0 — data/raw/ai3/NOTICE.md",
    }, indent=2))
    print(f"완료: {done}  ·  {got/2**30:.2f} GiB  ·  {(time.time()-t0)/60:.1f}분")
    return 1 if done["fail"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
