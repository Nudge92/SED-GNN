"""AI3 V2 궤적에서 **복제본 하나만** 골라 받는다 (HTTP Range + gzip 저장).

왜 이렇게 받나.
- `version2/<pdbid>.tar.gz` 는 이름만 tar.gz 이고 **압축되지 않은 tar** 다. 그래서 멤버
  하나의 바이트 범위만 요청할 수 있다. 복제본 5개 중 1개 = 전송량 1/5.
- 받은 PDB 는 gzip -6 으로 5.5배 줄여 저장한다. 전송 48.9 GiB -> 디스크 7.6 GiB.
- 대상은 분할에서 **실제로 쓰이는 시스템**만이다. AI3 보유 7,278개 중 4,165개는 CASF
  군집 예약으로 폐기되므로 받아도 한 번도 안 쓰인다.

무엇을 잃는가 (정직하게)
- 구조 쪽 **복제본 간 분산을 못 낸다**(복제본 1개뿐). 에너지는 5개 다 갖고 있으므로
  에너지의 복제본 간 분산은 그대로 쓸 수 있다. 이 비대칭을 피처 메타에 기록해야 한다.

검증
- 멤버 크기와 실제 수신 바이트가 같아야 하고, MODEL 블록이 40개여야 하고, END 로
  끝나야 한다. 하나라도 어긋나면 저장하지 않고 실패로 기록한다.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://ai3data.s3.amazonaws.com/version2/"
REPLICA = 0
EXPECTED_MODELS = 40


def _range(url: str, a: int, b: int, retries: int = 4) -> bytes:
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=600) as r:
                return r.read()
        except Exception as exc:
            last = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f"range {a}-{b} failed: {last}")


def member_offset(url: str, suffix: str, max_members: int = 12) -> tuple[int, int]:
    """(offset, size) of the member whose name ends with ``suffix``."""
    off = 0
    for _ in range(max_members):
        hdr = _range(url, off, off + 511)
        if len(hdr) < 512 or hdr[:1] == b"\x00":
            break
        name = hdr[0:100].rstrip(b"\x00").decode(errors="replace")
        size = int(hdr[124:136].rstrip(b"\x00 ").decode() or "0", 8)
        if name.endswith(suffix):
            return off + 512, size
        off += 512 + (size + 511) // 512 * 512
    raise KeyError(f"{suffix} not found in {url}")


def fetch_one(pdb: str, out_dir: Path, replica: int) -> dict:
    dest = out_dir / f"{pdb}_model{replica}.pdb.gz"
    if dest.exists() and dest.stat().st_size > 10_000:
        return {"pdb_id": pdb, "status": "skip", "gz_bytes": dest.stat().st_size}
    url = f"{BASE}{pdb}.tar.gz"
    try:
        off, size = member_offset(url, f"_{replica}.pdb")
        raw = _range(url, off, off + size - 1)
        if len(raw) != size:
            raise ValueError(f"short read {len(raw)} != {size}")
        n_models = raw.count(b"\nMODEL ") + (1 if raw.startswith(b"MODEL ") else 0)
        if n_models != EXPECTED_MODELS:
            raise ValueError(f"{n_models} MODEL blocks, expected {EXPECTED_MODELS}")
        if b"END" not in raw[-16:]:
            raise ValueError("file does not end with END")
        tmp = dest.with_suffix(dest.suffix + ".part")
        with gzip.open(tmp, "wb", compresslevel=6) as fh:
            fh.write(raw)
        tmp.replace(dest)
        return {
            "pdb_id": pdb, "status": "ok", "raw_bytes": size,
            "gz_bytes": dest.stat().st_size, "n_models": n_models,
        }
    except Exception as exc:
        return {"pdb_id": pdb, "status": f"fail:{type(exc).__name__}", "detail": str(exc)[:200]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="data/raw/v2_download_list.json")
    ap.add_argument("--out", default="data/raw/ai3_v2_traj")
    ap.add_argument("--replica", type=int, default=REPLICA)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    pdbs = json.loads((ROOT / args.ids).read_text())
    if args.limit:
        pdbs = pdbs[: args.limit]
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    print(f"복합체 {len(pdbs):,}개 · 복제본 {args.replica} 만 · 워커 {args.workers}", flush=True)

    t0 = time.time()
    rows, raw_total, gz_total = [], 0, 0
    counts = {"ok": 0, "skip": 0, "fail": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n, r in enumerate(pool.map(lambda p: fetch_one(p, out, args.replica), pdbs), 1):
            rows.append(r)
            key = r["status"] if r["status"] in ("ok", "skip") else "fail"
            counts[key] += 1
            raw_total += r.get("raw_bytes", 0)
            gz_total += r.get("gz_bytes", 0)
            if key == "fail" and counts["fail"] <= 5:
                print(f"  FAIL {r['pdb_id']}: {r.get('detail')}", flush=True)
            if n % 100 == 0 or n == len(pdbs):
                el = time.time() - t0
                rate = raw_total / 2**20 / max(el, 1e-9)
                eta = (len(pdbs) - n) / max(n / el, 1e-9) / 60
                print(f"  {n:,}/{len(pdbs):,}  전송 {raw_total/2**30:.1f} GiB  "
                      f"저장 {gz_total/2**30:.2f} GiB  {rate:.1f} MiB/s  "
                      f"경과 {el/60:.0f}분 남은 {eta:.0f}분  실패 {counts['fail']}", flush=True)

    manifest = {
        "source": "s3://ai3data version2/<pdbid>.tar.gz (uncompressed tar, HTTP Range)",
        "replica_downloaded": args.replica,
        "n_requested": len(pdbs), "counts": counts,
        "raw_bytes": raw_total, "gz_bytes": gz_total,
        "seconds": time.time() - t0,
        "limitation": (
            "복제본 1개만 받았으므로 구조 피처의 복제본 간 분산은 낼 수 없다. "
            "에너지는 5개 복제본을 모두 보유한다."
            if args.replica == 0 else
            f"복제본 model{args.replica} 분. 보유 복제본 전체는 같은 폴더의 "
            "download_manifest_model*.json 을 모두 보아야 알 수 있다."
        ),
        "frame_alignment_evidence": "artifacts/reports/ai3_frame_alignment_pilot.json",
        "rows": rows,
    }
    # ★ 복제본마다 따로 쓴다. 한 파일에 쓰면 앞 회차 장부가 지워진다(2026-11-30).
    (out / f"download_manifest_model{args.replica}.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"\n완료 {counts} · 전송 {raw_total/2**30:.1f} GiB · 저장 {gz_total/2**30:.2f} GiB "
          f"· {(time.time()-t0)/60:.0f}분")
    return 1 if counts["fail"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
