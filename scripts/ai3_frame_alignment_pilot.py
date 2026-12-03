"""C-pilot — AI3 에너지 CSV 의 열·파일이 궤적의 어느 프레임·복제본인지 **검증**한다.

지금까지 우리는 CSV 열 `0..39` 와 `model0..4` 가 궤적의 무엇인지 몰라서 frame 단위
결합을 금지해 왔다. 궤적을 보면 단서가 있다:

    version2/<pdbid>.tar.gz  (실제로는 압축 안 된 tar)
        20222.<pdbid>/expli_2wat_{0..4}.pdb   각 ~13 MiB, 각 40 MODEL (번호 21~60)

자연스러운 추측은 `expli_2wat_k` ↔ `modelk`, `MODEL 21+j` ↔ 열 `j` 다.
**추측을 쓰지 않고 측정한다.**

방법. 프레임마다 구조량(리간드–단백질 중원자 접촉 수)을 세고, 같은 복합체의 에너지
성분과 비교한다. vdW 에너지는 접촉이 많을수록 음수가 커지므로 둘은 강하게 음의 상관을
가져야 한다 — **올바르게 정렬됐을 때만.**

검정 두 가지:
  (1) 복제본 대응: 구조 파일 5개 × 에너지 model 5개 = 5x5 상관 행렬.
      대각선이 이기면 `expli_2wat_k ↔ modelk` 가 증거를 얻는다.
  (2) 프레임 정렬: 프레임을 -3..+3 칸 밀면서 상관을 본다. 지연 0 에서 최대여야 한다.

둘 다 통과하지 못하면 지금의 "묶지 않는다" 결정을 유지한다. 이 스크립트는 그 결정을
뒤집을 **권한이 없고**, 증거만 만든다.

    python scripts/ai3_frame_alignment_pilot.py --n 30
"""

from __future__ import annotations

import argparse
import io
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://ai3data.s3.amazonaws.com/version2/"
CONTACT_CUTOFF = 4.5
LAGS = range(-3, 4)


# ------------------------------------------------------------------ download
def _range(url: str, a: int, b: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def tar_members(url: str, max_members: int = 12) -> list[tuple[str, int, int]]:
    """(name, size, offset) by reading only the 512-byte tar headers."""
    off, out = 0, []
    for _ in range(max_members):
        hdr = _range(url, off, off + 511)
        if len(hdr) < 512 or hdr[:1] == b"\x00":
            break
        name = hdr[0:100].rstrip(b"\x00").decode(errors="replace")
        size = int(hdr[124:136].rstrip(b"\x00 ").decode() or "0", 8)
        if name:
            out.append((name, size, off + 512))
        off += 512 + (size + 511) // 512 * 512
    return [m for m in out if m[0].endswith(".pdb")]


# -------------------------------------------------------------------- parse
def parse_models(raw: bytes) -> tuple[list[int], list[np.ndarray], list[np.ndarray]]:
    """MODEL 번호, 단백질 중원자 좌표, 리간드(LIG) 중원자 좌표."""
    numbers: list[int] = []
    prot: list[np.ndarray] = []
    lig: list[np.ndarray] = []
    p_cur: list[tuple[float, float, float]] = []
    l_cur: list[tuple[float, float, float]] = []
    for line in io.BytesIO(raw):
        if line.startswith(b"MODEL"):
            numbers.append(int(line[5:].strip() or 0))
            p_cur, l_cur = [], []
        elif line.startswith(b"ENDMDL"):
            prot.append(np.asarray(p_cur, dtype=np.float32).reshape(-1, 3))
            lig.append(np.asarray(l_cur, dtype=np.float32).reshape(-1, 3))
        elif line.startswith((b"ATOM", b"HETATM")):
            # 원소는 77~78열. 수소와 물은 버린다.
            elem = line[76:78].strip().decode(errors="replace").upper()
            if elem == "H":
                continue
            resn = line[17:20].decode(errors="replace").strip()
            if resn == "WAT":
                continue
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            (l_cur if resn == "LIG" else p_cur).append(xyz)
    return numbers, prot, lig


def contacts_per_frame(prot: list[np.ndarray], lig: list[np.ndarray]) -> np.ndarray:
    out = np.zeros(len(prot), dtype=float)
    for i, (p, l) in enumerate(zip(prot, lig)):
        if p.size == 0 or l.size == 0:
            out[i] = np.nan
            continue
        # 포켓만 남겨 거리행렬을 줄인다
        centre = l.mean(axis=0)
        near = p[np.linalg.norm(p - centre, axis=1) < 25.0]
        if near.size == 0:
            out[i] = np.nan
            continue
        d = np.linalg.norm(near[:, None, :] - l[None, :, :], axis=-1)
        out[i] = float((d < CONTACT_CUTOFF).sum())
    return out


# --------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30, help="검증에 쓸 복합체 수")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--component", default="VDWAALS", help="구조량과 비교할 에너지 성분")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    csvdir = ROOT / "data/raw/ai3/BFE_data"
    energy = {
        m: pd.read_csv(csvdir / f"model{m}" / f"{args.component}.csv").assign(
            pdb_id=lambda d: d["Pdbid"].astype(str).str.lower()
        ).set_index("pdb_id")
        for m in range(5)
    }
    frame_cols = [c for c in energy[0].columns if str(c).isdigit()]

    overlap = json.loads((ROOT / "data/raw/v1_overlap.json").read_text()) if (
        ROOT / "data/raw/v1_overlap.json"
    ).exists() else sorted(energy[0].index)
    rng = np.random.default_rng(20261129)
    pdbs = sorted(np.asarray(overlap, dtype=object)[rng.permutation(len(overlap))[: args.n]].tolist())
    print(f"복합체 {len(pdbs)}개로 검증 (복제본 5개 전부, 복합체당 약 65 MiB)")

    def one(pdb: str):
        url = BASE + f"{pdb}.tar.gz"
        try:
            members = tar_members(url)
            per_file: dict[int, np.ndarray] = {}
            model_numbers = None
            for name, size, off in members:
                k = int(name.rsplit("_", 1)[1].split(".")[0])
                raw = _range(url, off, off + size - 1)
                nums, prot, lig = parse_models(raw)
                per_file[k] = contacts_per_frame(prot, lig)
                model_numbers = nums
            return pdb, per_file, model_numbers, None
        except Exception as exc:
            return pdb, None, None, f"{type(exc).__name__}: {exc}"

    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n, res in enumerate(pool.map(one, pdbs), 1):
            results.append(res)
            if n % 5 == 0 or n == len(pdbs):
                print(f"  {n}/{len(pdbs)}  경과 {time.time()-t0:.0f}초", flush=True)

    ok = [r for r in results if r[1]]
    failed = [(r[0], r[3]) for r in results if not r[1]]
    print(f"\n성공 {len(ok)} / 실패 {len(failed)}")
    if failed:
        print("  실패 예:", failed[:3])
    if not ok:
        return 2

    # ---- (1) 복제본 대응: 5x5 상관 행렬 ----
    mat = np.full((5, 5), np.nan)
    pairs: dict[tuple[int, int], list[float]] = {(a, b): [] for a in range(5) for b in range(5)}
    for pdb, per_file, _nums, _ in ok:
        for a in range(5):
            c = per_file.get(a)
            if c is None or not np.isfinite(c).all():
                continue
            for b in range(5):
                if pdb not in energy[b].index:
                    continue
                e = energy[b].loc[pdb, frame_cols].to_numpy(dtype=float)
                if len(e) != len(c) or np.std(c) == 0:
                    continue
                pairs[(a, b)].append(float(stats.pearsonr(c, e).statistic))
    for a in range(5):
        for b in range(5):
            v = [x for x in pairs[(a, b)] if np.isfinite(x)]
            mat[a, b] = float(np.mean(v)) if v else np.nan

    print(f"\n=== (1) 복제본 대응 — 프레임별 접촉수 vs {args.component}, 복합체 평균 Pearson")
    print("        " + "".join(f"  model{b}" for b in range(5)))
    for a in range(5):
        row = "".join(f"  {mat[a,b]:+6.3f}" for b in range(5))
        print(f"  file_{a}{row}")
    diag = np.nanmean(np.diag(mat))
    offd = np.nanmean(mat[~np.eye(5, dtype=bool)])
    print(f"  대각 평균 {diag:+.3f} · 비대각 평균 {offd:+.3f} · 차이 {abs(diag-offd):.3f}")
    replica_ok = bool(np.isfinite(diag) and np.isfinite(offd) and abs(diag) > abs(offd) + 0.10)
    print(f"  -> expli_2wat_k ↔ modelk {'증거 있음' if replica_ok else '증거 불충분'}")

    # ---- (2) 프레임 지연 ----
    print("\n=== (2) 프레임 정렬 — 지연별 평균 Pearson (대각 쌍만)")
    lag_scores: dict[int, list[float]] = {l: [] for l in LAGS}
    for pdb, per_file, _n, _ in ok:
        for k in range(5):
            c = per_file.get(k)
            if c is None or not np.isfinite(c).all() or pdb not in energy[k].index:
                continue
            e = energy[k].loc[pdb, frame_cols].to_numpy(dtype=float)
            for lag in LAGS:
                cc, ee = (c[lag:], e[: len(e) - lag]) if lag > 0 else (
                    (c[: len(c) + lag], e[-lag:]) if lag < 0 else (c, e)
                )
                if len(cc) < 10 or np.std(cc) == 0 or np.std(ee) == 0:
                    continue
                lag_scores[lag].append(float(stats.pearsonr(cc, ee).statistic))
    means = {l: float(np.mean(v)) if v else np.nan for l, v in lag_scores.items()}
    for l in LAGS:
        bar = "#" * int(abs(means[l]) * 40) if np.isfinite(means[l]) else ""
        print(f"  지연 {l:+d}: {means[l]:+.3f}  {bar}")
    best = min(means, key=lambda l: means[l] if np.isfinite(means[l]) else 0.0)
    frame_ok = best == 0 and abs(means[0]) > 0.2
    print(f"  최강 지연 = {best:+d}  -> 프레임 정렬 {'증거 있음' if frame_ok else '증거 불충분'}")

    out = {
        "what": "AI3 에너지 CSV 의 열/파일이 궤적의 어느 프레임/복제본인지 검증",
        "component": args.component,
        "contact_cutoff_angstrom": CONTACT_CUTOFF,
        "n_requested": args.n,
        "n_ok": len(ok),
        "n_failed": len(failed),
        "model_numbers_seen": sorted({n for _p, _f, nums, _ in ok for n in (nums or [])})[:5],
        "replica_matrix_mean_pearson": mat.tolist(),
        "replica_diag_mean": diag,
        "replica_offdiag_mean": offd,
        "replica_mapping_supported": replica_ok,
        "lag_mean_pearson": {str(k): v for k, v in means.items()},
        "best_lag": int(best),
        "frame_alignment_supported": bool(frame_ok),
        "verdict": (
            "frame 단위 결합을 허용할 증거가 있다" if (replica_ok and frame_ok)
            else "증거 불충분 — level='replica' 유지"
        ),
        "seconds": time.time() - t0,
    }
    dest = Path(args.out) if args.out else ROOT / "artifacts/reports/ai3_frame_alignment_pilot.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n판정: {out['verdict']}\nwrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
