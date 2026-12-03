"""Phase 2 — 같은 데이터에서 네 가지 입력 표현을 비교한다.

사전 등록: `docs/08_Phase2_사전등록.md` (결과를 보기 전에 쓴 판정 기준)

| # | 이름 | 입력 | 질문 |
|---|---|---|---|
| A | `p2_static_crystal` | PDBbind 결정구조 그래프 1개 | 기준선 |
| B | `p2_md_summary` | 결정구조 그래프 + MD 요약 **노드 블록** | 기존 방식 |
| C1 | `p2_frame_f1` | MD 궤적 **1프레임** | ★ 대조: 출처만 바꿈 |
| C6 | `p2_frame_f6` | MD 궤적 **6프레임** → 같은 인코더 → 평균 | 본 가설 |

네 변종은 **같은 학습 루프·같은 인코더·같은 코호트**를 쓴다. 다른 것은 `GraphStore`
하나다. 그래서 차이가 나면 입력 표현 때문이라고 말할 수 있다.

코호트: pKd 라벨이 있고 **MD 궤적이 있는** 시스템만. A·B 도 같은 집합으로 제한한다
(제한하지 않으면 A 는 2,410개로 학습하고 C 는 587개로 학습해서 비교가 성립하지 않는다).

GPU 충돌 방지: 시작 전에 빈 VRAM 을 확인하고 모자라면 멈춘다. 변종마다 최고점을 기록한다.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sedgnn.common.io import ensure_dir, read_parquet, safe_name, write_json  # noqa: E402
from sedgnn.data.splits import load_split  # noqa: E402
from sedgnn.data.targets import build_targets  # noqa: E402
from sedgnn.models.gnn import GnnConfig  # noqa: E402
from sedgnn.training.distill import DynamicNodeStore  # noqa: E402
from sedgnn.training.gnn_trainer import (  # noqa: E402
    FrameGraphStore,
    GnnTrainConfig,
    GraphStore,
    train_static_gnn,
)

FEAT = ROOT / "artifacts/features/pdbbind_all_r3"
PROC = ROOT / "data/processed/pdbbind_all"
SPLITS = ROOT / "artifacts/splits"


def free_vram_mib() -> tuple[int, int]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout.strip().splitlines()[0]
        used, total = (int(x.strip()) for x in out.split(","))
        return total - used, total
    except Exception:
        return -1, -1


def peak_vram_mib() -> float:
    import torch

    if not torch.cuda.is_available():
        return float("nan")
    return torch.cuda.max_memory_allocated() / 1024 / 1024


def md_cohort(frame_dir: pathlib.Path, n_on_disk: int) -> list[str]:
    """프레임 그래프가 **요구 개수만큼** 있는 시스템 = 이번 코호트."""
    counts: dict[str, int] = {}
    for p in frame_dir.glob("*__f*.npz"):
        counts[p.name.split("__f")[0]] = counts.get(p.name.split("__f")[0], 0) + 1
    return sorted(k for k, v in counts.items() if v == n_on_disk)


def link_cohort_graphs(graphs: pathlib.Path, out: pathlib.Path, safe_names: set[str]) -> int:
    """코호트만 담은 그래프 디렉터리를 심볼릭 링크로 만든다.

    왜 복사하지 않는가: 8.5 GB 를 두 번 들고 있을 이유가 없고, 원본이 바뀌면 사본이
    조용히 낡는다. 왜 디렉터리를 따로 만드는가: 학습기는 "디렉터리에 있는 것 전부"를
    학습 대상으로 삼으므로, 코호트 제한을 **파일 존재**로 표현하는 것이 가장 단순하다.
    """
    out = ensure_dir(out)
    want = {n for n in safe_names if (graphs / f"{n}.npz").exists()}
    have = {f.stem for f in out.glob("*.npz")}
    # ★ 멱등으로 만든다. 옛 판본은 **무조건 지우고 다시 만들었다**. 여러 프로세스가
    #   같은 폴더에 동시에 들어오면 서로의 링크를 지워 FileNotFoundError 가 났다
    #   (병렬 실행에서 phase2 4건·phase3 11건이 이 때문에 죽었다).
    #   이미 맞으면 손대지 않는다 — 그러면 동시 호출이 서로를 깨뜨리지 않는다.
    if have == want:
        return len(want)
    for stale in out.glob("*.npz"):
        if stale.stem not in want:
            stale.unlink()
    n = 0
    for name in sorted(want):
        dst = out / f"{name}.npz"
        if not dst.exists():
            try:
                dst.symlink_to(graphs / f"{name}.npz")
            except FileExistsError:
                pass          # 다른 프로세스가 방금 만들었다 — 문제 없다
        n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--frames", type=int, default=6, help="디스크에 있는 프레임 수")
    ap.add_argument("--batch-size", type=int, default=2, help="**복합체** 개수 (프레임만큼 곱해진다)")
    ap.add_argument("--max-nodes", type=int, default=8000)
    ap.add_argument("--accum-steps", type=int, default=1,
                    help="기울기 누적. 유효 배치 = batch-size × accum-steps. "
                         "2026-12-01 진단: 유효 배치 4 → 32 로 과적합 오차 17.6배 감소")
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--limit-systems", type=int, default=0, help="파일럿: 코호트 상한")
    ap.add_argument("--variants", default="A,B,C1,C6")
    ap.add_argument("--out", default="artifacts/audit/20261130_phase2")
    ap.add_argument("--tag", default="")
    ap.add_argument("--cohort-dir", default="graphs_p2cohort",
                    help="코호트 링크 폴더 이름. 병렬 실행에서는 작업마다 다르게 줘라")
    ap.add_argument("--min-free-vram", type=int, default=5000,
                    help="이만큼(MiB) 안 비어 있으면 시작하지 않는다 (GPU 충돌 방지)")
    args = ap.parse_args(argv)

    free, total = free_vram_mib()
    print(f"GPU 빈 VRAM {free}/{total} MiB (요구 {args.min_free_vram})")
    if free >= 0 and free < args.min_free_vram:
        raise SystemExit(
            f"★ 빈 VRAM 이 {free} MiB 뿐이다. 다른 작업이 GPU 를 쓰고 있다 — "
            "끝나기를 기다리거나 --min-free-vram 을 낮춰서 다시 실행할 것"
        )

    out_dir = ensure_dir(ROOT / args.out)
    frame_dir = FEAT / "frame_graphs"
    cohort_names = md_cohort(frame_dir, args.frames)
    if args.limit_systems:
        cohort_names = cohort_names[: args.limit_systems]
    print(f"MD 코호트(프레임 {args.frames}개 보유): {len(cohort_names):,} 시스템")

    features = read_parquet(FEAT / "features.parquet").set_index("system_id")
    split = load_split(SPLITS / "pdbbind_all__cold_protein.json")
    affinity = read_parquet(PROC / "affinity.parquet")
    targets = build_targets(affinity, endpoint="pKd", max_dispersion=1.0, include_censored=False)

    COHORT = FEAT / args.cohort_dir
    cohort_dir = link_cohort_graphs(FEAT / "graphs", COHORT, set(cohort_names))
    print(f"코호트 결정구조 그래프 링크: {cohort_dir:,}개")

    seeds = tuple(int(x) for x in args.seeds.split(","))
    base = dict(
        batch_size=args.batch_size, max_nodes_per_batch=args.max_nodes, epochs=args.epochs,
        patience=args.patience, accum_steps=args.accum_steps,
        seeds=seeds, prefer_cuda=True, mixed_precision=True,
        model=GnnConfig(hidden=128, n_layers=4, dropout=0.1, endpoints=("pKd",), pool="mean"),
    )
    tag = f"_{args.tag}" if args.tag else ""
    plan = {
        "A": ("p2_static_crystal" + tag, 0,
              lambda: GraphStore(COHORT)),
        "B": ("p2_md_summary" + tag, 0,
              lambda: DynamicNodeStore(COHORT, FEAT / "dynamic_nodes")),
        "C1": ("p2_frame_f1" + tag, 1,
               lambda: FrameGraphStore(frame_dir, n_frames=1, n_frames_on_disk=args.frames)),
        "C6": ("p2_frame_f6" + tag, args.frames,
               lambda: FrameGraphStore(frame_dir, n_frames=args.frames, n_frames_on_disk=args.frames)),
    }

    rows = []
    for key in [k.strip() for k in args.variants.split(",") if k.strip()]:
        name, n_frames, make_store = plan[key]
        store = make_store()
        if args.limit_systems:
            # 코호트를 줄일 때 프레임 저장소도 같이 줄인다 (A·B 는 링크로 이미 줄었다)
            keep = set(cohort_names)
            store_available = store.available
            store.available = lambda ids, _f=store_available, _k=keep: [  # type: ignore[assignment]
                s for s in _f(ids) if safe_name(str(s)) in _k
            ]
        cfg = GnnTrainConfig(**base, frames_per_system=n_frames)
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        print(f"\n=== {key} · {name} · frames={n_frames or 1} · seeds={seeds} ===", flush=True)
        summary = train_static_gnn(
            features, targets, split,
            graph_dir=frame_dir if n_frames else COHORT,
            out_dir=out_dir, cfg=cfg, global_columns=(), model_name=name,
            is_synthetic=False, store=store,
        )
        rows.append({
            "variant": key, "model": name, "frames": n_frames or 1,
            "n_train": summary["fold_sizes"]["train"], "n_val": summary["fold_sizes"]["val"],
            "n_test": summary["fold_sizes"]["test"],
            "n_external": summary["fold_sizes"]["external_test"],
            "n_parameters": summary["n_parameters"],
            "seconds": round(time.time() - t0, 1),
            "peak_vram_mib": round(peak_vram_mib(), 1),
            "device": summary["device"],
        })
        print(json.dumps(rows[-1], ensure_ascii=False))

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / f"run_table{tag}.csv", index=False)
    write_json({
        "cohort_systems": len(cohort_names), "seeds": list(seeds), "epochs": args.epochs,
        "frames_on_disk": args.frames, "batch_size_complexes": args.batch_size,
        "accum_steps": args.accum_steps,
        "effective_batch_complexes": args.batch_size * args.accum_steps,
        "patience": args.patience, "max_nodes_per_batch": args.max_nodes,
        "free_vram_before_mib": free, "total_vram_mib": total,
        "runs": rows,
    }, out_dir / f"run_summary{tag}.json")
    print("\n" + table.to_string(index=False))
    print(f"\n저장: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
