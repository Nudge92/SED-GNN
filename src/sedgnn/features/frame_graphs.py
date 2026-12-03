"""Frame-based graphs: one graph per MD frame, built from the AI3 topology.

What this is for
----------------
`dynamic_graph.py` builds **one** graph per complex and puts frame-averaged pair
statistics on its edges. The spec (AGENTS §7C) also asks for the other option --
a *frame encoder with mean pooling* -- and says so explicitly in that module's
docstring: "A frame encoder with pooling remains the comparison the spec asks
for, and is not implemented here." This module is that missing half.

Two decisions, and why
----------------------
1. **Everything comes from the AI3 trajectory's own topology.** The frames of
   one complex share one atom ordering, so a node means the same atom in every
   frame *by construction*. We do not join atom indices to the PDBbind
   structure, because that join is known to be wrong: the two sources agree on
   atom order for only 24 of 2,535 systems (0.9%)
   -- `DATA_ANALYSIS.md` §5.1. Staying inside one source removes the join.

   The cost is honest and must be stated: a frame graph is therefore **not**
   directly comparable to the crystal-structure graph in
   `artifacts/features/*/graphs/` (different atom set -- AI3 keeps hydrogens --
   and different node count). That is why the comparison in Phase 2 includes a
   **one-frame** frame-graph model: it isolates "more frames" from
   "different structure source".

2. **The pocket is re-selected in every frame.** `static.build_graph` picks
   pocket residues from the coordinates it is given, so a residue that drifts
   out of the pocket is absent from that frame's graph. That is the faithful
   reading of "extract the interface per frame", and it means the node count
   varies between frames. The variation is measured and written into the report
   rather than assumed away.

A silent failure this module guards against
-------------------------------------------
If every frame produced the *same* graph, mean pooling over frames would be an
expensive no-op and the comparison would look like "frames do not help" when in
fact frames were never used. `build_system_frame_graphs` therefore records
whether the frames actually differ, and the builder refuses a system whose
frames are all identical.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from ..common.io import ensure_dir, safe_name, write_npz
from ..data.ai3_traj import Ai3TrajectoryReader, build_topology
from . import static as static_mod


@dataclass
class FrameGraphConfig:
    #: frames per complex. The spec says "start with 4-8 per complex".
    n_frames: int = 6
    #: which replica to read. One replica is enough for a frame encoder; the
    #: between-replica spread is a separate question answered by the tabular
    #: `md_*__between_replica_std` columns.
    replica: str = "model0"
    spatial_cutoff: float = 6.0
    max_neighbors: int = 24
    rbf_centers: int = 16
    pocket_cutoff: float = 8.0


def select_frame_indices(n_available: int, k: int) -> list[int]:
    """Evenly spaced frame indices including both ends, deterministic.

    Deterministic on purpose: a random draw would make two runs of the same
    configuration differ for a reason that has nothing to do with the model.
    """
    if k <= 0:
        raise ValueError(f"n_frames must be positive, got {k}")
    if n_available <= 0:
        raise ValueError("trajectory has no frames")
    if k > n_available:
        raise ValueError(f"asked for {k} frames but the trajectory has {n_available}")
    if k == 1:
        return [0]
    idx = [int(round(i * (n_available - 1) / (k - 1))) for i in range(k)]
    out = sorted(set(idx))
    if len(out) != k:  # pragma: no cover - only possible if k > n_available
        raise ValueError(f"frame selection collided: {idx}")
    return out


def build_system_frame_graphs(
    traj_path: str | Path, cfg: FrameGraphConfig | None = None
) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
    """Build one graph per selected frame. Returns (graphs, report)."""
    cfg = cfg or FrameGraphConfig()
    topo, _atoms, order = build_topology(traj_path)
    reader = Ai3TrajectoryReader(traj_path, order)
    coords = {i: xyz for i, xyz, _box, _t in reader.iter_frames()}
    if not coords:
        raise ValueError(f"{traj_path}: no frames read")
    picked = select_frame_indices(len(coords), cfg.n_frames)

    graphs: list[dict[str, np.ndarray]] = []
    n_nodes, n_edges = [], []
    for i in picked:
        frame_topo = dataclasses.replace(topo, reference_coords=coords[i])
        g = static_mod.build_graph(
            frame_topo,
            spatial_cutoff=cfg.spatial_cutoff,
            max_neighbors=cfg.max_neighbors,
            rbf_centers=cfg.rbf_centers,
            pocket_cutoff=cfg.pocket_cutoff,
        )
        graphs.append(
            {
                "node_features": g.node_features,
                "node_role": g.node_role,
                "node_atom_index": g.node_atom_index,
                "node_mask": g.node_mask,
                "edge_index": g.edge_index,
                "edge_features": g.edge_features,
                "edge_is_covalent": g.edge_is_covalent,
                "edge_is_interface": g.edge_is_interface,
            }
        )
        n_nodes.append(int(g.node_features.shape[0]))
        n_edges.append(int(g.edge_index.shape[1]))

    # ★ 프레임이 전부 같으면 평균 풀링은 비싼 무작업이다. 그 상태로 "프레임은
    #   도움이 안 된다"고 결론내면 **쓰지도 않은 것을 평가한** 것이 된다.
    identical = len(set(n_edges)) == 1 and all(
        np.array_equal(graphs[0]["edge_index"], g["edge_index"])
        and np.allclose(graphs[0]["edge_features"], g["edge_features"])
        for g in graphs[1:]
    )
    report = {
        "n_frames_available": len(coords),
        "frame_indices": picked,
        "n_nodes_per_frame": n_nodes,
        "n_edges_per_frame": n_edges,
        "node_count_varies": bool(len(set(n_nodes)) > 1),
        "edge_count_varies": bool(len(set(n_edges)) > 1),
        "frames_identical": bool(identical and len(graphs) > 1),
    }
    if report["frames_identical"]:
        raise ValueError(
            f"{traj_path}: 선택한 프레임 {len(graphs)}개의 그래프가 전부 동일하다 — "
            "프레임을 읽지 못했거나 같은 프레임을 반복해서 뽑았다"
        )
    return graphs, report


def frame_path(out_dir: str | Path, system_id: str, frame_index: int) -> Path:
    return Path(out_dir) / f"{safe_name(system_id)}__f{frame_index:03d}.npz"


def write_system_frame_graphs(
    out_dir: str | Path, system_id: str, graphs: Sequence[dict[str, np.ndarray]],
    frame_indices: Sequence[int],
) -> list[Path]:
    out = ensure_dir(out_dir)
    paths = []
    for g, i in zip(graphs, frame_indices):
        p = frame_path(out, system_id, i)
        write_npz(p, **g)
        paths.append(p)
    return paths


def check_cache_names(system_ids: Iterable[str]) -> None:
    """safe_name 은 단사가 아니다 — 충돌하면 한 시스템의 프레임이 남의 것을 덮는다.

    `features/pipeline.py` 와 같은 가드다. 같은 이유로 여기에도 둔다.
    """
    names = [safe_name(str(s)) for s in system_ids]
    if len(set(names)) != len(names):
        import collections

        dup = [n for n, c in collections.Counter(names).items() if c > 1]
        raise ValueError(
            f"프레임 그래프 파일명이 충돌한다({len(dup)}건, 예: {dup[:3]}). "
            "system_id 가 다른데 safe_name 이 같으면 캐시가 서로를 덮어쓴다"
        )
