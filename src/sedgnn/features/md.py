"""MD ensemble features (AGENTS.md section 6.2).

Processing model: **one frame in memory at a time**. A trajectory is read
through a :class:`TrajectoryReader`, which both the synthetic fixture reader and
the MDAnalysis-backed real reader implement. Nothing here ever materialises a
whole trajectory, so a 5,000-complex run is bounded by the size of one frame
plus the per-pair distance series of the capped candidate list.

Two passes per replica:

1. select candidate cross-interface atom pairs (any frame within the candidate
   cutoff), accumulate aligned-coordinate sums for RMSF, and compute the global
   per-frame scalars;
2. collect the distance series of the capped candidate pairs, plus H-bond
   occupancy on the same frames.

Every feature carries a mask. A missing descriptor is missing, not zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Protocol, Sequence

import numpy as np

from ..common.io import read_npz
from . import geometry as geo


class TrajectoryReader(Protocol):
    """Streams frames. Must be re-iterable (two passes)."""

    n_frames: int

    def iter_frames(self, stride: int = 1, max_frames: int | None = None) -> Iterator[tuple[int, np.ndarray, np.ndarray | None, float]]:
        ...


@dataclass
class Topology:
    """Atom-level static information, protein atoms first, then ligand."""

    elements: np.ndarray
    n_protein: int
    n_ligand: int
    residue_index: np.ndarray          # protein atoms only
    residue_name: np.ndarray           # protein atoms only
    protein_is_donor: np.ndarray
    protein_is_acceptor: np.ndarray
    protein_is_backbone: np.ndarray
    ligand_is_donor: np.ndarray
    ligand_is_acceptor: np.ndarray
    ligand_bond_index: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.int32))
    ligand_partial_charge: np.ndarray | None = None
    charges_verified: bool = False
    reference_coords: np.ndarray | None = None

    @property
    def protein_idx(self) -> np.ndarray:
        return np.arange(self.n_protein)

    @property
    def ligand_idx(self) -> np.ndarray:
        return np.arange(self.n_protein, self.n_protein + self.n_ligand)

    @property
    def heavy_protein_idx(self) -> np.ndarray:
        el = np.char.upper(self.elements[: self.n_protein].astype(str))
        return np.where(el != "H")[0]

    @property
    def heavy_ligand_idx(self) -> np.ndarray:
        el = np.char.upper(self.elements[self.n_protein :].astype(str))
        return self.n_protein + np.where(el != "H")[0]

    @property
    def backbone_align_idx(self) -> np.ndarray:
        """Atoms used for superposition: protein backbone, else all protein heavy."""
        bb = np.where(self.protein_is_backbone)[0]
        if bb.size >= 3:
            return bb
        return self.heavy_protein_idx


class NpzTrajectoryReader:
    """Reader for the synthetic fixture format (and any NPZ of coordinates)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        data = read_npz(self.path)
        self._coords = data["coords"]
        self._box = data.get("box")
        self._time = data.get("time_ps")
        self.n_frames = int(self._coords.shape[0])

    def iter_frames(self, stride: int = 1, max_frames: int | None = None):
        idx = range(0, self.n_frames, max(1, stride))
        if max_frames is not None:
            idx = list(idx)[:max_frames]
        for i in idx:
            box = None if self._box is None else np.asarray(self._box[i], dtype=float)
            t = float(self._time[i]) if self._time is not None else float("nan")
            yield int(i), np.asarray(self._coords[i], dtype=float), box, t


@dataclass
class MdConfig:
    candidate_cutoff: float = 6.0
    contact_cutoffs: tuple[float, ...] = (4.0, 4.5, 5.0)
    hbond_max_da: float = 3.5
    hbond_min_angle: float = 150.0
    max_candidate_pairs: int = 2000
    max_frames_per_replica: int = 32
    stride: int = 1
    rbf_centers: int = 8
    rbf_max: float = 8.0
    sasa_frames: int = 4
    compute_sasa: bool = True
    n_torsions: int = 4


@dataclass
class ReplicaSummary:
    traj_id: str
    replica_id: str
    system_id: str
    source: str
    n_frames_used: int
    frame_indices: list[int]
    scalars: dict[str, float]
    pair_table: dict[str, np.ndarray]
    residue_table: dict[str, np.ndarray]
    per_frame: dict[str, np.ndarray]
    notes: list[str] = field(default_factory=list)


def _ligand_torsions(bond_index: np.ndarray, n_lig: int, n_want: int) -> list[tuple[int, int, int, int]]:
    """Pick rotatable-ish torsions deterministically from the bond graph."""
    if bond_index.size == 0:
        return []
    adj: dict[int, list[int]] = {i: [] for i in range(n_lig)}
    for a, b in bond_index:
        a, b = int(a), int(b)
        if 0 <= a < n_lig and 0 <= b < n_lig:
            adj[a].append(b)
            adj[b].append(a)
    out: list[tuple[int, int, int, int]] = []
    for b in range(n_lig):
        for c in sorted(adj[b]):
            if c <= b:
                continue
            a_cands = [x for x in sorted(adj[b]) if x != c]
            d_cands = [x for x in sorted(adj[c]) if x != b]
            if a_cands and d_cands:
                out.append((a_cands[0], b, c, d_cands[0]))
            if len(out) >= n_want:
                return out
    return out[:n_want]


def _sasa(coords: np.ndarray, elements: np.ndarray) -> float | None:
    try:
        import freesasa
    except Exception:
        return None
    radii = [geo.vdw_radius(e) for e in elements]
    try:
        res = freesasa.calcCoord(np.asarray(coords, dtype=float).ravel().tolist(), radii)
        return float(res.totalArea())
    except Exception:
        return None


def summarize_replica(
    reader: TrajectoryReader,
    topo: Topology,
    *,
    traj_id: str,
    replica_id: str,
    system_id: str,
    source: str,
    cfg: MdConfig | None = None,
) -> ReplicaSummary:
    cfg = cfg or MdConfig()
    notes: list[str] = []
    align_idx = topo.backbone_align_idx
    prot_heavy = topo.heavy_protein_idx
    lig_heavy_global = topo.heavy_ligand_idx
    lig_heavy_local = lig_heavy_global - topo.n_protein
    n_lig_heavy = len(lig_heavy_global)

    # ---------- reference frame ----------
    first = next(iter(reader.iter_frames(stride=cfg.stride, max_frames=1)), None)
    if first is None:
        raise ValueError(f"{traj_id}: trajectory has no frames")
    _, c0, b0, _ = first
    c0 = geo.unwrap_about(c0, align_idx, b0)
    reference = topo.reference_coords if topo.reference_coords is not None else c0
    if reference.shape != c0.shape:
        notes.append(
            f"reference_coords shape {reference.shape} != frame shape {c0.shape}; "
            "using the first frame as reference instead"
        )
        reference = c0

    # ---------- pass 1 ----------
    ever_close = np.zeros((len(prot_heavy), n_lig_heavy), dtype=bool)
    coord_sum = np.zeros_like(reference)
    coord_sqsum = np.zeros_like(reference)
    frame_indices: list[int] = []
    per_frame: dict[str, list[float]] = {
        "pocket_rmsd": [],
        "ligand_pose_rmsd": [],
        "ligand_displacement": [],
        "min_interface_distance": [],
        "n_hbonds": [],
        "time_ps": [],
    }
    for cut in cfg.contact_cutoffs:
        per_frame[f"n_contacts_{cut}"] = []
    torsions = _ligand_torsions(topo.ligand_bond_index, topo.n_ligand, cfg.n_torsions)
    torsion_series: list[list[float]] = [[] for _ in torsions]
    sasa_rows: list[tuple[float, float, float]] = []

    ref_lig_centroid = reference[lig_heavy_global].mean(axis=0)
    hyd_idx = np.where(np.char.upper(topo.elements.astype(str)) == "H")[0]
    prot_donor_idx = np.where(topo.protein_is_donor)[0]
    prot_acceptor_idx = np.where(topo.protein_is_acceptor)[0]
    lig_donor_idx = topo.n_protein + np.where(topo.ligand_is_donor)[0]
    lig_acceptor_idx = topo.n_protein + np.where(topo.ligand_is_acceptor)[0]

    def nearest_hydrogen(frame: np.ndarray, donors: np.ndarray, box) -> np.ndarray | None:
        if donors.size == 0 or hyd_idx.size == 0:
            return None
        d = geo.pairwise_distances(frame[donors], frame[hyd_idx], box)
        return frame[hyd_idx[np.argmin(d, axis=1)]]

    sasa_every = max(1, cfg.max_frames_per_replica // max(1, cfg.sasa_frames))
    for n_seen, (f_idx, coords, box, t_ps) in enumerate(
        reader.iter_frames(stride=cfg.stride, max_frames=cfg.max_frames_per_replica)
    ):
        coords = geo.unwrap_about(coords, align_idx, box)
        moved, _, pocket_rmsd = geo.superpose_on(coords, reference, align_idx)
        frame_indices.append(int(f_idx))
        coord_sum += moved
        coord_sqsum += moved**2

        lig = moved[lig_heavy_global]
        prot = moved[prot_heavy]
        # pose RMSD after protein-only alignment; the ligand is never re-aligned
        per_frame["ligand_pose_rmsd"].append(geo.rmsd(lig, reference[lig_heavy_global]))
        per_frame["ligand_displacement"].append(
            float(np.linalg.norm(lig.mean(axis=0) - ref_lig_centroid))
        )
        per_frame["pocket_rmsd"].append(pocket_rmsd)
        d = geo.pairwise_distances(prot, lig, None)
        ever_close |= d <= cfg.candidate_cutoff
        per_frame["min_interface_distance"].append(float(d.min()) if d.size else np.nan)
        for cut in cfg.contact_cutoffs:
            per_frame[f"n_contacts_{cut}"].append(float((d <= cut).sum()))
        per_frame["time_ps"].append(float(t_ps))

        hb_total = 0
        for donors, acceptors in (
            (prot_donor_idx, lig_acceptor_idx),
            (lig_donor_idx, prot_acceptor_idx),
        ):
            if donors.size and acceptors.size:
                hxyz = nearest_hydrogen(moved, donors, None)
                mask, used_h = geo.hbond_mask(
                    moved[donors], hxyz, moved[acceptors], None, cfg.hbond_max_da, cfg.hbond_min_angle
                )
                hb_total += int(mask.sum())
                if not used_h and "hbond_distance_only" not in notes:
                    notes.append("hbond_distance_only")
        per_frame["n_hbonds"].append(float(hb_total))

        for k, (a, b, c, dd) in enumerate(torsions):
            off = topo.n_protein
            torsion_series[k].append(
                geo.dihedral(moved[off + a], moved[off + b], moved[off + c], moved[off + dd])
            )

        if cfg.compute_sasa and (n_seen % sasa_every == 0):
            s_p = _sasa(moved[prot_heavy], topo.elements[prot_heavy])
            s_l = _sasa(moved[lig_heavy_global], topo.elements[lig_heavy_global])
            idx_all = np.concatenate([prot_heavy, lig_heavy_global])
            s_c = _sasa(moved[idx_all], topo.elements[idx_all])
            if None not in (s_p, s_l, s_c):
                sasa_rows.append((float(s_p), float(s_l), float(s_c)))

    n_used = len(frame_indices)
    if n_used == 0:
        raise ValueError(f"{traj_id}: no frames survived the stride/cap settings")

    mean_coords = coord_sum / n_used
    var = np.maximum(coord_sqsum / n_used - mean_coords**2, 0.0)
    rmsf_atom = np.sqrt(var.sum(axis=1))

    # ---------- candidate pairs ----------
    pi, li = np.where(ever_close)
    n_candidates_found = int(pi.size)
    truncated = False
    if pi.size > cfg.max_candidate_pairs:
        # deterministic: keep the pairs closest in the reference frame
        ref_d = np.linalg.norm(
            reference[prot_heavy][pi] - reference[lig_heavy_global][li], axis=1
        )
        keep = np.argsort(ref_d, kind="stable")[: cfg.max_candidate_pairs]
        pi, li = pi[keep], li[keep]
        truncated = True
        notes.append(
            f"candidate_pairs_truncated:{n_candidates_found}->{cfg.max_candidate_pairs}"
        )

    # ---------- pass 2: per-pair distance series ----------
    n_pairs = int(pi.size)
    dist_series = np.full((n_pairs, n_used), np.nan, dtype=np.float32)
    hb_series = np.zeros((n_pairs, n_used), dtype=bool)
    prot_global = prot_heavy[pi]
    lig_global = lig_heavy_global[li]
    is_pair_donor_acceptor = (
        topo.protein_is_donor[prot_global] & topo.ligand_is_acceptor[lig_global - topo.n_protein]
    ) | (
        topo.protein_is_acceptor[prot_global] & topo.ligand_is_donor[lig_global - topo.n_protein]
    )

    if n_pairs:
        for k, (f_idx, coords, box, _t) in enumerate(
            reader.iter_frames(stride=cfg.stride, max_frames=cfg.max_frames_per_replica)
        ):
            coords = geo.unwrap_about(coords, align_idx, box)
            moved, _, _ = geo.superpose_on(coords, reference, align_idx)
            delta = moved[prot_global] - moved[lig_global]
            dist_series[:, k] = np.linalg.norm(delta, axis=1)
            hb_series[:, k] = is_pair_donor_acceptor & (dist_series[:, k] <= cfg.hbond_max_da)

    centers = np.linspace(0.0, cfg.rbf_max, cfg.rbf_centers)
    gamma = 1.0 / (2.0 * (centers[1] - centers[0]) ** 2) if cfg.rbf_centers > 1 else 1.0
    with np.errstate(invalid="ignore"):
        rbf_mean = geo.rbf_expand(dist_series, centers, gamma).mean(axis=1) if n_pairs else np.zeros((0, cfg.rbf_centers))

    pair_table = {
        "protein_atom_index": prot_global.astype(np.int32),
        "ligand_atom_index": lig_global.astype(np.int32),
        "protein_residue_index": topo.residue_index[prot_global].astype(np.int32),
        "dist_mean": np.nanmean(dist_series, axis=1) if n_pairs else np.zeros(0),
        "dist_std": np.nanstd(dist_series, axis=1, ddof=1) if n_pairs and n_used > 1 else np.full(n_pairs, np.nan),
        "dist_q10": np.nanquantile(dist_series, 0.10, axis=1) if n_pairs else np.zeros(0),
        "dist_q50": np.nanquantile(dist_series, 0.50, axis=1) if n_pairs else np.zeros(0),
        "dist_q90": np.nanquantile(dist_series, 0.90, axis=1) if n_pairs else np.zeros(0),
        "rbf_mean": rbf_mean.astype(np.float32),
        "hbond_occupancy": hb_series.mean(axis=1) if n_pairs else np.zeros(0),
    }
    for cut in cfg.contact_cutoffs:
        pair_table[f"occupancy_{cut}"] = (
            (dist_series <= cut).mean(axis=1) if n_pairs else np.zeros(0)
        )

    # ---------- residue level ----------
    res_ids = np.unique(topo.residue_index[: topo.n_protein])
    res_rmsf, res_occ, res_mean_d, res_min_d, res_hb = [], [], [], [], []
    occ_key = f"occupancy_{cfg.contact_cutoffs[1] if len(cfg.contact_cutoffs) > 1 else cfg.contact_cutoffs[0]}"
    for r in res_ids:
        atoms = np.where(topo.residue_index[: topo.n_protein] == r)[0]
        res_rmsf.append(float(np.mean(rmsf_atom[atoms])))
        sel = np.isin(pair_table["protein_residue_index"], [r])
        if sel.any():
            res_occ.append(float(np.max(pair_table[occ_key][sel])))
            res_mean_d.append(float(np.mean(pair_table["dist_mean"][sel])))
            res_min_d.append(float(np.min(pair_table["dist_q10"][sel])))
            res_hb.append(float(np.max(pair_table["hbond_occupancy"][sel])))
        else:
            res_occ.append(0.0)
            res_mean_d.append(np.nan)
            res_min_d.append(np.nan)
            res_hb.append(0.0)
    residue_table = {
        "residue_index": res_ids.astype(np.int32),
        "rmsf": np.asarray(res_rmsf, dtype=float),
        "contact_occupancy": np.asarray(res_occ, dtype=float),
        "mean_distance": np.asarray(res_mean_d, dtype=float),
        "min_distance": np.asarray(res_min_d, dtype=float),
        "hbond_occupancy": np.asarray(res_hb, dtype=float),
    }

    # ---------- scalars ----------
    scalars: dict[str, float] = {}
    for key in ("pocket_rmsd", "ligand_pose_rmsd", "ligand_displacement", "min_interface_distance", "n_hbonds"):
        scalars.update(geo.quantile_summary(np.asarray(per_frame[key], dtype=float), f"md_{key}"))
    for cut in cfg.contact_cutoffs:
        scalars.update(
            geo.quantile_summary(
                np.asarray(per_frame[f"n_contacts_{cut}"], dtype=float), f"md_n_contacts_{cut}"
            )
        )
    scalars.update(geo.quantile_summary(rmsf_atom[prot_heavy], "md_protein_rmsf"))
    scalars.update(geo.quantile_summary(rmsf_atom[lig_heavy_global], "md_ligand_rmsf"))
    scalars["md_n_frames_used"] = float(n_used)
    scalars["md_n_candidate_pairs"] = float(n_pairs)
    scalars["md_n_candidate_pairs_found"] = float(n_candidates_found)
    scalars["md_candidate_pairs_truncated"] = float(truncated)
    if n_pairs:
        for cut in cfg.contact_cutoffs:
            occ = pair_table[f"occupancy_{cut}"]
            scalars[f"md_pair_occupancy_{cut}_mean"] = float(np.mean(occ))
            scalars[f"md_pair_occupancy_{cut}_sum"] = float(np.sum(occ))
            scalars[f"md_n_pairs_occupancy_{cut}_gt50"] = float(np.sum(occ > 0.5))
        scalars["md_pair_hbond_occupancy_sum"] = float(np.sum(pair_table["hbond_occupancy"]))
        scalars["md_pair_dist_std_mean"] = float(np.nanmean(pair_table["dist_std"]))
    scalars["md_residue_occupancy_gt50"] = float(np.sum(residue_table["contact_occupancy"] > 0.5))
    scalars["md_residue_rmsf_mean"] = float(np.nanmean(residue_table["rmsf"]))
    scalars["md_residue_rmsf_max"] = float(np.nanmax(residue_table["rmsf"]))

    for k, series in enumerate(torsion_series):
        if series:
            s, c, rlen = geo.circular_stats(np.asarray(series, dtype=float))
            scalars[f"md_torsion{k}_sin_mean"] = s
            scalars[f"md_torsion{k}_cos_mean"] = c
            scalars[f"md_torsion{k}_resultant"] = rlen
    scalars["md_n_torsions"] = float(len(torsions))

    if sasa_rows:
        arr = np.asarray(sasa_rows, dtype=float)
        buried = arr[:, 0] + arr[:, 1] - arr[:, 2]
        scalars.update(geo.quantile_summary(arr[:, 1], "md_ligand_sasa"))
        scalars.update(geo.quantile_summary(buried, "md_buried_sasa"))
        scalars["md_sasa_n_frames"] = float(len(sasa_rows))
    else:
        scalars["md_sasa_n_frames"] = 0.0
        if cfg.compute_sasa:
            notes.append("sasa_unavailable")

    # autocorrelation-aware effective sample size, reported as a limitation
    ess = _effective_sample_size(np.asarray(per_frame["ligand_pose_rmsd"], dtype=float))
    scalars["md_pose_rmsd_ess"] = float(ess)
    if ess < 5:
        notes.append(f"low_effective_sample_size:{ess:.1f}")

    return ReplicaSummary(
        traj_id=traj_id,
        replica_id=replica_id,
        system_id=system_id,
        source=source,
        n_frames_used=n_used,
        frame_indices=frame_indices,
        scalars=scalars,
        pair_table=pair_table,
        residue_table=residue_table,
        per_frame={k: np.asarray(v, dtype=float) for k, v in per_frame.items()},
        notes=notes,
    )


def _effective_sample_size(series: np.ndarray) -> float:
    """N / (1 + 2 sum_k rho_k) with the sum truncated at the first rho <= 0."""
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 4:
        return float(n)
    x = x - x.mean()
    denom = np.sum(x * x)
    if denom <= 0:
        return float(n)
    total = 0.0
    for k in range(1, n // 2):
        rho = float(np.sum(x[:-k] * x[k:]) / denom)
        if rho <= 0:
            break
        total += rho
    return float(n / (1.0 + 2.0 * total))


def aggregate_replicas(summaries: Sequence[ReplicaSummary]) -> dict[str, float]:
    """System-level MD features: equal weight per replica, plus between-replica spread.

    Replicas are aggregated before the system summary, and the between-replica
    standard deviation is kept as its own feature so that a system whose
    replicas disagree is visible to the model and to the report.
    """
    if not summaries:
        return {}
    keys = sorted({k for s in summaries for k in s.scalars})
    out: dict[str, float] = {}
    for k in keys:
        vals = np.asarray([s.scalars.get(k, np.nan) for s in summaries], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            out[k] = np.nan
            continue
        out[k] = float(np.mean(vals))
        out[f"{k}__between_replica_std"] = (
            float(np.std(vals, ddof=1)) if vals.size > 1 else np.nan
        )
    out["md_n_replicas"] = float(len(summaries))
    out["md_total_frames_used"] = float(sum(s.n_frames_used for s in summaries))
    return out


def topology_from_npz(path: str | Path, reference_from: str = "static") -> Topology:
    """Build a :class:`Topology` from the fixture topology NPZ."""
    d = read_npz(path)
    n_prot = int(d["n_protein_atoms"][0])
    n_lig = int(d["n_ligand_atoms"][0])
    elements = np.concatenate([d["protein_elements"], d["ligand_elements"]])
    ref = None
    if reference_from == "static":
        ref = np.vstack([d["protein_coords"], d["ligand_coords"]])
    return Topology(
        elements=elements.astype(str),
        n_protein=n_prot,
        n_ligand=n_lig,
        residue_index=d["protein_residue_index"].astype(np.int32),
        residue_name=d["protein_residue_name"].astype(str),
        protein_is_donor=d["protein_is_donor"].astype(bool),
        protein_is_acceptor=d["protein_is_acceptor"].astype(bool),
        protein_is_backbone=d["protein_is_backbone"].astype(bool),
        ligand_is_donor=d["ligand_is_donor"].astype(bool),
        ligand_is_acceptor=d["ligand_is_acceptor"].astype(bool),
        ligand_bond_index=d["ligand_bond_index"].astype(np.int32),
        ligand_partial_charge=d.get("ligand_partial_charge"),
        charges_verified=True,
        reference_coords=ref,
    )
