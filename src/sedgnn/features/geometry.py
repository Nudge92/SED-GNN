"""Geometry primitives shared by the static and MD feature builders.

Contains the pieces that are easy to get quietly wrong:

* periodic unwrapping (a distance computed without the minimum image gives a
  false "the ligand left the pocket" signal);
* Kabsch superposition on *protein* atoms only, with the ligand carried along,
  because aligning the ligand separately destroys the pose RMSD it is meant to
  measure;
* symmetry-aware ligand RMSD over supplied atom mappings;
* hydrogen-bond geometry with an explicit donor-H-acceptor angle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

VDW_RADII = {
    "H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47, "P": 1.80,
    "S": 1.80, "CL": 1.75, "BR": 1.85, "I": 1.98, "SE": 1.90, "B": 1.92,
    "SI": 2.10, "FE": 2.00, "ZN": 1.39, "MG": 1.73, "MN": 2.00, "CA": 2.31,
    "NA": 2.27, "K": 2.75, "CU": 1.40, "NI": 1.63, "CO": 2.00,
}


def vdw_radius(element: str) -> float:
    return VDW_RADII.get(str(element).upper(), 1.70)


def minimum_image(delta: np.ndarray, box: np.ndarray | None) -> np.ndarray:
    """Apply the minimum-image convention to displacement vectors."""
    if box is None:
        return delta
    b = np.asarray(box, dtype=float)
    if np.any(b <= 0):
        return delta
    return delta - b * np.round(delta / b)


def unwrap_about(coords: np.ndarray, reference_idx: Sequence[int], box: np.ndarray | None) -> np.ndarray:
    """Unwrap a frame so every atom is in the same image as the reference set.

    ``reference_idx`` is usually the protein (or pocket) atoms. Without this,
    a wrapped frame makes a bound ligand look tens of angstrom away.
    """
    if box is None:
        return coords
    ref = coords[list(reference_idx)].mean(axis=0)
    delta = minimum_image(coords - ref, box)
    return ref + delta


def pairwise_distances(a: np.ndarray, b: np.ndarray, box: np.ndarray | None = None) -> np.ndarray:
    delta = a[:, None, :] - b[None, :, :]
    delta = minimum_image(delta, box)
    return np.linalg.norm(delta, axis=-1)


def kabsch_rotation(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (rotation, mobile_centroid, target_centroid) with det(R) = +1."""
    mc = mobile.mean(axis=0)
    tc = target.mean(axis=0)
    p = mobile - mc
    q = target - tc
    h = p.T @ q
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    dmat = np.diag([1.0, 1.0, d])
    r = vt.T @ dmat @ u.T
    return r, mc, tc


@dataclass
class Superposition:
    rotation: np.ndarray
    mobile_centroid: np.ndarray
    target_centroid: np.ndarray

    def apply(self, coords: np.ndarray) -> np.ndarray:
        return (coords - self.mobile_centroid) @ self.rotation.T + self.target_centroid


def superpose_on(
    frame: np.ndarray, reference: np.ndarray, align_idx: Sequence[int]
) -> tuple[np.ndarray, Superposition, float]:
    """Align ``frame`` to ``reference`` using only ``align_idx`` atoms.

    Returns the whole transformed frame, the transform, and the RMSD of the
    alignment subset. The ligand is transformed by the protein's transform; it
    is never aligned on its own.
    """
    idx = list(align_idx)
    r, mc, tc = kabsch_rotation(frame[idx], reference[idx])
    sp = Superposition(r, mc, tc)
    moved = sp.apply(frame)
    rmsd = float(np.sqrt(np.mean(np.sum((moved[idx] - reference[idx]) ** 2, axis=1))))
    return moved, sp, rmsd


def rmsd(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def symmetry_aware_rmsd(
    mobile: np.ndarray, reference: np.ndarray, mappings: Sequence[Sequence[int]] | None = None
) -> tuple[float, bool]:
    """Minimum RMSD over candidate atom mappings, without re-aligning.

    Returns (rmsd, used_symmetry). ``mappings`` are permutations of the mobile
    atom order onto the reference order.
    """
    if not mappings:
        return rmsd(mobile, reference), False
    best = np.inf
    for m in mappings:
        idx = list(m)
        if len(idx) != len(reference):
            continue
        best = min(best, rmsd(mobile[idx], reference))
    if not np.isfinite(best):
        return rmsd(mobile, reference), False
    return float(best), True


def rbf_expand(distances: np.ndarray, centers: np.ndarray, gamma: float) -> np.ndarray:
    """Gaussian radial basis expansion of distances."""
    d = np.asarray(distances, dtype=float)[..., None]
    return np.exp(-gamma * (d - centers) ** 2)


def hbond_mask(
    donor_xyz: np.ndarray,
    hydrogen_xyz: np.ndarray | None,
    acceptor_xyz: np.ndarray,
    box: np.ndarray | None = None,
    max_da: float = 3.5,
    min_angle_deg: float = 150.0,
) -> tuple[np.ndarray, bool]:
    """Boolean [n_donor, n_acceptor] hydrogen-bond mask.

    When hydrogens are supplied the full D-H...A criterion is applied
    (D-A distance and D-H-A angle). When they are not, only the distance
    criterion is applied and the second return value is False, so the caller
    must label the feature as distance-only rather than as an H-bond.
    """
    d_a = pairwise_distances(donor_xyz, acceptor_xyz, box)
    dist_ok = d_a <= max_da
    if hydrogen_xyz is None or len(hydrogen_xyz) == 0:
        return dist_ok, False
    # vector D->H and D->A ; angle at D is not the criterion, the angle at H is
    dh = minimum_image(hydrogen_xyz - donor_xyz, box)
    dh_norm = np.linalg.norm(dh, axis=-1, keepdims=True)
    dh_unit = np.divide(dh, dh_norm, out=np.zeros_like(dh), where=dh_norm > 0)
    ha = minimum_image(acceptor_xyz[None, :, :] - hydrogen_xyz[:, None, :], box)
    ha_norm = np.linalg.norm(ha, axis=-1, keepdims=True)
    ha_unit = np.divide(ha, ha_norm, out=np.zeros_like(ha), where=ha_norm > 0)
    # angle D-H...A: between H->D and H->A
    hd_unit = -dh_unit
    cos_angle = np.sum(hd_unit[:, None, :] * ha_unit, axis=-1)
    angle = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
    return dist_ok & (angle >= min_angle_deg), True


def circular_stats(angles_rad: np.ndarray) -> tuple[float, float, float]:
    """Return (mean sin, mean cos, circular resultant length)."""
    s = float(np.mean(np.sin(angles_rad)))
    c = float(np.mean(np.cos(angles_rad)))
    return s, c, float(np.hypot(s, c))


def dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1n = b1 / (np.linalg.norm(b1) + 1e-12)
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    x = np.dot(v, w)
    y = np.dot(np.cross(b1n, v), w)
    return float(np.arctan2(y, x))


def quantile_summary(values: np.ndarray, prefix: str) -> dict[str, float]:
    """mean/std/median/q10/q90 with NaN-safe behaviour and an n column."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {
            f"{prefix}_mean": np.nan,
            f"{prefix}_std": np.nan,
            f"{prefix}_median": np.nan,
            f"{prefix}_q10": np.nan,
            f"{prefix}_q90": np.nan,
            f"{prefix}_n": 0.0,
        }
    return {
        f"{prefix}_mean": float(np.mean(v)),
        f"{prefix}_std": float(np.std(v, ddof=1)) if v.size > 1 else np.nan,
        f"{prefix}_median": float(np.median(v)),
        f"{prefix}_q10": float(np.quantile(v, 0.10)),
        f"{prefix}_q90": float(np.quantile(v, 0.90)),
        f"{prefix}_n": float(v.size),
    }
