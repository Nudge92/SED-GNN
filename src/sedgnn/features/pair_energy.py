"""Direct pair-energy proxies (AGENTS.md section 6.3, optional block).

These are **direct pairwise Lennard-Jones and Coulomb terms**, not PME
electrostatics and not an MM-PBSA decomposition. They are labelled that way in
the feature registry, and they are only computable when force-field parameters
for every atom involved are supplied and verified. A missing parameter raises:
substituting an arbitrary charge or radius would be fabricating data.

Conventions:
  distance  angstrom
  energy    kcal/mol
  charge    elementary charge units
  Coulomb constant 332.0637 kcal A / (mol e^2)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np

COULOMB_CONSTANT = 332.0637  # kcal*A/(mol*e^2)
MIXING_RULES = ("lorentz_berthelot", "geometric")


class MissingParameterError(KeyError):
    """Raised when an atom type has no verified force-field parameters."""


@dataclass
class ForceFieldParameters:
    """Per-atom-type epsilon (kcal/mol), sigma (A) and per-atom charge (e)."""

    epsilon: Mapping[str, float]
    sigma: Mapping[str, float]
    source: str
    verified: bool = False
    mixing_rule: str = "lorentz_berthelot"
    #: pairs (i, j) excluded from nonbonded interaction, 0-based, unordered
    exclusions: set[tuple[int, int]] = field(default_factory=set)
    #: 1-4 pairs and their scaling factors
    scale_14_lj: float = 0.5
    scale_14_coulomb: float = 1.0 / 1.2
    pairs_14: set[tuple[int, int]] = field(default_factory=set)

    def __post_init__(self) -> None:
        if self.mixing_rule not in MIXING_RULES:
            raise ValueError(f"unknown mixing rule {self.mixing_rule!r}; allowed {MIXING_RULES}")

    def require(self, atom_type: str) -> tuple[float, float]:
        if not self.verified:
            raise MissingParameterError(
                f"force-field parameters from {self.source!r} are not marked verified; "
                "refusing to compute a pair energy from unverified parameters"
            )
        t = str(atom_type)
        if t not in self.epsilon or t not in self.sigma:
            raise MissingParameterError(
                f"no verified epsilon/sigma for atom type {t!r} in {self.source!r}"
            )
        return float(self.epsilon[t]), float(self.sigma[t])

    def mix(self, type_i: str, type_j: str) -> tuple[float, float]:
        ei, si = self.require(type_i)
        ej, sj = self.require(type_j)
        eps = float(np.sqrt(ei * ej))
        if self.mixing_rule == "lorentz_berthelot":
            sig = 0.5 * (si + sj)
        else:
            sig = float(np.sqrt(si * sj))
        return eps, sig

    def scaling(self, i: int, j: int) -> tuple[float, float]:
        key = (min(i, j), max(i, j))
        if key in self.exclusions:
            return 0.0, 0.0
        if key in self.pairs_14:
            return self.scale_14_lj, self.scale_14_coulomb
        return 1.0, 1.0


def lennard_jones(r: np.ndarray | float, epsilon: float, sigma: float) -> np.ndarray | float:
    """4 eps [ (sigma/r)^12 - (sigma/r)^6 ]. Minimum is -eps at r = 2^(1/6) sigma."""
    r = np.asarray(r, dtype=float)
    if np.any(r <= 0):
        raise ValueError("Lennard-Jones is undefined at r <= 0")
    x = (sigma / r) ** 6
    return 4.0 * epsilon * (x * x - x)


def coulomb(r: np.ndarray | float, q_i: float, q_j: float, dielectric: float = 1.0) -> np.ndarray | float:
    """k q_i q_j / (eps_r r), a direct pair term with no reciprocal-space part."""
    r = np.asarray(r, dtype=float)
    if np.any(r <= 0):
        raise ValueError("Coulomb is undefined at r <= 0")
    if dielectric <= 0:
        raise ValueError("relative dielectric must be positive")
    return COULOMB_CONSTANT * q_i * q_j / (dielectric * r)


def cross_interface_pair_energies(
    coords: np.ndarray,
    atom_types: Sequence[str],
    charges: Sequence[float],
    pairs: Iterable[tuple[int, int]],
    params: ForceFieldParameters,
    *,
    dielectric: float = 1.0,
    box: np.ndarray | None = None,
    cutoff: float | None = None,
) -> dict[str, np.ndarray]:
    """LJ and Coulomb terms for the given atom pairs.

    Returns per-pair arrays plus the index arrays, so a caller can sum them into
    residue terms. The result is explicitly a *direct pair proxy*: summing it is
    not an MM-PBSA decomposition, and the polar solvation term of MM-PBSA is not
    uniquely pairwise decomposable at all.
    """
    from . import geometry as geo

    idx = np.asarray(list(pairs), dtype=int).reshape(-1, 2)
    if idx.size == 0:
        return {
            "i": np.zeros(0, dtype=int),
            "j": np.zeros(0, dtype=int),
            "r": np.zeros(0),
            "lj": np.zeros(0),
            "coulomb": np.zeros(0),
            "total": np.zeros(0),
        }
    delta = coords[idx[:, 0]] - coords[idx[:, 1]]
    delta = geo.minimum_image(delta, box)
    r = np.linalg.norm(delta, axis=1)

    lj = np.zeros(len(idx))
    el = np.zeros(len(idx))
    for k, (i, j) in enumerate(idx):
        s_lj, s_el = params.scaling(int(i), int(j))
        if s_lj == 0.0 and s_el == 0.0:
            continue
        if cutoff is not None and r[k] > cutoff:
            continue
        eps, sig = params.mix(atom_types[int(i)], atom_types[int(j)])
        lj[k] = s_lj * float(lennard_jones(r[k], eps, sig))
        el[k] = s_el * float(coulomb(r[k], float(charges[int(i)]), float(charges[int(j)]), dielectric))
    return {
        "i": idx[:, 0],
        "j": idx[:, 1],
        "r": r,
        "lj": lj,
        "coulomb": el,
        "total": lj + el,
        "_definition": np.array(
            ["direct pairwise LJ + Coulomb proxy; not PME, not an MM-PBSA decomposition"],
            dtype=object,
        ),
    }


def residue_pair_sums(
    pair_result: Mapping[str, np.ndarray], residue_of_atom: Mapping[int, int]
) -> dict[int, dict[str, float]]:
    """Sum verified cross-interface pair terms per protein residue.

    This is a *sum of pair terms*, which is a different definition from a
    decomposition produced by an MM-PBSA tool. The two must not be mixed in one
    feature column.
    """
    out: dict[int, dict[str, float]] = {}
    for k in range(len(pair_result["i"])):
        res = residue_of_atom.get(int(pair_result["i"][k]))
        if res is None:
            continue
        slot = out.setdefault(int(res), {"lj": 0.0, "coulomb": 0.0, "total": 0.0, "n_pairs": 0.0})
        slot["lj"] += float(pair_result["lj"][k])
        slot["coulomb"] += float(pair_result["coulomb"][k])
        slot["total"] += float(pair_result["total"][k])
        slot["n_pairs"] += 1.0
    return out
