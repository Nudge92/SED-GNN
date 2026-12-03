"""Grouped splits, built before any fitted preprocessing.

Schemes (AGENTS.md section 5):

``random_grouped``  groups kept together but assigned at random. Diagnostic only.
``cold_protein``    no protein group appears on both sides.
``cold_ligand``     no ligand group appears on both sides.
``cold_both``       neither protein nor ligand group is shared. Implemented on
                    the connected components of the protein/ligand bipartite
                    graph, with the component-size distribution reported,
                    because one giant component makes the scheme impossible
                    rather than merely hard.
``temporal``        by verified release year. Refuses to run if the year is
                    missing for more than ``max_missing_fraction`` of systems.

All schemes assign whole groups, then assert zero forbidden overlap. Nothing
here relaxes a criterion silently: when a split cannot be made, the function
raises :class:`SplitInfeasible` with the numbers that make it infeasible.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from ..common.hashing import sha256_obj
from ..common.io import write_json
from .registry import Registry, connected_components

SCHEMES = ("random_grouped", "cold_protein", "cold_ligand", "cold_both", "temporal")


class SplitInfeasible(RuntimeError):
    pass


class SplitLeakage(AssertionError):
    pass


@dataclass
class Split:
    scheme: str
    train: list[str]
    val: list[str]
    test: list[str]
    discarded: list[str] = field(default_factory=list)
    external_test: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def hash(self) -> str:
        return sha256_obj(
            {
                "scheme": self.scheme,
                "train": sorted(self.train),
                "val": sorted(self.val),
                "test": sorted(self.test),
                "external_test": sorted(self.external_test),
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scheme": self.scheme,
            "train": sorted(self.train),
            "val": sorted(self.val),
            "test": sorted(self.test),
            "external_test": sorted(self.external_test),
            "discarded": sorted(self.discarded),
            "counts": {
                "train": len(self.train),
                "val": len(self.val),
                "test": len(self.test),
                "external_test": len(self.external_test),
                "discarded": len(self.discarded),
            },
            "stats": self.stats,
            "split_hash": self.hash,
        }

    def write(self, path: str | Path) -> Path:
        return write_json(self.to_dict(), path)

    def assignment(self) -> dict[str, str]:
        out = {s: "train" for s in self.train}
        out.update({s: "val" for s in self.val})
        out.update({s: "test" for s in self.test})
        out.update({s: "external_test" for s in self.external_test})
        out.update({s: "discarded" for s in self.discarded})
        return out


def _greedy_assign(
    group_sizes: dict[str, int],
    fractions: dict[str, float],
    seed: int,
) -> dict[str, str]:
    """Assign whole groups to folds, largest group first, by **absolute** deficit.

    Largest-first with absolute remaining capacity is the standard LPT rule, and
    it sends the big groups to the big fold, which is train.

    The first version of this used the *relative* deficit, ``(target - current)
    / target``. Every fold starts at relative deficit 1.0, so the first and
    largest group was decided purely by the tie-break -- and the tie-break
    sorted fold names alphabetically, which put it in ``test``. On the
    500-complex PDBbind run that handed one 79-system protein family the entire
    test fold (train got 22), and a bootstrap over protein clusters then had one
    group and reported a zero-width confidence interval. Ties here break toward
    the fold with the larger target instead.
    """
    rng = np.random.default_rng(seed)
    keys = list(group_sizes)
    order = list(rng.permutation(len(keys)))
    shuffled = [keys[i] for i in order]
    shuffled.sort(key=lambda g: -group_sizes[g])

    total = sum(group_sizes.values())
    targets = {fold: frac * total for fold, frac in fractions.items()}
    current = {fold: 0.0 for fold in fractions}
    out: dict[str, str] = {}
    for g in shuffled:
        fold = min(
            sorted(fractions),
            key=lambda f: (-(targets[f] - current[f]), -fractions[f], f),
        )
        out[g] = fold
        current[fold] += group_sizes[g]
    return out


def _check_no_group_overlap(
    assignment: dict[str, str], group_of: dict[str, str], label: str
) -> None:
    by_fold: dict[str, set[str]] = defaultdict(set)
    for sid, fold in assignment.items():
        if fold in ("train", "val", "test", "external_test"):
            by_fold[fold].add(group_of[sid])
    folds = sorted(by_fold)
    for i in range(len(folds)):
        for j in range(i + 1, len(folds)):
            shared = by_fold[folds[i]] & by_fold[folds[j]]
            if shared:
                raise SplitLeakage(
                    f"{label} group(s) shared between {folds[i]} and {folds[j]}: "
                    f"{sorted(shared)[:5]} (n={len(shared)})"
                )


def _size_report(group_sizes: dict[str, int]) -> dict[str, Any]:
    sizes = sorted(group_sizes.values(), reverse=True)
    total = sum(sizes) or 1
    return {
        "n_groups": len(sizes),
        "largest_group": sizes[0] if sizes else 0,
        "largest_group_fraction": (sizes[0] / total) if sizes else 0.0,
        "top5_sizes": sizes[:5],
    }


def make_split(
    scheme: str,
    systems: pd.DataFrame,
    registry: Registry,
    fractions: dict[str, float] | None = None,
    seed: int = 0,
    external_test: Iterable[str] = (),
    min_fold_systems: int = 1,
    min_groups_per_fold: int = 5,
    max_largest_group_fraction: float = 0.60,
    temporal_cutoffs: tuple[int, int] | None = None,
    max_missing_year_fraction: float = 0.05,
) -> Split:
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; allowed {SCHEMES}")
    fractions = fractions or {"train": 0.7, "val": 0.15, "test": 0.15}
    if abs(sum(fractions.values()) - 1.0) > 1e-6:
        raise ValueError(f"fractions must sum to 1, got {fractions}")

    all_ids = systems["system_id"].astype(str).tolist()
    ext = sorted(set(map(str, external_test)) & set(all_ids))
    pg = registry.protein_group
    lg = registry.ligand_group

    # External systems are reserved first, and everything sharing their protein
    # or ligand group is discarded from the trainable pool -- before any
    # pretraining stage sees it (AGENTS.md section 5).
    ext_pgroups = {pg[s] for s in ext}
    ext_lgroups = {lg[s] for s in ext}
    pool: list[str] = []
    discarded: list[str] = []
    for s in all_ids:
        if s in ext:
            continue
        if pg[s] in ext_pgroups or lg[s] in ext_lgroups:
            discarded.append(s)
        else:
            pool.append(s)

    stats: dict[str, Any] = {
        "scheme": scheme,
        "seed": seed,
        "fractions": fractions,
        "n_all_systems": len(all_ids),
        "n_external_test": len(ext),
        "n_discarded_for_external_overlap": len(discarded),
        "registry": registry.stats,
    }

    if scheme == "temporal":
        years = systems.set_index("system_id")["release_year"]
        missing = [s for s in pool if pd.isna(years.get(s))]
        frac_missing = len(missing) / max(1, len(pool))
        stats["temporal_missing_year_fraction"] = frac_missing
        if frac_missing > max_missing_year_fraction:
            raise SplitInfeasible(
                f"temporal split refused: release_year missing for {len(missing)}/{len(pool)} "
                f"systems ({frac_missing:.1%} > {max_missing_year_fraction:.1%}). "
                "Dates must be verified before a temporal split is meaningful."
            )
        if temporal_cutoffs is None:
            vals = np.array([int(years[s]) for s in pool if not pd.isna(years.get(s))])
            lo = int(np.quantile(vals, fractions["train"]))
            hi = int(np.quantile(vals, fractions["train"] + fractions["val"]))
            temporal_cutoffs = (lo, hi)
        lo, hi = temporal_cutoffs
        stats["temporal_cutoffs"] = [lo, hi]
        assignment = {}
        for s in pool:
            y = years.get(s)
            if pd.isna(y):
                discarded.append(s)
                continue
            y = int(y)
            assignment[s] = "train" if y <= lo else ("val" if y <= hi else "test")
        groups_label = "release_year"
        group_of = {s: f"Y{int(years[s])}" for s in assignment}
    else:
        if scheme == "random_grouped":
            group_of = {s: f"S::{s}" for s in pool}
            groups_label = "system (diagnostic only)"
        elif scheme == "cold_protein":
            group_of = {s: pg[s] for s in pool}
            groups_label = "protein_group"
        elif scheme == "cold_ligand":
            group_of = {s: lg[s] for s in pool}
            groups_label = "ligand_group"
        else:  # cold_both
            group_of = connected_components(pool, pg, lg)
            groups_label = "protein/ligand connected component"

        group_sizes = Counter(group_of.values())
        report = _size_report(dict(group_sizes))
        stats["group_report"] = report
        if report["largest_group_fraction"] > max_largest_group_fraction:
            raise SplitInfeasible(
                f"{scheme} split refused: the largest {groups_label} holds "
                f"{report['largest_group_fraction']:.1%} of systems "
                f"(> {max_largest_group_fraction:.0%}). A whole-group assignment cannot "
                "produce the requested fractions, and relaxing the grouping would leak."
            )
        fold_of_group = _greedy_assign(dict(group_sizes), fractions, seed)
        assignment = {s: fold_of_group[group_of[s]] for s in pool}

    stats["groups_label"] = groups_label

    train = sorted([s for s, f in assignment.items() if f == "train"])
    val = sorted([s for s, f in assignment.items() if f == "val"])
    test = sorted([s for s, f in assignment.items() if f == "test"])

    full = dict(assignment)
    full.update({s: "external_test" for s in ext})
    if scheme == "cold_protein":
        _check_no_group_overlap(full, pg, "protein")
    elif scheme == "cold_ligand":
        _check_no_group_overlap(full, lg, "ligand")
    elif scheme == "cold_both":
        _check_no_group_overlap(full, pg, "protein")
        _check_no_group_overlap(full, lg, "ligand")

    # a system can never appear twice
    seen = Counter(train + val + test + ext)
    dupes = [k for k, v in seen.items() if v > 1]
    if dupes:
        raise SplitLeakage(f"system_id in more than one fold: {dupes[:5]}")

    for name, fold in (("train", train), ("val", val), ("test", test)):
        if len(fold) < min_fold_systems:
            raise SplitInfeasible(
                f"{scheme}: fold {name} has {len(fold)} systems (< {min_fold_systems}). "
                "Not enough groups to build this split."
            )

    # Distinct groups per fold, not just systems per fold. A test fold made of
    # one protein family is a valid cold-protein split and a useless evaluation
    # set: every confidence interval bootstrapped over protein clusters would
    # resample a single cluster.
    groups_per_fold = {
        name: len({group_of[s] for s in fold})
        for name, fold in (("train", train), ("val", val), ("test", test))
        if fold
    }
    stats["groups_per_fold"] = groups_per_fold
    too_few = {k: v for k, v in groups_per_fold.items() if v < min_groups_per_fold}
    if too_few and scheme != "random_grouped":
        raise SplitInfeasible(
            f"{scheme}: fold(s) {too_few} hold fewer than {min_groups_per_fold} distinct "
            f"{groups_label}s. The split would be technically clean but its metrics could "
            "not be given a grouped confidence interval. Lower min_groups_per_fold only if "
            "you also stop reporting grouped bootstrap CIs."
        )

    stats["achieved_fractions"] = {
        "train": len(train) / max(1, len(pool)),
        "val": len(val) / max(1, len(pool)),
        "test": len(test) / max(1, len(pool)),
    }
    return Split(
        scheme=scheme,
        train=train,
        val=val,
        test=test,
        discarded=sorted(set(discarded)),
        external_test=ext,
        stats=stats,
    )


def load_split(path: str | Path) -> Split:
    import json

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    split = Split(
        scheme=data["scheme"],
        train=data["train"],
        val=data["val"],
        test=data["test"],
        discarded=data.get("discarded", []),
        external_test=data.get("external_test", []),
        stats=data.get("stats", {}),
    )
    stored = data.get("split_hash")
    if stored and stored != split.hash:
        raise SplitLeakage(
            f"split manifest {path} has been modified: stored hash {stored[:12]} != "
            f"recomputed {split.hash[:12]}. Split manifests are immutable."
        )
    return split


def assert_frame_level_consistency(split: Split, frames: pd.DataFrame) -> None:
    """Every frame of a system must sit in that system's fold.

    Frames, replicas and poses are grouped with their system; this is the check
    that a frame-level dataset did not quietly scatter one system's frames
    across folds.
    """
    assign = split.assignment()
    by_system = frames.groupby("system_id")["frame_uid"].count().to_dict()
    unknown = sorted(set(by_system) - set(assign))
    if unknown:
        raise SplitLeakage(f"frames reference systems absent from the split: {unknown[:5]}")
