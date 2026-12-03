"""The static student's input contract, enforced in code.

The student exists to answer: *can a model that sees only a static structure do
better because a multimodal teacher trained it?* That question is only
meaningful if the student never sees the teacher's privileged inputs. The guard
below is called wherever a student design matrix is built, so a privileged
column cannot reach it by accident -- including through an innocent-looking
rename, since the check is by prefix and by substring.
"""

from __future__ import annotations

from typing import Iterable, Sequence

#: Column prefixes the student may never receive.
PRIVILEGED_PREFIXES: tuple[str, ...] = ("md_", "en_", "fus_")

#: Substrings that mark a privileged quantity whatever the column is called.
PRIVILEGED_SUBSTRINGS: tuple[str, ...] = (
    "occupancy",
    "rmsf",
    "between_replica",
    "pose_rmsd",
    "mmpbsa",
    "mm_pbsa",
    "e_vdw",
    "e_elec",
    "g_polar",
    "g_nonpolar",
    "total_score",
    "y_true",
    "target",
    "label",
    "affinity",
    "pkd",
    "pki",
    "pic50",
)

#: Mask columns are allowed: knowing *that* MD exists is not knowing what it said.
ALLOWED_MASK_COLUMNS: tuple[str, ...] = (
    "has_md",
    "has_energy",
    "has_fusion",
    "has_static",
    "has_ligand",
    "has_protein_sequence",
)


class PrivilegedFeatureError(AssertionError):
    pass


def classify(column: str) -> str | None:
    """Return the reason a column is privileged, or None if it is allowed."""
    c = str(column).lower()
    if c in ALLOWED_MASK_COLUMNS:
        return None
    for p in PRIVILEGED_PREFIXES:
        if c.startswith(p):
            return f"prefix {p!r} marks an MD/energy/fusion feature"
    for s in PRIVILEGED_SUBSTRINGS:
        if s in c:
            return f"substring {s!r} marks a privileged or target-derived quantity"
    return None


def assert_static_only(columns: Iterable[str]) -> None:
    """Raise if any column would give the student privileged information."""
    bad = {c: classify(c) for c in columns}
    bad = {c: r for c, r in bad.items() if r}
    if bad:
        items = ", ".join(f"{c} ({r})" for c, r in sorted(bad.items())[:6])
        raise PrivilegedFeatureError(
            f"static student received {len(bad)} privileged column(s): {items}. "
            "The student may use only static pocket/ligand features."
        )


def filter_static_only(columns: Sequence[str]) -> list[str]:
    """Drop privileged columns instead of raising. Returns the allowed ones."""
    return [c for c in columns if classify(c) is None]
