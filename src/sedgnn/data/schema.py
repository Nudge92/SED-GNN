"""Canonical table schemas, identity rules and validators.

AGENTS.md section 4. Five tables plus an audit table:

``systems``        one row per system_id (a protein construct + ligand instance)
``affinity``       one row per experimental measurement (assay_id)
``trajectories``   one row per (system, source, trajectory, replica)
``frames``         one row per frame, carrying the frame_uid used for all joins
``frame_energies`` one row per energy record, at frame, replica or system level
``join_audit``     one row per attempted cross-source join, with its verdict

Identity rules enforced here:

* ``system_id`` identifies a specific protein construct and ligand instance.
  A PDB ID alone is never a system_id.
* ``assay_id`` identifies one measurement. Several assays on one system do not
  increase the independent sample count; grouping for splits is by system and
  by protein/ligand similarity group, never by assay.
* ``frame_uid`` embeds the source. Two sources that simulated the same PDB ID
  are different ensembles and can never share a frame_uid, so an index- or
  time-based join across sources is structurally impossible.
"""

from __future__ import annotations

from typing import Final, Iterable, Sequence

import numpy as np
import pandas as pd

ENDPOINTS: Final[tuple[str, ...]] = ("pKd", "pKi", "pIC50")
RELATIONS: Final[tuple[str, ...]] = ("=", "<", ">", "~")
ENERGY_LEVELS: Final[tuple[str, ...]] = ("frame", "replica", "system")
ENERGY_COMPONENTS: Final[tuple[str, ...]] = (
    "e_vdw",
    "e_elec",
    "g_polar",
    "g_nonpolar",
    "total_score",
)

#: table name -> (column, pandas dtype, required)
TABLES: Final[dict[str, tuple[tuple[str, str, bool], ...]]] = {
    "systems": (
        ("system_id", "string", True),
        ("source", "string", True),
        ("source_version", "string", True),
        ("pdb_id", "string", False),
        ("assembly_id", "string", False),
        ("protein_chains", "string", False),
        ("protein_seq_sha256", "string", True),
        ("protein_n_residues", "Int64", False),
        ("ligand_comp_id", "string", False),
        ("ligand_instance", "string", False),
        ("ligand_smiles", "string", True),
        ("ligand_inchikey", "string", False),
        ("ligand_n_heavy_atoms", "Int64", False),
        ("topology_sha256", "string", False),
        ("structure_protein_path", "string", False),
        ("structure_pocket_path", "string", False),
        ("structure_ligand_path", "string", False),
        ("release_year", "Int64", False),
        ("resolution_angstrom", "float64", False),
        ("provenance", "string", True),
        ("quality_flags", "string", True),
        ("is_synthetic", "boolean", True),
    ),
    "affinity": (
        ("assay_id", "string", True),
        ("system_id", "string", True),
        ("endpoint", "string", True),
        ("value", "float64", True),
        ("unit", "string", True),
        ("relation", "string", True),
        ("relation_space", "string", True),
        ("raw_measurement", "string", False),
        ("value_molar", "float64", False),
        ("assay_type", "string", False),
        ("temperature_k", "float64", False),
        ("temperature_assumed", "boolean", True),
        ("ph", "float64", False),
        ("source", "string", True),
        ("record_id", "string", False),
        ("citation", "string", False),
        ("n_replicates", "Int64", False),
        ("dispersion", "float64", False),
        ("is_synthetic", "boolean", True),
    ),
    "trajectories": (
        ("traj_id", "string", True),
        ("system_id", "string", True),
        ("source", "string", True),
        ("source_version", "string", True),
        ("replica_id", "string", True),
        ("n_frames", "Int64", True),
        ("dt_ps", "float64", False),
        ("stride", "Int64", False),
        ("equilibration_ps", "float64", False),
        ("frame_selection", "string", True),
        ("atom_map_sha256", "string", False),
        ("topology_sha256", "string", False),
        ("path", "string", False),
        ("is_synthetic", "boolean", True),
    ),
    "frames": (
        ("frame_uid", "string", True),
        ("traj_id", "string", True),
        ("system_id", "string", True),
        ("source", "string", True),
        ("replica_id", "string", True),
        ("frame_index", "Int64", True),
        ("time_ps", "float64", False),
        ("is_synthetic", "boolean", True),
    ),
    "frame_energies": (
        ("frame_uid", "string", False),
        ("traj_id", "string", True),
        ("system_id", "string", True),
        ("source", "string", True),
        ("replica_id", "string", True),
        ("frame_index", "Int64", False),
        ("level", "string", True),
        ("e_vdw", "float64", False),
        ("e_elec", "float64", False),
        ("g_polar", "float64", False),
        ("g_nonpolar", "float64", False),
        ("total_score", "float64", False),
        ("protocol", "string", True),
        ("units_raw", "string", True),
        ("total_includes_entropy", "boolean", False),
        ("is_synthetic", "boolean", True),
    ),
    "join_audit": (
        ("system_id", "string", True),
        ("left_source", "string", True),
        ("right_source", "string", True),
        ("relation", "string", True),
        ("status", "string", True),
        ("reason", "string", True),
        ("n_left", "Int64", False),
        ("n_right", "Int64", False),
        ("n_joined", "Int64", False),
    ),
}


def _empty_series(n: int, dtype: str, index=None) -> pd.Series:
    """An all-missing column of the right dtype.

    pandas refuses ``pd.NA`` in a numpy float column and ``np.nan`` in several
    nullable ones, so the fill value is chosen per dtype rather than guessed.
    """
    fill = np.nan if dtype in ("float64", "float32") else pd.NA
    return pd.Series([fill] * n, dtype=dtype, index=index)


def _cast(series: pd.Series, dtype: str) -> pd.Series:
    """Cast a column, treating None/NaN as missing for every dtype."""
    if str(series.dtype) == dtype:
        return series
    if dtype in ("float64", "float32"):
        return pd.to_numeric(series, errors="raise").astype(dtype)
    if dtype.startswith("Int"):
        numeric = pd.to_numeric(series, errors="raise")
        return numeric.astype(dtype)
    if dtype == "boolean":
        return series.astype("object").where(series.notna(), pd.NA).astype(dtype)
    if dtype == "string":
        obj = series.astype("object")
        return obj.where(obj.notna(), pd.NA).astype("string")
    return series.astype(dtype)


class SchemaError(ValueError):
    pass


def columns(table: str) -> list[str]:
    if table not in TABLES:
        raise SchemaError(f"unknown table {table!r}")
    return [c for c, _, _ in TABLES[table]]


def required_columns(table: str) -> list[str]:
    return [c for c, _, req in TABLES[table] if req]


def dtypes(table: str) -> dict[str, str]:
    return {c: d for c, d, _ in TABLES[table]}


def empty_table(table: str) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=d) for c, d, _ in TABLES[table]})


def conform(df: pd.DataFrame, table: str, *, allow_extra: bool = False) -> pd.DataFrame:
    """Return ``df`` with the table's columns, order and dtypes.

    Missing optional columns are added as nulls. Missing required columns raise.
    Extra columns raise unless ``allow_extra``.
    """
    spec = TABLES.get(table)
    if spec is None:
        raise SchemaError(f"unknown table {table!r}")
    missing_required = [c for c, _, req in spec if req and c not in df.columns]
    if missing_required:
        raise SchemaError(f"{table}: missing required columns {missing_required}")
    extra = [c for c in df.columns if c not in columns(table)]
    if extra and not allow_extra:
        raise SchemaError(f"{table}: unexpected columns {extra}")

    out = df.copy()
    for col, dtype, _ in spec:
        if col not in out.columns:
            out[col] = _empty_series(len(out), dtype, out.index)
        else:
            try:
                out[col] = _cast(out[col], dtype)
            except (TypeError, ValueError) as exc:
                raise SchemaError(f"{table}.{col}: cannot cast to {dtype}: {exc}") from exc
    ordered = columns(table) + ([c for c in df.columns if c not in columns(table)] if allow_extra else [])
    return out[ordered]


def traj_id(source: str, system_id: str, replica_id: str) -> str:
    """``source|system_id|replica_id``.

    The source leads the key on purpose: MISATO and PLAS trajectories of the
    same PDB ID are different ensembles, so they can never collide.
    """
    for part in (source, system_id, replica_id):
        if part is None or "|" in str(part) or "#" in str(part):
            raise SchemaError(f"traj_id component must not contain '|' or '#': {part!r}")
    return f"{source}|{system_id}|{replica_id}"


def frame_uid(source: str, system_id: str, traj_id_: str, replica_id: str, frame_index: int) -> str:
    """Build the one key every frame-level join is allowed to use.

    ``traj_id_`` must be exactly ``traj_id(source, system_id, replica_id)``; a
    mismatch raises, which is what stops a frame from being attached to another
    source's trajectory. The frame index is appended after ``#``.
    """
    expected = traj_id(source, system_id, replica_id)
    if str(traj_id_) != expected:
        raise SchemaError(
            f"traj_id {traj_id_!r} does not match its own source/system/replica (expected {expected!r})"
        )
    return f"{expected}#{int(frame_index)}"


def parse_frame_uid(uid: str) -> dict[str, object]:
    if "#" not in uid:
        raise SchemaError(f"malformed frame_uid (no '#'): {uid!r}")
    head, _, idx = uid.rpartition("#")
    parts = head.split("|")
    if len(parts) != 3:
        raise SchemaError(f"malformed frame_uid: {uid!r}")
    return {
        "source": parts[0],
        "system_id": parts[1],
        "replica_id": parts[2],
        "traj_id": head,
        "frame_index": int(idx),
    }


def validate_affinity(df: pd.DataFrame) -> None:
    """Endpoint/relation vocabulary and positive-concentration checks."""
    bad_endpoint = sorted(set(df["endpoint"].dropna()) - set(ENDPOINTS))
    if bad_endpoint:
        raise SchemaError(f"affinity: unknown endpoints {bad_endpoint}; allowed {ENDPOINTS}")
    bad_rel = sorted(set(df["relation"].dropna()) - set(RELATIONS))
    if bad_rel:
        raise SchemaError(f"affinity: unknown relations {bad_rel}; allowed {RELATIONS}")
    bad_space = sorted(set(df["relation_space"].dropna()) - {"p_value", "concentration"})
    if bad_space:
        raise SchemaError(
            f"affinity: relation_space must say which quantity the relation is about, "
            f"got {bad_space}. A concentration relation stored beside a p-value points "
            "the wrong way."
        )
    if "value_molar" in df.columns:
        nonpositive = df["value_molar"].dropna()
        if len(nonpositive) and (nonpositive <= 0).any():
            raise SchemaError("affinity: nonpositive value_molar present; must be rejected upstream")
    if df["assay_id"].duplicated().any():
        dupes = df.loc[df["assay_id"].duplicated(), "assay_id"].tolist()[:5]
        raise SchemaError(f"affinity: duplicate assay_id, e.g. {dupes}")


def validate_systems(df: pd.DataFrame) -> None:
    if df["system_id"].duplicated().any():
        dupes = df.loc[df["system_id"].duplicated(), "system_id"].tolist()[:5]
        raise SchemaError(f"systems: duplicate system_id, e.g. {dupes}")


def validate_frames(df: pd.DataFrame) -> None:
    if df["frame_uid"].duplicated().any():
        dupes = df.loc[df["frame_uid"].duplicated(), "frame_uid"].tolist()[:5]
        raise SchemaError(f"frames: duplicate frame_uid, e.g. {dupes}")
    for uid, src, sid, tid, rid, idx in df[
        ["frame_uid", "source", "system_id", "traj_id", "replica_id", "frame_index"]
    ].itertuples(index=False):
        expected = frame_uid(src, sid, tid, rid, int(idx))
        if uid != expected:
            raise SchemaError(f"frames: frame_uid {uid!r} inconsistent with its own columns ({expected!r})")


def validate_energies(df: pd.DataFrame) -> None:
    bad_level = sorted(set(df["level"].dropna()) - set(ENERGY_LEVELS))
    if bad_level:
        raise SchemaError(f"frame_energies: unknown level {bad_level}; allowed {ENERGY_LEVELS}")
    frame_level = df[df["level"] == "frame"]
    if len(frame_level) and frame_level["frame_uid"].isna().any():
        raise SchemaError("frame_energies: level='frame' rows require a frame_uid")
    if len(frame_level) and frame_level["frame_uid"].duplicated().any():
        raise SchemaError("frame_energies: duplicate frame_uid at level='frame'")
    non_frame = df[df["level"] != "frame"]
    if len(non_frame) and non_frame["frame_uid"].notna().any():
        raise SchemaError(
            "frame_energies: replica/system level rows must not carry a frame_uid; "
            "broadcasting a mean onto frames is forbidden (AGENTS.md join contract)"
        )


def validate_all(tables: dict[str, pd.DataFrame]) -> None:
    if "systems" in tables:
        validate_systems(tables["systems"])
    if "affinity" in tables:
        validate_affinity(tables["affinity"])
    if "frames" in tables:
        validate_frames(tables["frames"])
    if "frame_energies" in tables:
        validate_energies(tables["frame_energies"])
    _validate_referential(tables)


def _validate_referential(tables: dict[str, pd.DataFrame]) -> None:
    if "systems" not in tables:
        return
    known = set(tables["systems"]["system_id"])
    for name in ("affinity", "trajectories", "frames", "frame_energies"):
        if name in tables and len(tables[name]):
            unknown = sorted(set(tables[name]["system_id"]) - known)
            if unknown:
                raise SchemaError(f"{name}: system_id not in systems table, e.g. {unknown[:5]}")
    if "frames" in tables and "trajectories" in tables and len(tables["frames"]):
        known_traj = set(tables["trajectories"]["traj_id"])
        unknown = sorted(set(tables["frames"]["traj_id"]) - known_traj)
        if unknown:
            raise SchemaError(f"frames: traj_id not in trajectories table, e.g. {unknown[:5]}")


def assert_disjoint(name_a: str, a: Iterable[str], name_b: str, b: Iterable[str]) -> None:
    overlap = sorted(set(a) & set(b))
    if overlap:
        raise SchemaError(f"forbidden overlap between {name_a} and {name_b}: {overlap[:10]} (n={len(overlap)})")


def require_single_source(df: pd.DataFrame, columns_: Sequence[str] = ("source",)) -> str:
    vals = sorted(set(map(str, df[list(columns_)[0]].dropna())))
    if len(vals) != 1:
        raise SchemaError(f"expected exactly one source, got {vals}")
    return vals[0]
