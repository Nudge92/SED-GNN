"""External evaluation sets, reserved before any training stage.

Only a **list of PDB IDs** is taken from the external benchmark. Every structure
and every affinity value still comes from the project's single source
(PDBbind), for a specific reason:

the CASF-2016 distribution and PDBbind hold the same core ligands in different
chemical states. The CASF copies carry explicit hydrogens and are written as
non-standard V2000 by X-TOOL, so a fingerprint computed from the CASF file and
one computed from the PDBbind file disagree for the *same molecule*. A leakage
audit that reads test ligands from one distribution and pool ligands from the
other reports an overlap rate that is an artefact of file provenance. Taking
only the identifiers from the benchmark removes that failure mode entirely.

The benchmark's own affinity column is still read, but only to **cross-check**
our parse of PDBbind, never as the training label.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from ..common.units import UnitError, parse_affinity_token

_PDB_ID_RE = re.compile(r"^[0-9a-zA-Z]{4}$")


def _maybe_float(token: str) -> float:
    """Parse a float, returning NaN for the placeholders these files use."""
    try:
        return float(token)
    except (TypeError, ValueError):
        return float("nan")


def _maybe_int(token: str) -> int | None:
    try:
        return int(token)
    except (TypeError, ValueError):
        return None


@dataclass
class ExternalSet:
    name: str
    pdb_ids: list[str]
    source_file: str
    #: optional per-entry reference values, for cross-checking only
    reference: pd.DataFrame = field(default_factory=pd.DataFrame)
    notes: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.pdb_ids)


def load_casf_coreset(path: str | Path, name: str = "CASF-2016-core") -> ExternalSet:
    """Read a CASF ``CoreSet.dat``.

    Columns in the shipped file: ``#code resl year logKa Ka target``.
    ``target`` is CASF's own 5-member cluster id, which is kept because two
    entries in the same CASF cluster are the same protein and must not be split
    across folds.
    """
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"CASF core set index not found: {p}")
    rows: list[dict[str, Any]] = []
    notes: list[str] = []
    for line in p.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 5 or not _PDB_ID_RE.match(parts[0]):
            notes.append(f"unparsed_line:{line[:60]}")
            continue
        entry: dict[str, Any] = {
            "pdb_id": parts[0].lower(),
            "resolution": _maybe_float(parts[1]),
            "release_year": _maybe_int(parts[2]),
            "reference_p_value": _maybe_float(parts[3]),
            "reference_token": parts[4],
            "casf_cluster": parts[5] if len(parts) > 5 else None,
        }
        try:
            parsed = parse_affinity_token(parts[4])
            entry["reference_endpoint"] = parsed["endpoint"]
            entry["reference_p_from_token"] = parsed["p_value"]
            entry["reference_relation"] = parsed["p_relation"]
        except UnitError as exc:
            entry["reference_endpoint"] = None
            entry["reference_p_from_token"] = np.nan
            entry["reference_relation"] = None
            notes.append(f"token_unparsed:{parts[0]}:{exc}")
        rows.append(entry)
    frame = pd.DataFrame(rows)
    return ExternalSet(
        name=name,
        pdb_ids=sorted(frame["pdb_id"].tolist()) if len(frame) else [],
        source_file=str(p),
        reference=frame,
        notes=notes,
    )


def load_pdb_id_list(path: str | Path, name: str = "external") -> ExternalSet:
    """Read a plain list of PDB IDs, one per line, ``#`` comments allowed."""
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"PDB id list not found: {p}")
    ids: list[str] = []
    notes: list[str] = []
    for line in p.read_text(errors="replace").splitlines():
        token = line.split("#", 1)[0].strip().split()[:1]
        if not token:
            continue
        if _PDB_ID_RE.match(token[0]):
            ids.append(token[0].lower())
        else:
            notes.append(f"not_a_pdb_id:{token[0][:20]}")
    return ExternalSet(name=name, pdb_ids=sorted(set(ids)), source_file=str(p), notes=notes)


def resolve_system_ids(external: ExternalSet, systems: pd.DataFrame) -> dict[str, Any]:
    """Map the external PDB IDs onto this dataset's system_ids.

    A PDB ID can map to several systems (several ligand instances). All of them
    are reserved: holding out one ligand of a complex while training on another
    from the same structure is a leak.
    """
    if "pdb_id" not in systems.columns:
        return {
            "system_ids": [],
            "matched_pdb_ids": [],
            "missing_pdb_ids": list(external.pdb_ids),
            "note": "this dataset carries no pdb_id column; nothing could be matched",
        }
    have = systems[["system_id", "pdb_id"]].dropna(subset=["pdb_id"]).copy()
    have["pdb_id"] = have["pdb_id"].astype(str).str.lower()
    wanted = set(external.pdb_ids)
    hit = have[have["pdb_id"].isin(wanted)]
    matched = sorted(set(hit["pdb_id"]))
    return {
        "system_ids": sorted(hit["system_id"].astype(str).tolist()),
        "matched_pdb_ids": matched,
        "missing_pdb_ids": sorted(wanted - set(matched)),
        "n_external_requested": len(wanted),
        "n_matched_pdb_ids": len(matched),
        "n_matched_systems": int(len(hit)),
        "source_file": external.source_file,
        "name": external.name,
    }


def crosscheck_affinities(
    external: ExternalSet, affinity: pd.DataFrame, systems: pd.DataFrame, tolerance: float = 0.15
) -> dict[str, Any]:
    """Compare the benchmark's own affinity column against our PDBbind parse.

    This is a check on *our parser*, not a label source. A disagreement is
    reported, never silently resolved in either direction.
    """
    if external.reference.empty or "pdb_id" not in systems.columns:
        return {"status": "no_reference_available"}
    sys_map = systems[["system_id", "pdb_id"]].dropna(subset=["pdb_id"]).copy()
    sys_map["pdb_id"] = sys_map["pdb_id"].astype(str).str.lower()
    merged = (
        affinity.merge(sys_map, on="system_id", how="inner")
        .merge(
            external.reference[["pdb_id", "reference_p_value", "reference_endpoint"]],
            on="pdb_id",
            how="inner",
        )
    )
    if merged.empty:
        return {"status": "no_overlap", "n_compared": 0}
    merged["delta"] = (merged["value"].astype(float) - merged["reference_p_value"].astype(float)).abs()
    endpoint_match = merged["endpoint"].astype(str) == merged["reference_endpoint"].astype(str)
    disagree = merged[(merged["delta"] > tolerance) | (~endpoint_match)]
    return {
        "status": "ok",
        "tolerance": tolerance,
        "n_compared": int(len(merged)),
        "n_agree": int(len(merged) - len(disagree)),
        "n_disagree": int(len(disagree)),
        "max_abs_delta": float(merged["delta"].max()),
        "median_abs_delta": float(merged["delta"].median()),
        "n_endpoint_mismatch": int((~endpoint_match).sum()),
        "disagreements": disagree[
            ["pdb_id", "endpoint", "value", "reference_endpoint", "reference_p_value", "delta"]
        ]
        .head(20)
        .to_dict(orient="records"),
    }


def load_external(spec: dict[str, Any]) -> ExternalSet | None:
    """Build an :class:`ExternalSet` from a config block.

    Accepted keys (exactly one of the first three):
      ``casf_coreset_file``  path to a CASF ``CoreSet.dat``
      ``pdb_id_file``        path to a plain list
      ``pdb_ids``            an inline list
      ``name``               label for reports
    """
    if not spec:
        return None
    name = str(spec.get("name", "external"))
    given = [k for k in ("casf_coreset_file", "pdb_id_file", "pdb_ids") if spec.get(k)]
    if len(given) > 1:
        raise ValueError(f"external set: give only one of {given}")
    if not given:
        return None
    if spec.get("casf_coreset_file"):
        return load_casf_coreset(spec["casf_coreset_file"], name=name)
    if spec.get("pdb_id_file"):
        return load_pdb_id_list(spec["pdb_id_file"], name=name)
    ids = [str(x).lower() for x in spec["pdb_ids"] if _PDB_ID_RE.match(str(x))]
    return ExternalSet(name=name, pdb_ids=sorted(set(ids)), source_file="inline config")
