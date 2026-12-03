"""Deterministic hashing used for identity, manifests and leakage audits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def stable_json(obj: Any) -> str:
    """JSON with sorted keys and no insignificant whitespace."""

    def _default(o: Any) -> Any:
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        if isinstance(o, (set, frozenset)):
            return sorted(o)
        raise TypeError(f"not JSON serialisable: {type(o)}")

    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default)


def sha256_obj(obj: Any) -> str:
    return sha256_text(stable_json(obj))


def sha256_array(arr: np.ndarray) -> str:
    """Hash of array dtype, shape and bytes (C-contiguous)."""
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def sequence_hash(sequence: str) -> str:
    """Hash a protein sequence after upper-casing and stripping whitespace."""
    cleaned = "".join(sequence.split()).upper()
    return sha256_text(cleaned)


def topology_hash(elements: Iterable[str], bonds: Iterable[tuple[int, int]]) -> str:
    """Order-sensitive topology hash.

    Atom order matters: two files that list the same atoms in a different order
    are a different topology for the purpose of joining frames to energies
    (AGENTS.md section 4 join contract).
    """
    elems = list(elements)
    bond_list = sorted((int(a), int(b)) for a, b in bonds)
    return sha256_obj({"elements": elems, "bonds": bond_list})
