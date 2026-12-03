"""Atomic, resumable IO helpers.

Every writer here writes to a temporary file in the destination directory and
then renames it into place, so an interrupted run never leaves a half-written
Parquet/NPZ/JSON file that a later stage would silently read.
"""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from .hashing import stable_json


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


@contextmanager
def atomic_path(target: str | Path, suffix: str = "") -> Iterator[Path]:
    """Yield a temporary path in the target's directory, then rename it."""
    target = Path(target)
    ensure_dir(target.parent)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=suffix)
    os.close(fd)
    tmp_path = Path(tmp)
    try:
        yield tmp_path
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def write_parquet(df: pd.DataFrame, target: str | Path) -> Path:
    target = Path(target)
    with atomic_path(target, suffix=".parquet") as tmp:
        df.to_parquet(tmp, index=False)
    return target


def read_parquet(target: str | Path) -> pd.DataFrame:
    return pd.read_parquet(Path(target))


def write_json(obj: Any, target: str | Path, indent: int = 2) -> Path:
    target = Path(target)
    with atomic_path(target, suffix=".json") as tmp:
        tmp.write_text(json.dumps(obj, indent=indent, sort_keys=True, default=_json_default), encoding="utf-8")
    return target


def _json_default(o: Any) -> Any:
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


def read_json(target: str | Path) -> Any:
    return json.loads(Path(target).read_text(encoding="utf-8"))


def write_npz(target: str | Path, **arrays: np.ndarray) -> Path:
    target = Path(target)
    with atomic_path(target, suffix=".npz") as tmp:
        np.savez_compressed(tmp, **arrays)
        # np.savez appends .npz when the path has no .npz suffix; our tmp has it.
    return target


def read_npz(target: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(target), allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def write_text(text: str, target: str | Path) -> Path:
    target = Path(target)
    with atomic_path(target, suffix=".txt") as tmp:
        tmp.write_text(text, encoding="utf-8")
    return target


def append_jsonl(record: dict[str, Any], target: str | Path) -> None:
    """Append one JSON record. Used for per-system error logs (resumability)."""
    target = Path(target)
    ensure_dir(target.parent)
    with open(target, "a", encoding="utf-8") as fh:
        fh.write(stable_json(record) + "\n")


def read_jsonl(target: str | Path) -> list[dict[str, Any]]:
    target = Path(target)
    if not target.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def safe_name(name: str) -> str:
    """Filesystem-safe rendering of an id that may contain '|' or '/'."""
    out = []
    for ch in str(name):
        out.append(ch if (ch.isalnum() or ch in "-_.") else "__" if ch in "|/" else "_")
    return "".join(out)
