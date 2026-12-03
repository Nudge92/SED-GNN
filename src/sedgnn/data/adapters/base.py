"""Adapter interface. One adapter per data source.

An adapter turns a source on disk into the canonical tables of
``sedgnn.data.schema`` and knows how to materialise a system's topology and
trajectory readers. It never invents a field name or a remote path: when a file
is absent the adapter records the exclusion reason and returns nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Protocol, runtime_checkable

import pandas as pd

from ...features.md import Topology, TrajectoryReader


@runtime_checkable
class SourceAdapter(Protocol):
    name: str
    root: Path

    def build_tables(self, limit: int | None = None) -> dict[str, pd.DataFrame]:
        """Return canonical tables for this source."""

    def load_topology(self, system_row: pd.Series) -> Topology:
        """Materialise the static topology and reference coordinates."""

    def trajectory_readers(
        self, system_id: str, trajectories: pd.DataFrame
    ) -> Iterator[tuple[str, str, TrajectoryReader]]:
        """Yield (traj_id, replica_id, reader). Empty when the source has no MD."""


_REGISTRY: dict[str, Any] = {}


def register_adapter(name: str, factory: Any) -> None:
    _REGISTRY[name] = factory


def get_adapter(name: str, **kwargs: Any) -> SourceAdapter:
    if name not in _REGISTRY:
        raise KeyError(f"no adapter registered for source {name!r}; have {sorted(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)


def available_adapters() -> list[str]:
    return sorted(_REGISTRY)
