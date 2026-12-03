"""Adapter for the synthetic fixture directory. Test plumbing only."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from ...common.io import read_parquet, safe_name
from ...features.md import NpzTrajectoryReader, Topology, topology_from_npz
from ..synthetic import SYNTHETIC_SOURCE
from .base import register_adapter


@dataclass
class SyntheticAdapter:
    root: Path
    name: str = SYNTHETIC_SOURCE

    def __post_init__(self) -> None:
        self.root = Path(self.root).expanduser()
        if not (self.root / "systems.parquet").exists():
            raise FileNotFoundError(
                f"no synthetic fixture at {self.root}; run `python -m sedgnn make-fixture` first"
            )
        self._side = read_parquet(self.root / "systems_side.parquet").set_index("system_id")

    def build_tables(self, limit: int | None = None) -> dict[str, pd.DataFrame]:
        tables: dict[str, pd.DataFrame] = {}
        for name in ("systems", "affinity", "trajectories", "frames", "frame_energies"):
            tables[name] = read_parquet(self.root / f"{name}.parquet")
        tables["systems_side"] = read_parquet(self.root / "systems_side.parquet")
        if limit is not None:
            keep = set(tables["systems"]["system_id"].head(limit))
            for name, df in tables.items():
                if "system_id" in df.columns:
                    tables[name] = df[df["system_id"].isin(keep)].reset_index(drop=True)
        return tables

    def load_topology(self, system_row: pd.Series) -> Topology:
        sid = str(system_row["system_id"])
        rel = str(self._side.loc[sid, "topology_path"])
        return topology_from_npz(self.root / rel)

    def trajectory_readers(
        self, system_id: str, trajectories: pd.DataFrame
    ) -> Iterator[tuple[str, str, Any]]:
        rows = trajectories[trajectories["system_id"] == system_id]
        for row in rows.itertuples(index=False):
            path = self.root / str(row.path)
            if not path.exists():
                path = self.root / "traj" / f"{safe_name(row.traj_id)}.npz"
            yield str(row.traj_id), str(row.replica_id), NpzTrajectoryReader(path)


register_adapter(SYNTHETIC_SOURCE, SyntheticAdapter)
