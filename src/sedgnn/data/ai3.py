"""AI3 / PLAS (s3://ai3data) MM-PBSA 에너지를 정규 energies 테이블로 읽는다.

AI3 는 에너지를 궤적과 **분리해서** 준다:

    BFE_data/model{0..4}/{BFE,EEL,ENPOLAR,EPB,VDWAALS}.csv
        행 = 복합체(Pdbid), 열 = 프레임 0..39, 파일 = (복제본, 성분)

즉 복제본 5 × 프레임 40 = 200 snapshot 의 **성분별 시계열**이다. 궤적 tar.gz(복합체당
~78 MiB, 전체 1,213 GiB)를 받지 않고 CSV 125 MB 만으로 얻는다.

## 이 모듈이 지키는 것

**라벨이 아니다.** AI3 라이선스 본문이 이 데이터를 "synthetic data"(계산 생성)라고 부르고,
BFE 는 MM-PBSA 계산값이다. 여기서 나온 값은 Feature 로만 쓰고 pKd 라벨은 PDBbind
실험값만 쓴다 (DATA_SPEC: "MM-PBSA 는 계산 점수이며 실험 라벨이 아니다").

**구조와 묶지 않는다.** CSV 열 `0..39` 가 궤적의 어느 프레임인지에 대한 문서를 보지
못했다. 그래서 `traj_id` 에 출처를 박아(`ai3|<pdbid>|model0`) 다른 출처의 프레임과
구조적으로 join 이 불가능하게 하고, `protocol` 에 미검증임을 적어 둔다. 궤적을 받게
되면 그때 대응을 검증하고 나서야 frame 단위로 묶을 수 있다.

**PDB ID 로만 연결하지 않는다.** DATA_SPEC 은 "PDB ID 만으로 연결하지 않는다" 를 요구한다.
한 PDB 에 여러 리간드 instance 가 있으면 system 이 여러 개인데 AI3 는 PDB 단위다.
그런 경우는 **애매한 매핑으로 기록하고 제외**한다(조용히 복제하지 않는다).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import schema

SOURCE_NAME = "ai3"
MODELS = tuple(f"model{i}" for i in range(5))
#: AI3 CSV 이름 -> 우리 스키마 열. AI3 는 MMPBSA.py 관례를 따른다.
COMPONENT_MAP = {
    "VDWAALS": "e_vdw",
    "EEL": "e_elec",
    "EPB": "g_polar",
    "ENPOLAR": "g_nonpolar",
    "BFE": "total_score",
}
PROTOCOL = (
    "AI3/PLAS MM-PBSA (MMPBSA.py); frame index is the CSV column 0..39 of replica "
    "model{0..4}; NOT verified against trajectory coordinates (trajectories not held)"
)
UNITS_RAW = "kcal/mol"


@dataclass
class Ai3EnergyLoader:
    csv_dir: Path
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.csv_dir = Path(self.csv_dir).expanduser()
        if not self.csv_dir.is_dir():
            raise FileNotFoundError(f"AI3 BFE_data directory not found: {self.csv_dir}")

    # ------------------------------------------------------------------ read
    def read_frame_tables(self) -> dict[tuple[str, str], pd.DataFrame]:
        """(replica, component) -> DataFrame indexed by lowercase pdb id."""
        out: dict[tuple[str, str], pd.DataFrame] = {}
        for model in MODELS:
            for raw, col in COMPONENT_MAP.items():
                path = self.csv_dir / model / f"{raw}.csv"
                if not path.exists():
                    raise FileNotFoundError(f"missing AI3 energy table: {path}")
                df = pd.read_csv(path)
                df["pdb_id"] = df["Pdbid"].astype(str).str.lower()
                out[(model, col)] = df.set_index("pdb_id").drop(columns=["Pdbid"])
        return out

    def read_average_table(self) -> pd.DataFrame:
        path = self.csv_dir / "average_energy.csv"
        df = pd.read_csv(path)
        df["pdb_id"] = df["Pdbid"].astype(str).str.lower()
        return df.set_index("pdb_id").drop(columns=["Pdbid"])

    # --------------------------------------------------------------- mapping
    @staticmethod
    def map_systems(systems: pd.DataFrame) -> tuple[dict[str, str], list[dict[str, Any]]]:
        """pdb_id -> system_id, refusing any PDB that maps to more than one system.

        AI3 keys on PDB ID; our system_id also carries the ligand instance. When a
        PDB holds several ligand instances the mapping is ambiguous, and copying
        one energy record onto several systems would invent data.
        """
        audit: list[dict[str, Any]] = []
        counts = systems.groupby(systems["pdb_id"].astype(str).str.lower())["system_id"].apply(list)
        mapping: dict[str, str] = {}
        for pdb, sids in counts.items():
            if len(sids) == 1:
                mapping[pdb] = str(sids[0])
            else:
                audit.append(
                    {
                        "system_id": None,
                        "left_source": SOURCE_NAME,
                        "right_source": "pdbbind",
                        "relation": "pdb_id",
                        "status": "rejected",
                        "reason": f"{pdb}: PDB maps to {len(sids)} ligand instances; "
                        "AI3 is keyed on PDB id only, so the mapping is ambiguous",
                        "n_left": 1,
                        "n_right": len(sids),
                        "n_joined": 0,
                    }
                )
        return mapping, audit

    # ----------------------------------------------------------------- build
    def build_energies(self, systems: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        mapping, audit = self.map_systems(systems)
        tables = self.read_frame_tables()
        probe = tables[(MODELS[0], "total_score")]
        frame_cols = [c for c in probe.columns if str(c).isdigit()]
        frame_idx = np.asarray([int(c) for c in frame_cols], dtype=int)

        available = set(probe.index)
        usable = sorted(set(mapping) & available)
        rows: list[pd.DataFrame] = []
        for model in MODELS:
            block = {}
            for col in COMPONENT_MAP.values():
                sub = tables[(model, col)].loc[usable, frame_cols].to_numpy(dtype=float)
                block[col] = sub.reshape(-1)
            n_frames = len(frame_cols)
            pdbs = np.repeat(np.asarray(usable, dtype=object), n_frames)
            sids = np.asarray([mapping[p] for p in pdbs], dtype=object)
            fidx = np.tile(frame_idx, len(usable))
            # ★ traj_id 는 반드시 schema.traj_id(source, system_id, replica) 다.
            #   pdb_id 를 넣으면 frames 쪽 검증이 거부한다(그게 잘못된 join 을 막는 장치다).
            traj = np.asarray([schema.traj_id(SOURCE_NAME, s, model) for s in sids], dtype=object)
            rows.append(
                pd.DataFrame(
                    {
                        "frame_uid": [f"{t}#{i}" for t, i in zip(traj, fidx)],
                        "traj_id": traj,
                        "system_id": sids,
                        "source": SOURCE_NAME,
                        "replica_id": model,
                        "frame_index": fidx,
                        "level": "frame",
                        **block,
                        "protocol": PROTOCOL,
                        "units_raw": UNITS_RAW,
                        # MM-PBSA without a normal-mode / entropy term
                        "total_includes_entropy": False,
                        "is_synthetic": False,
                    }
                )
            )
        energies = pd.concat(rows, ignore_index=True) if rows else schema.empty_table("frame_energies")

        matched = len(usable)
        audit.append(
            {
                "system_id": None,
                "left_source": SOURCE_NAME,
                "right_source": "pdbbind",
                "relation": "pdb_id",
                "status": "ok",
                "reason": "AI3 energies attached at level='frame' "
                "(5 replicas x 40 frames); NOT aligned to any trajectory",
                "n_left": int(len(available)),
                "n_right": int(len(mapping)),
                "n_joined": int(matched),
            }
        )
        stats = {
            "source": SOURCE_NAME,
            "csv_dir": str(self.csv_dir),
            "n_ai3_complexes": int(len(available)),
            "n_systems_unambiguous": int(len(mapping)),
            "n_matched": matched,
            "n_ambiguous_pdbs": int(sum(1 for a in audit if a["status"] == "rejected")),
            "n_replicas": len(MODELS),
            "n_frames_per_replica": len(frame_cols),
            "n_energy_rows": int(len(energies)),
            "level": "frame",
            "aligned_to_trajectory": False,
            "protocol": PROTOCOL,
            "components": COMPONENT_MAP,
            "units_raw": UNITS_RAW,
            "label_use": "FEATURE ONLY — MM-PBSA is a computed score, never an experimental label",
        }
        return schema.conform(energies, "frame_energies"), pd.DataFrame(audit), stats

    # --------------------------------------------------------------- checks
    def self_check(self, energies: pd.DataFrame) -> dict[str, Any]:
        """Internal consistency the data itself can prove.

        Two things are checkable without any external reference: the four
        components must sum to the total, and the mean over all 200 frames must
        reproduce the published average table. Both held exactly on download, so
        a failure here means the files changed or the reshape is wrong.
        """
        comp = energies[["e_vdw", "e_elec", "g_polar", "g_nonpolar"]].to_numpy(dtype=float).sum(axis=1)
        diff = np.abs(comp - energies["total_score"].to_numpy(dtype=float))
        out = {
            "component_sum_vs_total": {
                "max_abs_diff": float(np.nanmax(diff)) if diff.size else float("nan"),
                "n_over_0.01": int(np.nansum(diff > 0.01)),
                "n_cells": int(diff.size),
            }
        }
        try:
            avg = self.read_average_table()
            per_sys = energies.groupby("system_id")["total_score"].mean()
            pdb_of = (
                energies.drop_duplicates("system_id")
                .assign(pdb=lambda d: d["traj_id"].str.split("|").str[1])
                .set_index("system_id")["pdb"]
            )
            ref = avg.loc[pdb_of.reindex(per_sys.index).to_numpy(), "DELTA_TOTAL"].to_numpy()
            d = np.abs(per_sys.to_numpy() - ref)
            out["mean_vs_published_average"] = {
                "max_abs_diff": float(np.nanmax(d)),
                "median_abs_diff": float(np.nanmedian(d)),
                "n_compared": int(d.size),
            }
        except Exception as exc:  # 검증 실패가 적재를 막지는 않되 기록은 남긴다
            out["mean_vs_published_average"] = {"status": f"failed:{type(exc).__name__}: {exc}"}
        return out
