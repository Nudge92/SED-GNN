"""복제본을 여러 개 등록할 수 있는지 — 그리고 한 개씩 부르면 앞의 것이 사라지는지.

왜 이 테스트가 있나: `attach-trajectories` 는 `trajectories.parquet` 를 **덮어쓴다**.
예전 판은 `--replica` 를 하나만 받았으므로, 복제본을 더 받은 뒤 `--replica model1` 로
한 번 더 부르면 **model0 의 2,580행이 조용히 사라진다.** 아무것도 실패하지 않고,
`between_replica_std` 는 여전히 전량 결측으로 남는다(복제본이 1개로 보이므로).
그래서 "복제본을 더 받았는데도 열이 결측" 이라는 틀린 결론이 나온다.

★ 메타데이터 주의: cli 는 등록 시 `n_frames = 40` 을 **상수로** 쓴다(실제 AI3 파일이
전부 40프레임이라서). 이 테스트의 합성 파일은 프레임이 2개뿐이므로 frames 표의 행 수는
실제 프레임 수가 아니다. 그래서 이 테스트는 **궤적 등록 여부만** 검사한다.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import pandas as pd
import pytest
import yaml

from sedgnn.cli import main
from sedgnn.common.io import read_parquet
from sedgnn.data import schema

PDB = "zzzz"
N_LIG_HEAVY = 6
N_RES = 4


def _atom(serial: int, name: str, resname: str, resseq: int, xyz, element: str, het=False) -> str:
    rec = "HETATM" if het else "ATOM  "
    x, y, z = xyz
    return (f"{rec}{serial:5d} {name:<4s}{resname:>4s}  {resseq:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2s}\n")


def _write_traj(path: Path, n_models: int = 2) -> None:
    """단백질 중원자 12개 + LIG 중원자 6개. 리간드를 4 Å 안에 놓아 결합 판정을 통과시킨다."""
    lines = []
    for m in range(n_models):
        lines.append(f"MODEL     {21 + m:4d}\n")
        serial = 1
        for r in range(N_RES):
            for k, nm in enumerate(("N", "CA", "C")):
                lines.append(_atom(serial, nm, "GLY", r + 1,
                                   (float(r) * 1.5, float(k) * 1.2, 0.0), nm[0]))
                serial += 1
        for i in range(N_LIG_HEAVY):
            lines.append(_atom(serial, f"C{i}", "LIG", 900,
                               (float(i) * 1.4, 1.0, 2.6), "C", het=True))
            serial += 1
        lines.append("ENDMDL\n")
    with gzip.open(path, "wt") as fh:
        fh.writelines(lines)


def _setup(tmp: Path, replicas: tuple[str, ...]) -> tuple[Path, Path]:
    proc = tmp / "processed"; proc.mkdir(parents=True)
    traj = tmp / "traj"; traj.mkdir()
    for r in replicas:
        _write_traj(traj / f"{PDB}_{r}.pdb.gz")

    row = {c: None for c in schema.empty_table("systems").columns}
    row.update({
        "system_id": f"pdbbind:{PDB}:LIG", "source": "pdbbind", "source_version": "v2020",
        "pdb_id": PDB, "protein_n_residues": N_RES, "ligand_comp_id": "LIG",
        "ligand_n_heavy_atoms": N_LIG_HEAVY, "is_synthetic": False,
    })
    systems = schema.conform(pd.DataFrame([row]), "systems")
    systems.to_parquet(proc / "systems.parquet", index=False)

    cfg = {"run": {"seed": 0},
           "dataset": {"name": "rtest", "source": "pdbbind"},
           "paths": {"data": str(tmp / "data"), "artifacts": str(tmp / "art"),
                     "processed": str(proc), "features": str(tmp / "feat"),
                     "splits": str(tmp / "splits"), "models": str(tmp / "models"),
                     "reports": str(tmp / "reports"), "logs": str(tmp / "logs")},
           "md": {"trajectory_root": str(traj)}}
    cfg_path = tmp / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    return cfg_path, proc


def test_comma_separated_replicas_are_all_registered(tmp_path: Path) -> None:
    cfg, proc = _setup(tmp_path, ("model0", "model1", "model2"))
    rc = main(["attach-trajectories", "--config", str(cfg), "--replica", "model0,model1,model2"])
    assert rc == 0
    trajs = read_parquet(proc / "trajectories.parquet")
    assert sorted(trajs.replica_id) == ["model0", "model1", "model2"], trajs.to_dict("records")
    # traj_id 가 복제본마다 달라야 한다 (같으면 프레임이 서로 덮어쓴다)
    assert trajs.traj_id.nunique() == 3


def test_digits_are_accepted_and_duplicates_refused(tmp_path: Path) -> None:
    cfg, proc = _setup(tmp_path, ("model0", "model1"))
    assert main(["attach-trajectories", "--config", str(cfg), "--replica", "0,1"]) == 0
    assert sorted(read_parquet(proc / "trajectories.parquet").replica_id) == ["model0", "model1"]
    with pytest.raises(SystemExit):
        main(["attach-trajectories", "--config", str(cfg), "--replica", "model0,model0"])


def test_calling_once_per_replica_loses_the_earlier_one(tmp_path: Path) -> None:
    """★ 이것이 고치기 전의 동작이다. 덮어쓰기가 사라지면 이 테스트가 실패한다."""
    cfg, proc = _setup(tmp_path, ("model0", "model1"))
    main(["attach-trajectories", "--config", str(cfg), "--replica", "model0"])
    main(["attach-trajectories", "--config", str(cfg), "--replica", "model1"])
    trajs = read_parquet(proc / "trajectories.parquet")
    assert sorted(trajs.replica_id) == ["model1"], (
        "순차 호출이 누적된다면 이 테스트를 지우고 문서를 고쳐야 한다")


def test_limitation_text_follows_the_actual_replica_count(tmp_path: Path) -> None:
    """고정 문구였다면 복제본 3개를 넣어도 '1개만 받았다' 가 남는다."""
    from sedgnn.common.io import read_json
    cfg, proc = _setup(tmp_path, ("model0", "model1", "model2"))
    main(["attach-trajectories", "--config", str(cfg), "--replica", "model0,model1,model2"])
    lim = read_json(proc / "ai3_trajectory_report.json")["stats"]["limitation"]
    assert "복제본 3개" in lim and "자유도 2" in lim, lim
    assert "1개만 받았다" not in lim
