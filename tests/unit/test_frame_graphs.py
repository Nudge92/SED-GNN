"""프레임 그래프 빌더 — 프레임을 **실제로 다르게** 만드는지, 선택이 결정적인지.

★ 가장 위험한 실패: 프레임을 읽지 못해 같은 좌표로 6개를 만들어도 학습은 그냥
돌아간다. 그러면 "프레임은 도움이 안 된다"가 아니라 **프레임을 쓰지도 않은 것**이다.
그래서 빌더가 '전부 동일'을 거부하는지 심어서 확인한다.
"""
from __future__ import annotations

import gzip
import pathlib

import numpy as np
import pytest

from sedgnn.features.frame_graphs import (
    FrameGraphConfig,
    build_system_frame_graphs,
    check_cache_names,
    frame_path,
    select_frame_indices,
)

# --------------------------------------------------------------- 프레임 선택


def test_selection_is_evenly_spaced_and_includes_both_ends():
    assert select_frame_indices(40, 6) == [0, 8, 16, 23, 31, 39]
    assert select_frame_indices(40, 1) == [0]
    assert select_frame_indices(40, 2) == [0, 39]
    assert select_frame_indices(40, 40) == list(range(40))


def test_selection_is_deterministic():
    """두 번 불러도 같아야 한다 — 무작위면 같은 설정의 두 실행이 모델과 무관한
    이유로 달라진다."""
    assert select_frame_indices(37, 5) == select_frame_indices(37, 5)


@pytest.mark.parametrize("n,k", [(10, 11), (5, 0), (0, 3)])
def test_impossible_selection_is_refused(n, k):
    with pytest.raises(ValueError):
        select_frame_indices(n, k)


def test_cache_name_collision_is_refused():
    with pytest.raises(ValueError, match="충돌"):
        check_cache_names(["a:1:X&Y", "a:1:X Y"])   # safe_name 이 둘 다 같은 이름을 준다
    check_cache_names(["a:1:X", "a:1:Y"])           # 충돌 없으면 통과


def test_frame_path_is_zero_padded_and_sorts():
    paths = [frame_path("/tmp", "s:1:L", i).name for i in (0, 8, 16, 39)]
    assert paths == sorted(paths), f"정렬이 깨진다: {paths}"


# --------------------------------------------------------------- 궤적에서 빌드

HEADER = "REMARK synthetic trajectory for tests\n"


def _atom_line(rec, serial, name, resname, chain, resseq, xyz, element) -> str:
    """PDB 고정폭 한 줄. ★ 열 위치를 맞추는 것이 핵심이다 — 파서는
    `line[17:20]` 에서 잔기명을 읽으므로 한 칸만 밀려도 리간드 'LIG' 를 못 찾는다
    (이 테스트를 쓰면서 실제로 그렇게 틀렸다)."""
    return (
        f"{rec:<6s}{serial:5d} {name:<4s}"      # 1-6 기록 · 7-11 번호 · 13-16 원자명
        f" {resname:>3s} {chain:1s}{resseq:4d}    "   # 17 altLoc · 18-20 잔기 · 22 사슬 · 23-26 번호
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"    # 31-54 좌표
        f"  1.00  0.00          {element:>2s}\n"      # 55-66 점유/B · 77-78 원소
    )


def _pdb_frames(n_frames: int, n_res: int = 12, jitter: float = 0.0, seed: int = 0) -> str:
    """최소한의 다중 MODEL PDB. 단백질 잔기 n_res 개 + LIG 3원자.

    `jitter=0` 이면 모든 프레임이 **좌표까지 동일**하다 → 빌더가 거부해야 한다.
    """
    rng = np.random.default_rng(seed)
    base_prot = np.stack([
        np.array([2.0 + 0.3 * i, 0.5 * (i % 3), 0.2 * i]) for i in range(n_res * 4)
    ])
    base_lig = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [0.0, 1.4, 0.0]])
    out = [HEADER]
    for f in range(n_frames):
        out.append(f"MODEL     {f + 1}\n")
        shift = rng.normal(scale=jitter, size=base_prot.shape) if jitter else 0.0
        prot = base_prot + shift
        serial = 1
        for i, xyz in enumerate(prot):
            res = i // 4 + 1
            name = ["N", "CA", "C", "O"][i % 4]
            out.append(_atom_line("ATOM", serial, name, "ALA", "A", res, xyz, name[0]))
            serial += 1
        for i, xyz in enumerate(base_lig):
            out.append(_atom_line("HETATM", serial, f"C{i + 1}", "LIG", "B", 901, xyz, "C"))
            serial += 1
        out.append("ENDMDL\n")
    return "".join(out)


def _write(tmp_path: pathlib.Path, text: str, name: str = "t_model0.pdb.gz") -> pathlib.Path:
    p = tmp_path / name
    with gzip.open(p, "wt") as fh:
        fh.write(text)
    return p


def test_identical_frames_are_refused(tmp_path):
    """★ 양성 대조: 좌표가 같은 프레임만 주면 멈춰야 한다."""
    p = _write(tmp_path, _pdb_frames(6, jitter=0.0))
    with pytest.raises(ValueError, match="전부 동일"):
        build_system_frame_graphs(p, FrameGraphConfig(n_frames=6))


def test_moving_frames_give_different_graphs(tmp_path):
    """흔들리는 좌표를 주면 프레임마다 다른 그래프가 나와야 한다."""
    p = _write(tmp_path, _pdb_frames(8, jitter=0.35, seed=1))
    graphs, report = build_system_frame_graphs(p, FrameGraphConfig(n_frames=4))
    assert len(graphs) == 4
    assert report["frame_indices"] == [0, 2, 5, 7]
    assert report["frames_identical"] is False
    # 에지 특징이 프레임마다 달라야 한다 (좌표가 다르므로 거리가 다르다)
    sizes = {g["edge_features"].shape for g in graphs}
    feats = [g["edge_features"] for g in graphs]
    differ = len(sizes) > 1 or not all(
        feats[0].shape == f.shape and np.allclose(feats[0], f) for f in feats[1:]
    )
    assert differ, "좌표를 흔들었는데 그래프가 같다"


def test_asking_for_more_frames_than_exist_is_refused(tmp_path):
    p = _write(tmp_path, _pdb_frames(3, jitter=0.3))
    with pytest.raises(ValueError, match="frames"):
        build_system_frame_graphs(p, FrameGraphConfig(n_frames=6))
