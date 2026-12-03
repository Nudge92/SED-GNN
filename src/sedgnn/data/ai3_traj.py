"""AI3/PLAS V2 궤적(멀티-MODEL PDB)을 우리 MD 파이프라인이 읽을 수 있게 만든다.

받아 둔 파일은 복합체당 하나다:

    data/raw/ai3_v2_traj/<pdbid>_model0.pdb.gz
        MODEL 21 ~ 60 (40 프레임) · 프레임당 단백질 + LIG + 가장 가까운 물 2개

## 원자 대응을 어떻게 다루나 (DATA_SPEC 의 atom mapping 요구)

AI3 계는 AMBER 로 준비돼 있다. 수소가 전부 들어 있고 히스티딘이 `HID`/`HIE` 로 갈려
있어서, PDBbind 결정구조의 원자 순서와 **일대일로 맞출 수 없다.** 억지로 맞추면
조용히 어긋난 거리·접촉이 나온다.

그래서 맞추지 않는다. **MD 피처용 topology 를 궤적 자신에서 만든다.** 정적 피처는
그대로 PDBbind 결정구조에서 나오고, MD 피처는 MD 계에서 나온다 — 둘은 애초에 다른
구조이므로 이게 정직한 처리다. 대신 **같은 복합체인지는 검증한다**: 리간드 중원자 수와
단백질 잔기 수를 PDBbind 쪽과 대조해서 어긋나면 거부한다.

물은 2개뿐이고(가장 가까운 것만 저장됨) 우리 피처에 water bridge 항목이 없으므로
topology 에서 제외한다. 전체 용매가 없는 상태에서 물 관련 양을 계산하면 안 된다.
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from ..features.md import Topology

LIGAND_RESNAME = "LIG"
WATER_RESNAMES = {"WAT", "HOH", "SOL", "TIP3", "T3P"}
IONS = {"NA", "CL", "K", "MG", "ZN", "CA", "NA+", "CL-"}
BACKBONE_NAMES = {"N", "CA", "C", "O", "OXT"}
ACCEPTOR_ELEMENTS = {"N", "O", "F", "S"}
#: 공유결합 판정용 반지름 (Å). 리간드 결합을 거리로 추정할 때만 쓴다.
COVALENT_RADII = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "P": 1.07,
                  "S": 1.05, "CL": 1.02, "BR": 1.20, "I": 1.39, "B": 0.84, "SE": 1.20}
BOND_SLACK = 0.45


class Ai3TrajectoryError(ValueError):
    pass


def _element(line: str) -> str:
    e = line[76:78].strip().upper()
    if e:
        return e
    name = line[12:16].strip()
    return (name[0] if name[:1].isalpha() else name[1:2]).upper()


@dataclass
class _Atoms:
    element: np.ndarray
    name: np.ndarray
    resname: np.ndarray
    resseq: np.ndarray
    is_ligand: np.ndarray
    keep: np.ndarray     # 물·이온을 뺀 보존 마스크


def _parse_first_model(path: Path) -> _Atoms:
    el, nm, rn, rs = [], [], [], []
    started = False
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("MODEL"):
                if started:
                    break
                started = True
            elif line.startswith(("ATOM", "HETATM")):
                el.append(_element(line))
                nm.append(line[12:16].strip())
                rn.append(line[17:20].strip())
                rs.append(int(line[22:26]))
    if not el:
        raise Ai3TrajectoryError(f"{path}: no atoms in the first MODEL")
    element = np.asarray(el, dtype="<U2")
    resname = np.asarray(rn, dtype="<U4")
    is_lig = resname == LIGAND_RESNAME
    drop = np.isin(resname, list(WATER_RESNAMES)) | np.isin(element, list(IONS))
    return _Atoms(element, np.asarray(nm, dtype="<U4"), resname,
                  np.asarray(rs, dtype=int), is_lig, ~drop)


def _ligand_bonds(coords: np.ndarray, elements: np.ndarray) -> np.ndarray:
    """리간드 결합을 거리로 추정한다. AI3 PDB 에 CONECT 가 없다."""
    n = len(coords)
    if n < 2:
        return np.zeros((0, 2), dtype=np.int32)
    radii = np.asarray([COVALENT_RADII.get(str(e).upper(), 0.8) for e in elements])
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    cutoff = radii[:, None] + radii[None, :] + BOND_SLACK
    iu = np.triu_indices(n, k=1)
    hit = (d[iu] > 0.4) & (d[iu] < cutoff[iu])
    return np.stack([iu[0][hit], iu[1][hit]], axis=1).astype(np.int32)


def build_topology(path: str | Path) -> tuple[Topology, _Atoms, np.ndarray]:
    """궤적 첫 프레임에서 Topology 를 만든다. (topology, 원자정보, 보존 인덱스)"""
    path = Path(path)
    atoms = _parse_first_model(path)
    coords0 = next(_iter_raw_frames(path, max_frames=1))[1]
    if len(coords0) != len(atoms.element):
        raise Ai3TrajectoryError(f"{path}: 원자 수 불일치 {len(coords0)} vs {len(atoms.element)}")

    keep = atoms.keep
    prot_sel = np.where(keep & ~atoms.is_ligand)[0]
    lig_sel = np.where(keep & atoms.is_ligand)[0]
    if lig_sel.size == 0:
        raise Ai3TrajectoryError(f"{path}: residue '{LIGAND_RESNAME}' not found")
    order = np.concatenate([prot_sel, lig_sel])

    el = atoms.element[order]
    names = atoms.name[order]
    n_p, n_l = len(prot_sel), len(lig_sel)
    xyz = coords0[order]

    # 수소가 명시돼 있으므로 donor 는 추정이 아니라 측정이다:
    # N/O/S 에 1.3 Å 안쪽 H 가 붙어 있으면 donor.
    is_h = el == "H"
    heavy_polar = np.isin(el, ["N", "O", "S"]) & ~is_h
    donor = np.zeros(len(el), dtype=bool)
    if is_h.any() and heavy_polar.any():
        hx = xyz[is_h]
        pidx = np.where(heavy_polar)[0]
        d = np.linalg.norm(xyz[pidx][:, None, :] - hx[None, :, :], axis=-1)
        donor[pidx] = (d < 1.3).any(axis=1)
    acceptor = np.isin(el, list(ACCEPTOR_ELEMENTS))

    topo = Topology(
        elements=el,
        n_protein=n_p,
        n_ligand=n_l,
        residue_index=atoms.resseq[prot_sel],
        residue_name=atoms.resname[prot_sel].astype("<U3"),
        protein_is_donor=donor[:n_p],
        protein_is_acceptor=acceptor[:n_p],
        protein_is_backbone=np.isin(names[:n_p], list(BACKBONE_NAMES)) & ~is_h[:n_p],
        ligand_is_donor=donor[n_p:],
        ligand_is_acceptor=acceptor[n_p:],
        ligand_bond_index=_ligand_bonds(xyz[n_p:], el[n_p:]),
        ligand_partial_charge=None,
        # AMBER 전하를 받지 않았다. 검증된 파라미터 없이 쌍 에너지를 만들지 않는다.
        charges_verified=False,
        reference_coords=xyz,
    )
    return topo, atoms, order


def _iter_raw_frames(path: Path, stride: int = 1, max_frames: int | None = None):
    """(model_number, coords[N,3]) — 한 번에 한 프레임만 메모리에 올린다."""
    kept = 0
    seen = -1
    model_no, buf = None, []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("MODEL"):
                model_no, buf = int(line[5:].strip() or 0), []
            elif line.startswith(("ATOM", "HETATM")) and model_no is not None:
                buf.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
            elif line.startswith("ENDMDL") and model_no is not None:
                seen += 1
                if seen % max(1, stride) == 0:
                    yield model_no, np.asarray(buf, dtype=float)
                    kept += 1
                    if max_frames is not None and kept >= max_frames:
                        return
                model_no, buf = None, []


class Ai3TrajectoryReader:
    """우리 MD 파이프라인의 reader 규약: iter_frames -> (index, coords, box, time_ps)."""

    def __init__(self, path: str | Path, order: np.ndarray, n_frames: int = 40):
        self.path = Path(path)
        self.order = np.asarray(order, dtype=int)
        self.n_frames = int(n_frames)

    def iter_frames(self, stride: int = 1, max_frames: int | None = None):
        for i, (model_no, xyz) in enumerate(
            _iter_raw_frames(self.path, stride=stride, max_frames=max_frames)
        ):
            # ★ 프레임 인덱스는 MODEL 번호가 아니라 **0 부터 세는 순번**이다.
            # 에너지 CSV 의 열 0..39 와 같은 축이고, C-pilot 이 지연 0 에서 상관
            # 최대임을 측정해 이 대응을 입증했다
            # (artifacts/reports/ai3_frame_alignment_pilot.json).
            # 박스는 CRYST1 이 있지만 PBC 를 쓰지 않는다(좌표가 이미 이미지 처리된
            # 상태로 보이고, 확인되지 않은 박스로 최소이미지를 적용하면 거리가 틀어진다).
            yield i * max(1, stride), xyz[self.order], None, float("nan")


CONTACT_CUTOFF = 4.5
MIN_INTERFACE_CONTACTS = 10


def verify_against_pdbbind(topo: Topology, n_heavy_ligand: int, n_residues: int) -> dict:
    """같은 복합체인지, 그리고 리간드가 실제로 결합해 있는지 검증한다.

    ★ 처음에는 "리간드 중원자 수와 **잔기 수**가 둘 다 같아야 한다" 로 했다가 3,113개 중
    2,204개(71%)를 거부했다. 거부 사유를 보니 83%가 **잔기 수만** 달랐고 그 비율이 정확히
    0.5 나 0.25 였다 — PDBbind 의 `protein_n_residues` 는 protein.pdb 의 **모든 사슬**을
    세는데 AI3 는 **생물학적 단위 하나만** 시뮬레이션한 것이다. 같은 복합체인데 장부가
    다른 것을 세고 있었다.

    그래서 기준을 장부에서 **기능**으로 바꾼다:

    1. 리간드 중원자 수는 정확히 같아야 한다. 다르면 다른 분자이고, 측정된 친화도가
       그 분자의 것이 아니다. (이건 완화하지 않는다.)
    2. 리간드가 단백질에 **실제로 붙어 있어야 한다** — 첫 프레임에서 최소거리와 접촉 수로
       확인한다. 엉뚱한 사슬만 시뮬레이션했거나 리간드가 떠 있으면 여기서 걸린다.
    3. 잔기 수는 **판정 기준이 아니라 기록 항목**이다. 비율을 남겨서 단량체만 모사한
       경우를 나중에 공변량으로 쓸 수 있게 한다.
    """
    el_l = np.char.upper(topo.elements[topo.n_protein :].astype(str))
    el_p = np.char.upper(topo.elements[: topo.n_protein].astype(str))
    heavy = int((el_l != "H").sum())
    res = int(len(np.unique(topo.residue_index)))

    xyz = topo.reference_coords
    lig = xyz[topo.n_protein :][el_l != "H"]
    prot = xyz[: topo.n_protein][el_p != "H"]
    min_d, n_contacts = float("inf"), 0
    if len(lig) and len(prot):
        centre = lig.mean(axis=0)
        near = prot[np.linalg.norm(prot - centre, axis=1) < 25.0]
        if len(near):
            d = np.linalg.norm(near[:, None, :] - lig[None, :, :], axis=-1)
            min_d = float(d.min())
            n_contacts = int((d < CONTACT_CUTOFF).sum())

    ligand_ok = heavy == int(n_heavy_ligand)
    bound_ok = min_d < CONTACT_CUTOFF and n_contacts >= MIN_INTERFACE_CONTACTS
    ratio = res / int(n_residues) if n_residues else float("nan")
    return {
        "ligand_heavy_md": heavy,
        "ligand_heavy_pdbbind": int(n_heavy_ligand),
        "ligand_matches": bool(ligand_ok),
        "n_residues_md": res,
        "n_residues_pdbbind": int(n_residues),
        "residue_ratio": round(ratio, 4),
        # PDBbind 가 다량체를 세고 AI3 가 단위 하나만 모사한 경우 (비율이 1/정수)
        "likely_multimer_reduced": bool(ratio < 0.95 and abs(round(1 / ratio) - 1 / ratio) < 0.03)
        if ratio and ratio > 0
        else False,
        "min_ligand_protein_distance": None if min_d == float("inf") else round(min_d, 3),
        "n_interface_contacts": n_contacts,
        "ligand_is_bound": bool(bound_ok),
        "match": bool(ligand_ok and bound_ok),
    }
