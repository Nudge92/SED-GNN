"""복제본끼리 원자 순서가 같은가 — 같지 않으면 원자 대응을 복제본마다 다시 해야 한다.

왜 필요한가: `build-dynamic-nodes` 는 **첫 복제본**(`grp["path"].iloc[0]`)에서만
AI3 토폴로지를 만들어 PDBbind 와 원자를 잇고, 그 대응을 **모든 복제본의 pair 표**에
그대로 쓴다. 복제본 간 원자 순서가 다르면 MD 통계가 **엉뚱한 원자에 조용히 붙는다**
(두 출처 사이에서 이미 겪은 문제 — 색인 순서 일치율 0.9%).

  python scripts/check_replica_atom_order.py --n 200
"""
from __future__ import annotations
import argparse, pathlib, random
import numpy as np

from sedgnn.data.ai3_traj import _parse_first_model  # noqa: PLC2701


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/ai3_v2_traj")
    ap.add_argument("--replicas", default="model0,model1,model2")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    root = pathlib.Path(a.root)
    reps = a.replicas.split(",")
    base = reps[0]
    pdbs = sorted(p.name.removesuffix(f"_{base}.pdb.gz") for p in root.glob(f"*_{base}.pdb.gz"))
    have = [p for p in pdbs if all((root / f"{p}_{r}.pdb.gz").exists() for r in reps)]
    random.Random(a.seed).shuffle(have)
    sample = have[: a.n]
    print(f"복제본 {reps} 를 모두 가진 복합체 {len(have):,}개 중 {len(sample)}개 표본")

    same_all, diff_n, diff_order, diff_lig = 0, [], [], []
    for pdb in sample:
        arrs = {}
        for r in reps:
            at = _parse_first_model(root / f"{pdb}_{r}.pdb.gz")
            arrs[r] = at
        ref = arrs[base]
        ok = True
        for r in reps[1:]:
            o = arrs[r]
            if len(o.element) != len(ref.element):
                diff_n.append((pdb, r, len(ref.element), len(o.element))); ok = False; continue
            # ★ 원소만 비교하면 우연히 같을 수 있다. 원자 이름·잔기명·잔기번호까지 본다.
            fields_same = (
                np.array_equal(o.element, ref.element)
                and np.array_equal(o.name, ref.name)
                and np.array_equal(o.resname, ref.resname)
                and np.array_equal(o.resseq, ref.resseq)
            )
            if not fields_same:
                diff_order.append((pdb, r)); ok = False
            lr = ref.element[ref.is_ligand]; lo = o.element[o.is_ligand]
            if len(lr) != len(lo) or not np.array_equal(lr, lo):
                diff_lig.append((pdb, r)); ok = False
        same_all += int(ok)

    print(f"\n전 복제본 원자 순서 일치: **{same_all}/{len(sample)}**")
    print(f"  원자 수 자체 다름      : {len(diff_n)}")
    print(f"  수는 같고 원소 순서 다름: {len(diff_order)}")
    print(f"  리간드 원소 순서 다름   : {len(diff_lig)}")
    for name, lst in (("원자 수", diff_n), ("원소 순서", diff_order), ("리간드", diff_lig)):
        if lst:
            print(f"  예시({name}): {lst[:5]}")
    if same_all == len(sample):
        print("\n→ 첫 복제본에서 만든 원자 대응을 나머지 복제본에 그대로 써도 된다.")
    else:
        print("\n★ → 복제본마다 원자 대응을 따로 해야 한다. build-dynamic-nodes 를 고칠 것.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
