"""fold 간 단백질·리간드 유사도를 직접 측정한다 (가정 없이)."""
import json, numpy as np, pandas as pd, pathlib

ROOT = pathlib.Path('<LOCAL>/Project/sedgnn')
OUT = ROOT / 'artifacts/audit/20261130_final_audit'
OUT.mkdir(parents=True, exist_ok=True)

split = json.loads((ROOT / 'artifacts/splits/pdbbind_all__cold_protein.json').read_text())
reg = pd.read_parquet(ROOT / 'artifacts/splits/pdbbind_all_registry.parquet')
pred = pd.read_parquet(ROOT / 'artifacts/models/pdbbind_all/cold_protein/predictions.parquet')

# 모델이 실제로 쓴 pKd 부분집합
used = (pred[pred.model == 'static_ligand'][['system_id', 'fold']]
        .drop_duplicates().set_index('system_id')['fold'].to_dict())
folds_all = {k: set(split[k]) for k in ['train', 'val', 'test', 'external_test']}
folds_pkd = {}
for sid, f in used.items():
    folds_pkd.setdefault(f, set()).add(sid)

print('분할 전체 :', {k: len(v) for k, v in folds_all.items()})
print('pKd 사용분:', {k: len(v) for k, v in folds_pkd.items()})

g = reg.set_index('system_id')
rows = []
for label, folds in [('split_all', folds_all), ('pkd_used', folds_pkd)]:
    for col in ['protein_group', 'ligand_group']:
        gm = {k: set(g.loc[sorted(v & set(g.index)), col]) for k, v in folds.items()}
        for a in ['test', 'external_test', 'val']:
            inter = gm[a] & gm['train']
            n_sys = sum(1 for s in folds[a] if s in g.index and g.loc[s, col] in inter)
            rows.append(dict(set=label, axis=col, fold=a,
                             n_groups_fold=len(gm[a]), n_groups_train=len(gm['train']),
                             n_groups_shared=len(inter), n_systems_in_shared=n_sys,
                             pct_systems=100.0 * n_sys / max(1, len(folds[a]))))
overlap = pd.DataFrame(rows)
print('\n=== 군집 중복 ===')
print(overlap.to_string(index=False, float_format=lambda x: f'{x:.1f}'))
overlap.to_csv(OUT / 'group_overlap.csv', index=False)

# ---- 리간드 Tanimoto (ECFP4 2048bit) ----
z = np.load(ROOT / 'artifacts/features/pdbbind_all/ecfp4.npz')
ids = list(z['system_id']); bits = z['bits'].astype(np.float32)
idx = {s: i for i, s in enumerate(ids)}

def tanimoto_max(query, ref):
    qi = [idx[s] for s in query if s in idx]
    ri = [idx[s] for s in ref if s in idx]
    Q, R = bits[qi], bits[ri]
    qn, rn = Q.sum(1), R.sum(1)
    best, arg = np.zeros(len(qi)), np.zeros(len(qi), dtype=int)
    step = 256
    for s in range(0, len(qi), step):
        inter = Q[s:s + step] @ R.T
        den = qn[s:s + step, None] + rn[None, :] - inter
        t = np.where(den > 0, inter / np.maximum(den, 1e-9), 0.0)
        best[s:s + step] = t.max(1); arg[s:s + step] = t.argmax(1)
    return [query[i] for i in range(len(query)) if query[i] in idx], best, [ref[j] for j in [ri.index(ri[a]) for a in arg]] if False else [ids[ri[a]] for a in arg]

tan_rows, nn_rows = [], []
for label, folds in [('split_all', folds_all), ('pkd_used', folds_pkd)]:
    ref = sorted(folds['train'])
    for a in ['test', 'external_test', 'val']:
        q = sorted(folds[a])
        qq, best, nn = tanimoto_max(q, ref)
        tan_rows.append(dict(set=label, fold=a, n=len(qq),
                             median=float(np.median(best)), p90=float(np.percentile(best, 90)),
                             p99=float(np.percentile(best, 99)), max=float(best.max()),
                             ge_0_4=int((best >= 0.4).sum()), ge_0_7=int((best >= 0.7).sum()),
                             ge_0_9=int((best >= 0.9).sum()), eq_1_0=int((best >= 0.999).sum())))
        for s, b, n in zip(qq, best, nn):
            nn_rows.append(dict(set=label, fold=a, system_id=s, max_tanimoto=float(b), nearest_train=n))
tan = pd.DataFrame(tan_rows)
print('\n=== 리간드 ECFP4 Tanimoto: fold -> train 최근접 ===')
print(tan.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
tan.to_csv(OUT / 'ligand_tanimoto_summary.csv', index=False)
pd.DataFrame(nn_rows).to_csv(OUT / 'ligand_tanimoto_nearest.csv', index=False)

# ---- 단백질 서열 동일성: fold 를 가로지르는 쌍 ----
al = pd.read_parquet(ROOT / 'artifacts/splits/pdbbind_all_protein_pairs.parquet')
for label, folds in [('pkd_used', folds_pkd), ('split_all', folds_all)]:
    f_of = {}
    for k, v in folds.items():
        for s in v:
            f_of[s] = k
    fa = al.system_a.map(f_of); fb = al.system_b.map(f_of)
    both = fa.notna() & fb.notna()
    sub = al[both].assign(fa=fa[both], fb=fb[both])
    cross = sub[sub.fa != sub.fb]
    crit = cross[(cross.identity >= 0.30) & (cross.coverage >= 0.50) & (cross.alignment_length >= 50)]
    print(f'\n=== 단백질 쌍 ({label}) ===')
    print(f'정렬 캐시 쌍 중 양쪽이 fold 에 있는 것 {len(sub):,} · 서로 다른 fold {len(cross):,}')
    print(f'  그중 군집 기준(identity>=0.30 & coverage>=0.50 & len>=50) 통과: {len(crit):,}')
    if len(cross):
        print('  fold 간 identity 분위: p50 %.3f p90 %.3f p99 %.3f max %.3f'
              % tuple(np.percentile(cross.identity, [50, 90, 99, 100])))
    if len(crit):
        print(crit.groupby(['fa', 'fb']).size().sort_values(ascending=False).head(10).to_string())
        crit.to_csv(OUT / f'protein_cross_fold_criterion_{label}.csv', index=False)
print('\n저장:', OUT)
