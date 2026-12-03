import numpy as np, pandas as pd, pathlib
R = pathlib.Path('<LOCAL>/Project/sedgnn'); OUT = R / 'artifacts/audit/20261130_final_audit'
pred = pd.read_parquet(R / 'artifacts/models/pdbbind_all/cold_protein/predictions.parquet')
pred = pred[pred.cohort == 'full']                      # ★ 코호트 고정
pooled = (pred.groupby(['model', 'fold', 'system_id'], as_index=False)
              .agg(y_true=('y_true', 'mean'), y_pred=('y_pred', 'mean')))
nn = pd.read_csv(OUT / 'ligand_tanimoto_nearest.csv'); nn = nn[nn.set == 'pkd_used'][['fold','system_id','max_tanimoto']]
cp = pd.read_csv(OUT / 'protein_cross_fold_criterion_pkd_used.csv')
best = {}
for _, r in cp.iterrows():
    for me, other, fme in ((r.system_a, r.fb, r.fa), (r.system_b, r.fa, r.fb)):
        if fme in ('test','external_test') and other == 'train':
            best[me] = max(best.get(me, 0.0), r.identity)
prot = pd.DataFrame({'system_id': list(best), 'prot_id_train': list(best.values())})

def tag(fold):
    p = pooled[pooled.fold == fold].pivot_table(index='system_id', columns='model',
                                                values='y_pred', aggfunc='mean')
    y = pooled[pooled.fold == fold].groupby('system_id').y_true.mean()
    p = p.join(y.rename('y_true')).reset_index()
    p = p.merge(nn[nn.fold == fold].drop(columns='fold'), on='system_id', how='left')
    p = p.merge(prot, on='system_id', how='left')
    p['max_tanimoto'] = p.max_tanimoto.fillna(0.0); p['prot_id_train'] = p.prot_id_train.fillna(0.0)
    return p

MODELS = ['static_ligand','static_only','ligand_only','full_tabular','train_median']
rows = []
for fold in ['test','external_test']:
    p = tag(fold)
    subsets = [
        ('전체', np.ones(len(p), bool)),
        ('단백질 id>=0.9 (train과)', (p.prot_id_train >= 0.9).to_numpy()),
        ('단백질 id 0.3~0.9', ((p.prot_id_train >= 0.3) & (p.prot_id_train < 0.9)).to_numpy()),
        ('단백질 id<0.9 = 유출 제거', (p.prot_id_train < 0.9).to_numpy()),
        ('리간드 Tan=1.0', (p.max_tanimoto >= 0.999).to_numpy()),
        ('리간드 Tan 0.9~1.0', ((p.max_tanimoto >= 0.9) & (p.max_tanimoto < 0.999)).to_numpy()),
        ('리간드 Tan<0.9', (p.max_tanimoto < 0.9).to_numpy()),
        ('둘 다 새로움', ((p.max_tanimoto < 0.9) & (p.prot_id_train < 0.3)).to_numpy()),
    ]
    for name, m in subsets:
        s = p[m]
        if len(s) < 5: continue
        r = dict(fold=fold, subset=name, n=int(len(s)))
        for mo in MODELS:
            if mo in s: r[mo] = float((s.y_true - s[mo]).abs().mean())
        if 'train_median' in r and 'static_ligand' in r:
            r['중앙값대비이득'] = r['train_median'] - r['static_ligand']
        rows.append(r)
t = pd.DataFrame(rows); t.to_csv(OUT / 'leak_impact.csv', index=False)
for fold in ['test','external_test']:
    print(f'\n=== {fold} (MAE, 작을수록 좋음) ===')
    print(t[t.fold == fold].drop(columns='fold').to_string(index=False, float_format=lambda x: f'{x:.3f}'))
