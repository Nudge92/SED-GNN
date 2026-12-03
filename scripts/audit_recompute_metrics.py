"""저장된 예측 파일에서 지표를 처음부터 다시 계산해 저장된 지표와 맞춰 본다."""
import glob, numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr

M = '<LOCAL>/Project/sedgnn/artifacts/models/pdbbind_all/cold_protein/'

frames = [pd.read_parquet(M + 'predictions.parquet')]
for p in sorted(glob.glob(M + 'gnn_predictions__*.parquet')):
    frames.append(pd.read_parquet(p))
frames.append(pd.read_parquet(M + 'distill_predictions.parquet'))
cols = set(frames[0].columns)
for f in frames[1:]:
    missing = cols - set(f.columns)
    if missing:
        print('열 누락', missing, len(f))
pred = pd.concat([f[list(frames[0].columns)] for f in frames], ignore_index=True)
print('예측 행', len(pred), '모델', pred.model.nunique())

def metrics(g):
    y, p = g.y_true.to_numpy(float), g.y_pred.to_numpy(float)
    out = {'n': len(g), 'mae': np.abs(y - p).mean(),
           'rmse': float(np.sqrt(((y - p) ** 2).mean()))}
    if np.std(p) > 0 and len(g) > 2:
        out['pearson'] = pearsonr(y, p)[0]
        out['spearman'] = spearmanr(y, p)[0]
    else:
        out['pearson'] = np.nan; out['spearman'] = np.nan
    return pd.Series(out)

# 시드 평균 예측(pooled)으로 집계 — 저장된 mae_pooled 와 같은 정의여야 한다
pooled = (pred.groupby(['model', 'cohort', 'fold', 'system_id'], as_index=False)
              .agg(y_true=('y_true', 'mean'), y_pred=('y_pred', 'mean')))
mine = pooled.groupby(['model', 'cohort', 'fold']).apply(metrics, include_groups=False).reset_index()

stored = pd.read_parquet(M + 'metrics_pooled_all.parquet')[
    ['model', 'cohort', 'fold', 'n_pooled', 'mae_pooled', 'rmse_pooled',
     'pearson_r_pooled', 'spearman_r_pooled']]

j = mine.merge(stored, on=['model', 'cohort', 'fold'], how='outer', indicator=True)
print('\n병합 상태:', j._merge.value_counts().to_dict())
for a, b, name in [('n', 'n_pooled', 'n'), ('mae', 'mae_pooled', 'MAE'),
                   ('rmse', 'rmse_pooled', 'RMSE'),
                   ('pearson', 'pearson_r_pooled', 'Pearson'),
                   ('spearman', 'spearman_r_pooled', 'Spearman')]:
    d = (j[a] - j[b]).abs()
    print(f'{name:9s} 최대차 {np.nanmax(d.to_numpy()):.3e}  불일치(>1e-6) {int((d > 1e-6).sum())}건 / {d.notna().sum()}')

worst = j.assign(d=(j.mae - j.mae_pooled).abs()).nlargest(5, 'd')
print('\nMAE 차이 상위 5:')
print(worst[['model', 'cohort', 'fold', 'n', 'n_pooled', 'mae', 'mae_pooled', 'd']].to_string(index=False))
j.to_csv(pathlib.Path(__file__).resolve().parents[1]
         / 'artifacts/audit/recomputed_vs_stored.csv', index=False)
