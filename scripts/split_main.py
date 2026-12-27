"""Age-sex part and voice part of the AUC for the seven types of models, normal /a/, SVD and VOICED (ANALYSIS_PLAN_2.md, B7), and the change by balancing.
Usage: python scripts/split_main.py <processes>   Result: work/res/table_split_main.csv"""
import sys; sys.path.insert(0, 'scripts')
from core import *
from auc_parts import split
M = ['AURA', 'LR', 'SVM', 'RF', 'GB', 'hubert', 'wav2vec2']; EA, ES = ext.age.values.astype(float), (ext.sex == 'M').values.astype(float); ok = np.isfinite(EA)
def one(m, c):
    Z = np.load(f'work/aud_{m}.npz'); q = ('unb', 'bal') if c == 'SVD' else ('eunb', 'ebal'); y, a, s = (yd, aged, sexd) if c == 'SVD' else (ye[ok], EA[ok], ES[ok])
    R = [split(y, Z[k] if c == 'SVD' else Z[k][ok], a, s) for k in q]; r = dict(cohort=c, model=m, n=len(y))              # the same bootstrap samples, so the change has a paired interval
    for n, (e, _) in zip(('unb', 'bal'), R):
        for k in ('auc', 'demographic', 'voice'): r[f'{n}_{k}'], r[f'{n}_{k}_lo'], r[f'{n}_{k}_hi'] = e[k]
        r[f'{n}_share'] = e['demographic'][0] / (e['auc'][0] - .5)
    for j, k in ((2, 'demographic'), (3, 'voice')): d = R[1][1][:, j] - R[0][1][:, j]; r[f'change_{k}'] = R[1][0][k][0] - R[0][0][k][0]; r[f'change_{k}_lo'], r[f'change_{k}_hi'] = np.quantile(d, [.025, .975]); r[f'change_{k}_p'] = min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / len(d))
    return r
if __name__ == '__main__':
    T = pd.DataFrame(Parallel(int(sys.argv[1]))(delayed(one)(m, c) for c in ('SVD', 'VOICED') for m in M)); T.to_csv('work/res/table_split_main.csv', index=False); print(T.round(3).T.to_string())
