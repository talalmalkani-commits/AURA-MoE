"""False alarms and sensitivity by age (Table 7) and by sex (Table A13) without and with balancing, for all seven types of models, and two helpers (Holm correction, bootstrap CI)
that strict_summary.py uses for the added value of the voice."""
import sys; sys.path.insert(0, 'scripts')
from core import *
K = ['AURA', 'LR', 'SVM', 'RF', 'GB', 'hubert', 'wav2vec2']; Z = {k: dict(np.load(f'work/aud_{k}.npz')) for k in K}; A = roc_auc_score
def boot(y, a, b, B=2000):
    h, d = np.where(y == 0)[0], np.where(y == 1)[0]; g = np.random.default_rng(42)
    return np.quantile([A(y[i], a[i]) - A(y[i], b[i]) for i in (np.r_[g.choice(h, len(h)), g.choice(d, len(d))] for _ in range(B))], [.025, .975]).round(3)
def holm(p): p = np.asarray(p, float); o = np.argsort(p); a = np.empty(len(p)); a[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p))))); return a
if __name__ == '__main__':
    h, d, old, man = yd == 0, yd == 1, aged >= 40, sexd == 1
    for name, sets in (('age', (('false_40', h & old), ('false_young', h & ~old), ('sens_40', d & old), ('sens_young', d & ~old))), ('sex', (('false_women', h & ~man), ('false_men', h & man), ('sens_women', d & ~man), ('sens_men', d & man)))):
        out = []
        for k in K:
            z = Z[k]; r = {'model': k}
            for g, m in sets:
                i = np.where(m)[0]; u, b = z['dunb'][i].astype(float), z['dbal'][i].astype(float); gg = np.random.default_rng(42); D = [(b[j] - u[j]).mean() for j in (gg.integers(0, len(i), len(i)) for _ in range(2000))]
                r |= {g + '_unb': u.mean(), g + '_bal': b.mean(), g + '_lo': np.quantile(D, .025), g + '_hi': np.quantile(D, .975), g + '_p': mcnemar(yd[i], z['dbal'][i], z['dunb'][i])}
            out.append(r)
        T = pd.DataFrame(out)
        for g in (('false_40', 'sens_40') if name == 'age' else ('false_women', 'false_men', 'sens_women', 'sens_men')): T[g + '_p_holm'] = holm(T[g + '_p'])
        T.to_csv(f'work/res/table_errors_by_{name}.csv', index=False); print(T.round(4).T.to_string())
