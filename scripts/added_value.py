"""Two additions to the audit, for all seven types of models.
1. Does the voice add anything to age and sex? Logistic regression on age, age squared, sex, age x sex and the voice score (log-odds),
   on the 25 outer folds in SVD, then trained on all SVD speakers and applied unchanged to VOICED (Table A13).
   In SVD the voice scores are out-of-fold scores, so no speaker is scored by a model that was trained on this speaker.
2. False alarms and sensitivity by age without and with balancing (Table 7)."""
import sys; sys.path.insert(0, 'scripts')
from core import *
from age_sex_reference import terms, logistic
K = ['AURA', 'LR', 'SVM', 'RF', 'GB', 'hubert', 'wav2vec2']; Z = {k: dict(np.load(f'work/aud_{k}.npz')) for k in K}; R = np.load('work/age_sex.npz'); ea, es = R['voiced_age'], R['voiced_male']; A = roc_auc_score
lo = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); G = np.random.default_rng(42)
def boot(y, a, b, B=2000):
    h, d = np.where(y == 0)[0], np.where(y == 1)[0]; g = np.random.default_rng(42)
    return np.quantile([A(y[i], a[i]) - A(y[i], b[i]) for i in (np.r_[g.choice(h, len(h)), g.choice(d, len(d))] for _ in range(B))], [.025, .975]).round(3)
def holm(p): p = np.asarray(p, float); o = np.argsort(p); a = np.empty(len(p)); a[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p))))); return a
if __name__ == '__main__':
    out = []
    for w in ('unb', 'bal'):
        for k in K:
            X = np.c_[terms(aged, sexd, aged), lo(Z[k][w])]; P = np.zeros((5, len(yd)))
            for r in range(5):
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(X, yd): P[r, te] = logistic().fit(X[tr], yd[tr]).predict_proba(X[te])[:, 1]
            m = logistic().fit(X, yd); pe = m.predict_proba(np.c_[terms(ea, es, aged), lo(Z[k]['e' + w])])[:, 1]; p = P.mean(0)
            d, q = delong(yd, p, R['svd'])[:2]; de, qe = delong(ye, pe, R['voiced'])[:2]; dv, qv = delong(ye, pe, Z[k]['e' + w])[:2]
            out.append(dict(balancing=w, model=k, svd=A(yd, p), svd_gain=d, svd_lo=boot(yd, p, R['svd'])[0], svd_hi=boot(yd, p, R['svd'])[1], svd_p=q, voiced=A(ye, pe), voiced_gain=de, voiced_lo=boot(ye, pe, R['voiced'])[0], voiced_hi=boot(ye, pe, R['voiced'])[1], voiced_p=qe, against_voice=dv, against_voice_p=qv))
    T = pd.DataFrame(out); 
    for c in ('svd_p', 'voiced_p'): T[c + '_holm'] = T.groupby('balancing')[c].transform(holm)
    T.to_csv('work/res/table_added_value.csv', index=False); print(T.round(4).to_string())
    out = []
    for k in K:
        z = Z[k]; r = {'model': k}
        for g, m in (('false_40', (yd == 0) & (aged >= 40)), ('false_young', (yd == 0) & (aged < 40)), ('sens_40', (yd == 1) & (aged >= 40)), ('sens_young', (yd == 1) & (aged < 40))):
            i = np.where(m)[0]; u, b = z['dunb'][i].astype(float), z['dbal'][i].astype(float); gg = np.random.default_rng(42); D = [(b[j] - u[j]).mean() for j in (gg.integers(0, len(i), len(i)) for _ in range(2000))]
            r |= {g + '_unb': u.mean(), g + '_bal': b.mean(), g + '_lo': np.quantile(D, .025), g + '_hi': np.quantile(D, .975), g + '_p': mcnemar(yd[i], z['dbal'][i], z['dunb'][i])}
        out.append(r)
    T = pd.DataFrame(out)
    for g in ('false_40', 'sens_40'): T[g + '_p_holm'] = holm(T[g + '_p'])
    T.to_csv('work/res/table_errors_by_age.csv', index=False); print(T.round(4).T.to_string())
