"""Summaries of strict_checks.py. Usage: python scripts/strict_summary.py calibration|value|folds
 calibration: decisions, errors by age and calibration when calibration and test scores come from one fixed ensemble, against the cross-fitting of the main analysis (Table A6)
 value      : what the voice adds to age and sex with strict nesting: the logistic model with age, sex and voice is trained in each outer training part, on voice scores of
              speakers that the networks had not seen, and no test speaker is used anywhere before the test (Table A9)
 folds      : AUC of pooled scores (mean of five repeats) and mean of the 25 test folds, and corrected resampled t intervals for the effect of balancing (Table A7)"""
import sys, pickle; sys.path.insert(0, 'scripts')
from core import *
from calibration import stat
from age_sex_reference import terms, logistic
from errors_by_age_and_sex import holm, boot
K = dict(AURA='full', LR='LogReg', SVM='SVM-RBF', RF='RandomForest', GB='GradientBoosting', hubert='hubert', wav2vec2='wav2vec2'); A = roc_auc_score
sg = lambda x: 1 / (1 + np.exp(-x)); MAIN = lambda k, w: pickle.load(open(f'work/runs/main_{K[k]}_{w}.pkl', 'rb'))
def grids(q, k, w):
    D = pickle.load(open(f'work/strict/{q}_{k}_{w}.pkl', 'rb')); M = MAIN(k, w); o = dict(P=np.zeros((5, len(yd))), T=np.zeros((5, len(yd))), Pe=np.zeros((5, len(ye))), Te=np.zeros((5, len(ye))))
    for (r, f), x in D.items():
        a, b, t = x['abt']; z = x['z']
        if z is None: z = M['Ze'][r] if f is None else M['Z'][r, folds[5 * r + f][3]]                    # parts10: same final networks as the main analysis
        i = slice(None) if f is None else folds[5 * r + f][3]; s = 'e' if f is None else ''; o['P' + s][r, i] = sg(a * z + b); o['T' + s][r, i] = t
    return o
def groups(P, T): d = (P - T).mean(0) >= 0; return d, {n: d[m].mean() for n, m in (('false40', (yd == 0) & (aged >= 40)), ('falseY', (yd == 0) & (aged < 40)), ('sens40', (yd == 1) & (aged >= 40)), ('sensY', (yd == 1) & (aged < 40)), ('sens', yd == 1), ('false', yd == 0))}
def cis(m, u, b): i = np.where(m)[0]; u, b = u[i].astype(float), b[i].astype(float); g = np.random.default_rng(42); D = [(b[j] - u[j]).mean() for j in (g.integers(0, len(i), len(i)) for _ in range(2000))]; return np.quantile(D, [.025, .975])
if __name__ == '__main__':
    q = sys.argv[1]; out = []
    if q == 'calibration':
        for how in ('main', 'fixed', 'parts10'):
            for k in K:
                try: G = [MAIN(k, w) if how == 'main' else grids(how, k, w) for w in (0, 1)]
                except FileNotFoundError: continue
                (du, gu), (db, gb) = (groups(x['P'], x['T']) for x in G); r = dict(method=how, model=k)
                for n in ('false40', 'sens40', 'falseY', 'sensY'): r[n + '_unb'], r[n + '_bal'] = gu[n], gb[n]
                for n, m in (('false40', (yd == 0) & (aged >= 40)), ('sens40', (yd == 1) & (aged >= 40))): r[n + '_lo'], r[n + '_hi'] = cis(m, du, db); r[n + '_p'] = mcnemar(yd[m], db[m], du[m])
                s, e = stat(G[1]['P'], G[1]['T'], yd), stat(G[1]['Pe'], G[1]['Te'], ye); r |= {'sens': gb['sens'], 'spec': 1 - gb['false'], 'limit': G[1]['T'].mean(), 'flagged': db.mean(), **{x: s[x] for x in ('Slope', 'Intercept_prior', 'ECE_prior', 'Brier')}, 'e_slope': e['Slope'], 'e_sens': ((G[1]['Pe'] - G[1]['Te']).mean(0) >= 0)[ye == 1].mean(), 'e_spec': 1 - ((G[1]['Pe'] - G[1]['Te']).mean(0) >= 0)[ye == 0].mean(), 'auc': A(yd, G[1]['P'].mean(0)), 'auc_unb': A(yd, G[0]['P'].mean(0)), 'agree': None}
                out.append(r)
        T = pd.DataFrame(out)
        for n in ('false40_p', 'sens40_p'): T[n + '_holm'] = T.groupby('method')[n].transform(holm)
        T.to_csv('work/res/table_calibration_designs.csv', index=False); print(T.drop(columns='agree').round(3).T.to_string())
    if q == 'value':
        S = np.load('work/age_sex.npz'); ea, es = S['voiced_age'], S['voiced_male']; h = 0
        for w in (0, 1):
            for k in K:
                D = pickle.load(open(f'work/strict/nested_{k}_{w}.pkl', 'rb')); M = MAIN(k, w); P, E = np.zeros((5, len(yd))), np.zeros((5, len(ye)))
                for (r, f), x in D.items():
                    tr = x['idx']; te = None if f is None else folds[5 * r + f][3]; h = max(h, abs(x['z'] - (M['Ze'][r] if f is None else M['Z'][r, te])).max()); mu, sd = x['o'].mean(), x['o'].std(); a, s = (ea, es) if f is None else (aged[te], sexd[te])
                    m = logistic().fit(np.c_[terms(aged[tr], sexd[tr], aged[tr]), (x['o'] - mu) / sd], yd[tr]); p = m.predict_proba(np.c_[terms(a, s, aged[tr]), (x['z'] - mu) / sd])[:, 1]
                    if f is None: E[r] = p
                    else: P[r, te] = p
                p, pe = P.mean(0), E.mean(0); d, u = delong(yd, p, S['svd'])[:2]; de, ue = delong(ye, pe, S['voiced'])[:2]; l, v = boot(yd, p, S['svd']), boot(ye, pe, S['voiced'])
                out.append(dict(balancing=['unb', 'bal'][w], model=k, svd=A(yd, p), svd_gain=d, svd_lo=l[0], svd_hi=l[1], svd_p=u, voiced=A(ye, pe), voiced_gain=de, voiced_lo=v[0], voiced_hi=v[1], voiced_p=ue))
        T = pd.DataFrame(out)
        for c in ('svd_p', 'voiced_p'): T[c + '_holm'] = T.groupby('balancing')[c].transform(holm)
        T.to_csv('work/res/table_added_value.csv', index=False); print(T.round(4).to_string()); print('largest difference between these and the main test scores', h)
    if q == 'folds':
        n1, n2 = .8, .2
        for k in K:
            u, b = MAIN(k, 0)['P'], MAIN(k, 1)['P']; F = np.array([[A(yd[te], x[r, te]) for x in (u, b)] for r, f, _, te in folds]); d = F[:, 1] - F[:, 0]; se = np.sqrt(d.var(ddof=1) * (1 / 25 + n2 / n1)); t = stats.t.ppf(.975, 24)
            rep = np.array([[A(yd, x[r]) for x in (u, b)] for r in range(5)])
            out.append(dict(model=k, pooled_unb=A(yd, u.mean(0)), pooled_bal=A(yd, b.mean(0)), repeat_unb=rep[:, 0].mean(), repeat_bal=rep[:, 1].mean(), fold_unb=F[:, 0].mean(), sd_unb=F[:, 0].std(ddof=1), fold_bal=F[:, 1].mean(), sd_bal=F[:, 1].std(ddof=1), diff=d.mean(), lo=d.mean() - t * se, hi=d.mean() + t * se, p=2 * stats.t.sf(abs(d.mean() / se), 24)))
        T = pd.DataFrame(out); T.to_csv('work/res/table_auc_definitions.csv', index=False); print(T.round(4).T.to_string())
