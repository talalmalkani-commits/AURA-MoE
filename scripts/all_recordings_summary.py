"""Summary of ANALYSIS_PLAN_2.md, parts A, B7 and C: combines the scores of the recordings of each speaker, calibrates them and compares the models.
Usage: python scripts/all_recordings_summary.py <processes>
Results: work/res/table_all_recordings.csv (one row per model, training and input), table_all_recordings_tests.csv (comparisons), table_each_recording.csv (every recording alone), work/all_recordings.npz (score and decision of each speaker)"""
import sys, os, warnings; sys.path.insert(0, 'scripts')
from core import *
from auc_parts import split
from train_all_recordings import TYPES, VAR
A = roc_auc_score; H, D = np.where(yd == 0)[0], np.where(yd == 1)[0]; w = weights(yd, aged, sexd); old = aged >= 40; NB = 2000
SET = {'a_n': ['a_n'], 'vowels': TYPES[:12], 'phrase': ['phrase'], 'all': TYPES}
ia, ib = np.meshgrid(H, D, indexing='ij'); W = (w[ia] * w[ib]).astype(np.float32); S = ((sexd[ia] == sexd[ib]) & (abs(aged[ia] - aged[ib]) <= 2)).astype(np.float32); del ia, ib
g = np.random.default_rng(42); BC = np.stack([np.bincount(g.integers(0, len(H), len(H)), minlength=len(H)) for _ in range(NB)]).astype(np.float32); BD = np.stack([np.bincount(g.integers(0, len(D), len(D)), minlength=len(D)) for _ in range(NB)]).astype(np.float32)
wins = lambda p: ((p[D][None] > p[H][:, None]) + .5 * (p[D][None] == p[H][:, None])).astype(np.float32)
def boot(C, M): return ((BC @ (C * M)) * BD).sum(1) / ((BC @ M) * BD).sum(1)
def three(C): return np.array([C.mean(), (C * W).sum() / W.sum(), (C * S).sum() / S.sum()])
def fuse(m, how, types):
    """mean log-odds over the recordings that exist, then Platt scaling and limit from the cross-fitted scores that are combined in the same way"""
    F = [np.load(f'work/rec/{m}_{how}_{t}.npz') for t in types]
    with warnings.catch_warnings(): warnings.simplefilter('ignore'); Z = np.nanmean([f['Z'] for f in F], 0).astype(float); O = np.nanmean([f['O'] for f in F], 0).astype(float)
    P, T = np.full(Z.shape, np.nan), np.full(Z.shape, np.nan)
    for r in range(5):
        for f in range(5):
            tr, te = folds[5 * r + f][2:]; o = O[r, f, tr]; i = np.isfinite(o); pl = LogisticRegression(C=1e3, class_weight='balanced').fit(o[i][:, None], yd[tr][i]); p = pl.predict_proba(o[i][:, None])[:, 1]; a, b, th = roc_curve(yd[tr][i], p)
            P[r, te] = 1 / (1 + np.exp(-(pl.coef_[0, 0] * Z[r, te] + pl.intercept_[0]))); T[r, te] = np.clip(th[np.argmax(b - a)], .01, .99)
    return P.mean(0), T.mean(0)
def row(m, how, s, p, t):
    d = p >= t; c = three(wins(p)); q = split(yd, p, aged, sexd, how=EST, n=1000)[0]; r = dict(model=m, training=how, input=s, auc=c[0], weighted=c[1], similar=c[2], rho=stats.spearmanr(aged[H], p[H])[0], sens=d[D].mean(), spec=1 - d[H].mean(), false40=d[H][old[H]].mean(), sens40=d[D][old[D]].mean())
    for k in ('auc', 'demographic', 'voice'): r[k + '_lo'], r[k + '_hi'] = q[k][1:]
    k = np.isfinite(np.load(f'work/rec/{m}_{how}_phrase.npz')['Z'].mean(0)) if s == 'all' else np.ones(len(yd), bool); C, M = wins(p)[k[H]][:, k[D]], S[k[H]][:, k[D]]; r['similar_with_sentence'] = (C * M).sum() / M.sum()      # check: only speakers whose sentence was recorded
    return r | dict(demographic=q['demographic'][0], voice=q['voice'][0])
def test(name, x, y, X, Y):
    C = wins(X) - wins(Y); e = three(C); o = dict(comparison=name, a='|'.join(x), b='|'.join(y))
    for k, v, M in zip(('auc', 'weighted', 'similar'), e, (np.ones_like(S), W, S)): b = boot(C, M); o |= {k: v, k + '_lo': np.quantile(b, .025), k + '_hi': np.quantile(b, .975), k + '_p': min(1, 2 * min((b <= 0).mean(), (b >= 0).mean()) + 1 / NB)}
    return o
def holm(p): p = np.asarray(p, float); o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p))))); return q
EST = 'reg'                                 # estimator with the smallest error in the simulations (auc_parts_simulation.py)
def each(m, t, how='overlap'):
    """one recording alone; speakers without this recording are left out"""
    p = fuse(m, how, [t])[0]; k = np.isfinite(p); a = lambda M: ((wins(np.where(k, p, 0)) * M)[k[H]][:, k[D]].sum() / M[k[H]][:, k[D]].sum())
    return dict(model=m, training=how, recording=t, n=int(k.sum()), auc=a(np.ones_like(S)), similar=a(S))
if __name__ == '__main__':
    n = int(sys.argv[1]); J = [(m, h, s) for m in VAR for h in ('none', 'overlap', 'pairs') for s in SET if all(os.path.exists(f'work/rec/{m}_{h}_{t}.npz') for t in SET[s])]
    R = dict(zip(J, Parallel(n)(delayed(fuse)(m, h, SET[s]) for m, h, s in J))); ok = {k: np.isfinite(v[0]).all() for k, v in R.items()}
    np.savez_compressed('work/all_recordings.npz', **{'|'.join(k): np.stack(v) for k, v in R.items()})
    T = pd.DataFrame(Parallel(n)(delayed(row)(*k, *R[k]) for k in J if ok[k])); T.to_csv('work/res/table_all_recordings.csv', index=False)
    C = [('all recordings against /a/', (m, h, 'all'), (m, h, 'a_n')) for h in ('overlap', 'none') for m in VAR] + [('balancing with all recordings', (m, 'overlap', 'all'), (m, 'none', 'all')) for m in VAR] + [('same age and sex against weights', (m, 'pairs', s), (m, 'overlap', s)) for m in ('AURA', 'LR') for s in ('a_n', 'all')] + [('AURA-MoE against other models, all recordings', ('AURA', 'overlap', 'all'), (m, 'overlap', 'all')) for m in VAR if m != 'AURA']
    C = [c for c in C if ok.get(c[1]) and ok.get(c[2])]; Q = pd.DataFrame(Parallel(n)(delayed(test)(*c, R[c[1]][0], R[c[2]][0]) for c in C)); Q['family'] = Q.comparison + '|' + Q.a.str.split('|').str[1]
    for k in ('auc', 'weighted', 'similar'): Q[k + '_holm'] = Q.groupby('family')[k + '_p'].transform(holm)
    Q.to_csv('work/res/table_all_recordings_tests.csv', index=False); print(T.round(3).to_string()); print(Q.round(3).drop(columns='family').to_string())
    X = pd.DataFrame(Parallel(n)(delayed(each)(m, t, h) for h in ('none', 'overlap') for m in VAR for t in TYPES if os.path.exists(f'work/rec/{m}_{h}_{t}.npz'))); X.to_csv('work/res/table_each_recording.csv', index=False); print(X[X.training == 'overlap'].pivot(index='model', columns='recording', values='similar').round(3).to_string())
