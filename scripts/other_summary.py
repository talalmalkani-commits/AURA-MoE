"""Summary of the added comparisons: other age-sex corrections and tuned settings (other_corrections.py), and networks that learn from the sound (kaggle_end_to_end.py).
For each model: AUC in all speakers, weighted AUC, AUC within pairs of the same sex and at most 2 years apart, link of score and age in healthy speakers, AUC in VOICED;
gains against the same model without balancing with 95% CI from 1,000 bootstrap samples of speakers. Result: work/res/table_other_models.csv (Table A12)
Usage: python scripts/other_summary.py"""
import sys, os, pickle; sys.path.insert(0, 'scripts')
from core import *
A = roc_auc_score; H, D = np.where(yd == 0)[0], np.where(yd == 1)[0]; w = weights(yd, aged, sexd); ea = ext.age.values.astype(float)
ia, ib = np.meshgrid(H, D, indexing='ij'); W = (w[ia] * w[ib]).astype(np.float32); S = ((sexd[ia] == sexd[ib]) & (abs(aged[ia] - aged[ib]) <= 2)).astype(np.float32)
g = np.random.default_rng(42); B = [(np.bincount(g.integers(0, len(H), len(H)), minlength=len(H)).astype(np.float32), np.bincount(g.integers(0, len(D), len(D)), minlength=len(D)).astype(np.float32)) for _ in range(1000)]
wins = lambda p: ((p[ib] > p[ia]) + .5 * (p[ib] == p[ia])).astype(np.float32)
def two(C, u, v): return [(u @ (C * M) @ v) / (u @ M @ v) for M in (W, S)]
def gain(p, q):
    C, one = wins(p) - wins(q), (np.ones(len(H), np.float32), np.ones(len(D), np.float32)); CW, CS = C * W, C * S
    b = np.array([[(u @ CW @ v) / (u @ W @ v), (u @ CS @ v) / (u @ S @ v)] for u, v in B]); return two(C, *one), np.quantile(b, [.025, .975], 0), two(wins(p), *one)
def row(kind, model, how, p, e, q=None, eq=None):
    r = dict(kind=kind, model=model, correction=how, auc=A(yd, p), rho=stats.spearmanr(aged[H], p[H])[0], voiced=A(ye, e)); z, c, v = gain(p, p if q is None else q); r |= dict(weighted=v[0], similar=v[1])
    if q is not None: r |= dict(weighted_gain=z[0], weighted_lo=c[0, 0], weighted_hi=c[1, 0], similar_gain=z[1], similar_lo=c[0, 1], similar_hi=c[1, 1], voiced_gain=A(ye, e) - A(ye, eq))
    return r
if __name__ == '__main__':
    J = []
    if os.path.exists('work/other_corrections.pkl'):
        O = {k: (P.mean(0), Q.mean(0)) for k, (P, Q, _) in pickle.load(open('work/other_corrections.pkl', 'rb')).items()}
        for (k, m, h), (p, e) in O.items(): J.append((k, m, h, p, e) + ((None, None) if h == 'none' else O[k, m, 'none']))
    for m in ('cnn', 'hubert'):
        N = [np.load(f'work/net_{m}_{b}.npz') for b in (0, 1)] if os.path.exists(f'work/net_{m}_1.npz') else []
        for z in N: assert list(z['id']) == list(dev.id.astype(str)) and list(z['ide']) == list(ext.id.astype(str))
        N = [(z['P'].mean(0), z['Q'].mean(0)) for z in N]
        for h, (p, e) in zip(('none', 'overlap'), N): J.append(('network', m, h, p, e) + ((None, None) if h == 'none' else N[0]))
    T = pd.DataFrame(Parallel(4)(delayed(row)(*j) for j in J)); T.to_csv('work/res/table_other_models.csv', index=False); print(T.round(3).to_string())
