"""Numbers that are quoted in the text and in Tables 8, 9, 12 and A20 and are not in another results file."""
import sys; sys.path.insert(0, 'scripts')
from core import *
import pickle
A = roc_auc_score; f, u, dbal, dunb = PI.p_full.values, PI.p_no_age_weighting.values, PI.pred_full.values, PI.pred_no_age_weighting.values; h, d = np.where(yd == 0)[0], np.where(yd == 1)[0]
ea = ext.age.values
def dci(y, a, b):
    P, N = y == 1, y == 0
    def comp(s): rk, rp, rn = stats.rankdata(s), stats.rankdata(s[P]), stats.rankdata(s[N]); return (rk[P] - rp) / N.sum(), 1 - (rk[N] - rn) / P.sum()
    (a1, a0), (b1, b0) = comp(a), comp(b); x = a1.mean() - b1.mean(); se = np.sqrt(np.var(a1 - b1, ddof=1) / P.sum() + np.var(a0 - b0, ddof=1) / N.sum()); return np.round([x, x - 1.96 * se, x + 1.96 * se], 4)
o = pickle.load(open('work/runs/main_full_1.pkl', 'rb')); a = [A(yd[te], o['P'][r, te]) for r, k, tr, te in folds]; print('AUC over the 25 test folds', np.mean(a).round(3), np.std(a, ddof=1).round(3), '| five repeats', [A(yd, p).round(3) for p in o['P']], '| VOICED five models', [A(ye, p).round(3) for p in o['Pe']])
for n, y, P in (('SVD', yd, PI), ('VOICED', ye, PE)):
    for m in ('full', 'no_age_weighting'):
        p, q = P['p_' + m].values, P['pred_' + m].values; t = [((q == i) & (y == j)).sum() for i, j in ((0, 0), (1, 0), (0, 1), (1, 1))]; print(n, m, 'TN FP FN TP', t, 'PPV', round(t[3] / (t[3] + t[1]), 3), 'NPV', round(t[0] / (t[0] + t[2]), 3), 'balanced accuracy', round((t[3] / (t[2] + t[3]) + t[0] / (t[0] + t[1])) / 2, 3), 'error at 0.5', np.mean((p >= .5) != y).round(3))
    print(n, 'minus classical twin', dci(y, P.p_full.values, P.p_classical_twin.values))
g = np.random.default_rng(42); r = np.array([[stats.spearmanr(aged[i], x[i])[0] for x in (u, f)] for i in (g.choice(h, len(h)) for _ in range(2000))]); print('score and age, difference unbalanced minus balanced', np.quantile(r[:, 0] - r[:, 1], [.025, .5, .975]).round(3), 'P balanced', stats.spearmanr(aged[h], f[h])[1].round(3))
for n, k in (('healthy 40+', (yd == 0) & (aged >= 40)), ('healthy below 40', (yd == 0) & (aged < 40)), ('patients 40+', (yd == 1) & (aged >= 40)), ('patients below 40', (yd == 1) & (aged < 40))):
    i = np.where(k)[0]; x = np.array([dbal[j].mean() - dunb[j].mean() for j in (g.choice(i, len(i)) for _ in range(2000))]); print(n, len(i), 'positive, without / with balancing', dunb[i].mean().round(3), dbal[i].mean().round(3), 'difference', (dbal[i].mean() - dunb[i].mean()).round(3), np.quantile(x, [.025, .975]).round(3), 'McNemar P', mcnemar(yd[i], dbal[i], dunb[i]))
for lo, hi in ((0, 40), (40, 200)): k = (ye == 1) & (ea >= lo) & (ea < hi); print('VOICED patients', lo, k.sum(), 'without / with', PE.pred_no_age_weighting.values[k].mean().round(3), PE.pred_full.values[k].mean().round(3))
for n in ('full', 'no_age_weighting'):   # one decision limit per age group would change the numbers: sensitivity at a fixed false alarm rate
    for lo, hi in ((0, 40), (40, 200)):
        k = (aged >= lo) & (aged < hi); x, t, _ = roc_curve(yd[k], PI['p_' + n].values[k]); print(n, 'age', lo, 'sensitivity at 20% false alarms', t[x <= .2].max().round(3))
for m in ('hubert', 'wav2vec2'):
    Z = np.load(f'work/aud_{m}.npz')
    for n, y, x, q, p0, q0 in (('SVD', yd, Z['bal'], Z['dbal'], f, dbal), ('VOICED', ye, Z['ebal'], Z['debal'], PE.p_full.values, PE.pred_full.values)):
        B = [A(y[i], x[i]) for i in (np.r_[g.choice(np.where(y == 0)[0], (y == 0).sum()), g.choice(np.where(y == 1)[0], (y == 1).sum())] for _ in range(1000))]; print(m, n, A(y, x).round(3), np.quantile(B, [.025, .975]).round(3), 'difference', (A(y, p0) - A(y, x)).round(3), 'DeLong', delong(y, p0, x)[1].round(4), 'McNemar', np.round(mcnemar(y, q0, q), 4), 'sensitivity', q[y == 1].mean().round(3), 'specificity', (1 - q[y == 0].mean()).round(3))
