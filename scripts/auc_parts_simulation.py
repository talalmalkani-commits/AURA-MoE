"""Known-answer test of the split of the AUC: simulated scores with the ages and sexes of SVD or VOICED (ANALYSIS_PLAN_2.md, B5).
The true values are exact: for normal noise, P(S_i > S_j) is a normal probability, averaged over all pairs.
Usage: python scripts/auc_parts_simulation.py <processes> <simulations> <bootstrap samples>   Result: work/res/table_split_simulation.csv"""
import sys; sys.path.insert(0, 'scripts')
from core import *
from auc_parts import *
COH = {'SVD': (aged, sexd, yd), 'VOICED': (ext.age.values.astype(float), (ext.sex == 'M').values.astype(float), ye)}
z = lambda a: (a - 45) / 15
CASES = {                                       # name: (effect of age and sex, effect of the disorder, spread)
 'No effect': (lambda a, s: 0 * a, lambda a, s: 0 * a, lambda a: 1 + 0 * a),
 'Only age': (lambda a, s: .7 * z(a), lambda a, s: 0 * a, lambda a: 1 + 0 * a),
 'Only disorder': (lambda a, s: 0 * a, lambda a, s: .5 + 0 * a, lambda a: 1 + 0 * a),
 'Age and disorder': (lambda a, s: .5 * z(a), lambda a, s: .4 + 0 * a, lambda a: 1 + 0 * a),
 'Non-linear age': (lambda a, s: 1.2 / (1 + np.exp(-(a - 55) / 4)), lambda a, s: .4 + 0 * a, lambda a: 1 + 0 * a),
 'Age effect only in men': (lambda a, s: .7 * z(a) * s, lambda a, s: .4 + 0 * a, lambda a: 1 + 0 * a),
 'Spread grows with age': (lambda a, s: .5 * z(a), lambda a, s: .4 + 0 * a, lambda a: np.exp(.35 * z(a))),
 'Disorder effect grows with age': (lambda a, s: .5 * z(a), lambda a, s: .4 + .3 * z(a), lambda a: 1 + 0 * a)}
def truth(c, k):
    a, s, y = COH[c]; f, d, v = CASES[k]; m = f(a, s); q = v(a); i, j = np.where(y == 1)[0], np.where(y == 0)[0]; D = np.sqrt(q[i][:, None] ** 2 + q[j][None] ** 2)
    return stats.norm.cdf((m[i] + d(a, s)[i])[:, None] / D - m[j][None] / D).mean(), stats.norm.cdf((m[i][:, None] - m[j][None]) / D).mean()
def sim(c, k, seed, nb):
    a, s, y = COH[c]; g = np.random.default_rng(seed); J, I = np.where(y == 0)[0], np.where(y == 1)[0]; j, i = g.choice(J, len(J)), g.choice(I, len(I)); f, d, v = CASES[k]
    s0 = f(a[j], s[j]) + v(a[j]) * g.normal(size=len(j)); s1 = f(a[i], s[i]) + d(a[i], s[i]) + v(a[i]) * g.normal(size=len(i)); X0, X1 = design(a[j], s[j]), design(a[i], s[i])
    e = parts(s0, s1, X0, X1); B = [parts(s0, s1, X0, X1, np.bincount(g.integers(0, len(j), len(j)), minlength=len(j)).astype(float), np.bincount(g.integers(0, len(i), len(i)), minlength=len(i)).astype(float)) for _ in range(nb)]
    return e, {q: (*np.quantile([b[q] for b in B], [.025, .975]), *np.quantile([b['auc'] - b[q] for b in B], [.025, .975])) for q in ('reg', 'odds', 'both')}
if __name__ == '__main__':
    P, N, NB = map(int, sys.argv[1:4]); rows = []
    for c in COH:
        for k in CASES:
            A, D = truth(c, k); R = Parallel(P)(delayed(sim)(c, k, 10000 + r, NB) for r in range(N))
            for q in ('reg', 'odds', 'both'):
                x = np.array([r[0][q] for r in R]); v = np.array([r[0]['auc'] - r[0][q] for r in R]); CI = np.array([r[1][q] for r in R])
                rows.append(dict(cohort=c, case=k, estimator=q, true_auc=A, true_demographic=D - .5, true_voice=A - D, bias_demographic=x.mean() - D, rmse_demographic=np.sqrt(((x - D) ** 2).mean()), cover_demographic=((CI[:, 0] <= D) & (D <= CI[:, 1])).mean(),
                                 bias_voice=v.mean() - (A - D), rmse_voice=np.sqrt(((v - A + D) ** 2).mean()), cover_voice=((CI[:, 2] <= A - D) & (A - D <= CI[:, 3])).mean(), simulations=N, bootstrap=NB))
            pd.DataFrame(rows).to_csv('work/res/table_split_simulation.csv', index=False)
    T = pd.DataFrame(rows); print(T.round(3).to_string()); print(T.groupby(['cohort', 'estimator'])[['rmse_demographic', 'rmse_voice', 'cover_demographic', 'cover_voice']].agg(['mean', 'min', 'max']).round(3).to_string())
