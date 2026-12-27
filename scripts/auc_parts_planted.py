"""Known-answer test with real voices and planted labels (ANALYSIS_PLAN_2.md, B6). Only healthy SVD speakers are used.
A speaker with a planted label has a true counterpart: the score of the same voice before the planted change. The true age-sex part is therefore known.
Usage: python scripts/auc_parts_planted.py <processes> <draws> <bootstrap samples>   Result: work/res/table_split_planted.csv"""
import sys; sys.path.insert(0, 'scripts')
from core import *
from auc_parts import *
h = yd == 0; X0, A, S = Xd[h], aged[h], sexd[h]; med = np.nanmedian(X0, 0); X0 = np.where(np.isfinite(X0), X0, med); SD = X0.std(0)
SHIFT = {'jitter_local': 1, 'jitter_rap': 1, 'jitter_ppq5': 1, 'shimmer_local': 1, 'shimmer_apq3': 1, 'shimmer_apq5': 1, 'hnr_mean': -1, 'cpps': -1, 'f0_sd_st': 1, 'spec_flatness': 1}
D = np.array([SHIFT.get(f, 0) for f in FEATS]) * SD * .5
MOD = dict(LR=lambda s: LogisticRegression(C=.1, max_iter=2000), RF=lambda s: RandomForestClassifier(150, min_samples_leaf=3, random_state=s))
def draw(case, m, seed, nb):
    g = np.random.default_rng(seed); n = len(A)
    e = 1 / (1 + np.exp(-(-.6 + 1.3 * (A - 28) / 10))) if case != 'Only disorder' else np.full(n, .4); y = (g.random(n) < e).astype(int)      # label by age, or by chance
    k = np.where((y == 1) & (case != 'Only age'), g.uniform(0, 2, n), 0); X = X0 + k[:, None] * D; s, c = np.zeros(n), np.zeros(n)                # planted change with a different severity for each speaker
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        w = np.where(y[a] == 1, .5 / y[a].mean(), .5 / (1 - y[a].mean())); f = make_pipeline(StandardScaler(), MOD[m](seed)); f.fit(X[a], y[a], **{f.steps[-1][0] + '__sample_weight': w}); s[b], c[b] = logit(f, X[b]), logit(f, X0[b])
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]; Z = design(A, S); H = lambda v: placement(s[i0], v, np.ones(len(i0))).mean(); true, auc = H(c[i1]), H(s[i1]); r = parts(s[i0], s[i1], Z[i0], Z[i1])
    B = [parts(s[i0], s[i1], Z[i0], Z[i1], np.bincount(g.integers(0, len(i0), len(i0)), minlength=len(i0)).astype(float), np.bincount(g.integers(0, len(i1), len(i1)), minlength=len(i1)).astype(float)) for _ in range(nb)]
    return auc, true, {q: (r[q], *np.quantile([b[q] for b in B], [.025, .975]), *np.quantile([b['auc'] - b[q] for b in B], [.025, .975])) for q in ('reg', 'odds', 'both')}
if __name__ == '__main__':
    P, N, NB = map(int, sys.argv[1:4]); rows = []
    for case in ('Only age', 'Only disorder', 'Age and disorder'):
        for m in MOD:
            R = Parallel(P)(delayed(draw)(case, m, 5000 + i, NB) for i in range(N)); a, t = np.array([r[0] for r in R]), np.array([r[1] for r in R]); T = t.mean() if case != 'Only disorder' else .5; V = (a - t).mean() if case != 'Only age' else 0
            for q in ('reg', 'odds', 'both'):
                E = np.array([r[2][q] for r in R]); rows.append(dict(case=case, model=m, estimator=q, auc=a.mean(), true_demographic=t.mean() - .5, estimated_demographic=E[:, 0].mean() - .5, true_voice=(a - t).mean(), estimated_voice=(a - E[:, 0]).mean(), rmse=np.sqrt(((E[:, 0] - t) ** 2).mean()),
                    cover_demographic=((E[:, 1] <= T) & (T <= E[:, 2])).mean(), cover_voice=((E[:, 3] <= V) & (V <= E[:, 4])).mean(), draws=N, bootstrap=NB))
            pd.DataFrame(rows).to_csv('work/res/table_split_planted.csv', index=False)
    print(pd.DataFrame(rows).round(3).to_string())
