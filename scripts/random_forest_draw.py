"""Why does the random forest differ between scikit-learn 1.6.1 and 1.9.1? One change is made alone, inside version 1.6.1: the speakers for each tree are drawn
with a chance proportional to their weight, and the tree is grown with the number of draws only (the rule in the source code of version 1.9.1 for max_samples=None).
Everything else is as in the main analysis: folds, weights, four forests per ensemble, 300 trees, smallest leaf 3. Usage: python scripts/random_forest_draw.py [processes]"""
import sys; sys.path.insert(0, 'scripts')
from core import *
from sklearn.tree import DecisionTreeClassifier
def forest(X, y, w, seed, how):
    g = np.random.default_rng(seed); n = len(y); T = []
    for _ in range(300):
        c = np.bincount(g.choice(n, n, p=w / w.sum()) if how == 'weighted draw' else g.integers(0, n, n), minlength=n).astype(float); c = c if how == 'weighted draw' else c * w
        T.append(DecisionTreeClassifier(max_features='sqrt', min_samples_leaf=3, random_state=int(g.integers(2 ** 31))).fit(X[c > 0], y[c > 0], sample_weight=c[c > 0]))
    return T
def job(r, f, tr, te, how):
    o = []
    for k, (i, _) in enumerate(StratifiedKFold(INNER, shuffle=True, random_state=1000 * r + f).split(Xd[tr], yd[tr])):
        i = tr[i]; m = SimpleImputer(strategy='median').fit(Xd[i]); T = forest(m.transform(Xd[i]), yd[i], weights(yd[i], aged[i], sexd[i]), (1000 * r + f) * 10 + k, how)
        p = np.clip(np.mean([t.predict_proba(m.transform(Xd[te]))[:, 1] for t in T], 0), 1e-4, 1 - 1e-4); o.append(np.log(p / (1 - p)))
    return np.mean(o, 0)
if __name__ == '__main__':
    h = yd == 0
    for how in ('equal draw, weights in the tree', 'weighted draw'):
        P = np.zeros((5, len(yd)))
        for (r, f, _, te), z in zip(folds, Parallel(int(sys.argv[1]) if len(sys.argv) > 1 else 4)(delayed(job)(*x, how) for x in folds)): P[r, te] = z
        p = P.mean(0); print(how, 'AUC', round(roc_auc_score(yd, p), 3), 'score and age in healthy speakers', round(stats.spearmanr(aged[h], p[h])[0], 2), flush=True)
