"""Three checks with the four standard models on the 35 features (exploratory, same outer and inner folds as the main analysis).
 corrections: is the result special to overlap weights? Compared with inverse probability weights (limited at the 1st and 99th percentile), training only on pairs
              of the same sex and at most 3 years apart, and features from which age and sex were removed (linear fit in the healthy training speakers).
 tuned      : settings chosen inside every training part by 4-fold cross-validation (AUC; with balancing: AUC with the overlap weights).
AUC values, link with age and pairs of similar age are calculated from the test-fold scores, as in the main analysis.
Usage: python scripts/other_corrections.py [processes]"""
import sys, pickle, time; sys.path.insert(0, 'scripts')
from core import *
GRID = dict(LR=[dict(C=c) for c in (.001, .01, .1, 1, 10)], SVM=[dict(C=c, gamma=g) for c in (.1, 1, 10) for g in (.003, .01, .03)], RF=[dict(min_samples_leaf=l, max_features=m) for l in (3, 10, 30) for m in ('sqrt', .5)], GB=[dict(learning_rate=l, max_leaf_nodes=n) for l in (.02, .05, .1) for n in (4, 8, 16)])
NAME = dict(LR='LogReg', SVM='SVM-RBF', RF='RandomForest', GB='GradientBoosting')
def norm(w, y): w = w.copy(); [w.__setitem__(y == c, w[y == c] * len(y) / 2 / w[y == c].sum()) for c in (0, 1)]; return w
def propensity(y, a, s): q = (a - a.mean()) / a.std(); Z = np.c_[q, q * q, s, q * s]; return LogisticRegression(max_iter=1000).fit(Z, y).predict_proba(Z)[:, 1]
def ipw(y, a, s): e = propensity(y, a, s); w = np.where(y == 1, 1 / e, 1 / (1 - e)); return norm(np.clip(w, *np.quantile(w, [.01, .99])), y)
def pairs(y, a, s, seed):
    g = np.random.default_rng(seed); free = set(np.where(y == 1)[0]); o = []
    for x in g.permutation(np.where(y == 0)[0]):
        c = [q for q in free if s[q] == s[x] and abs(a[q] - a[x]) <= 3]
        if c: q = min(c, key=lambda q: abs(a[q] - a[x])); free.remove(q); o += [x, q]
    return np.array(o)
def ens(X, y, a, s, m, how, seed, XT, aT, sT):
    out = []
    for k, (i, _) in enumerate(StratifiedKFold(INNER, shuffle=True, random_state=seed).split(X, y)):
        Xi, yi, ai, si, Xt = X[i], y[i], a[i], s[i], XT; w = weights(yi, ai, si, False)
        if how == 'overlap': w = weights(yi, ai, si)
        if how == 'ipw': w = ipw(yi, ai, si)
        if how == 'pairs': j = pairs(yi, ai, si, seed * 10 + k); Xi, yi, w = Xi[j], yi[j], np.ones(len(j))
        if how == 'residual':
            T = lambda a, s: np.c_[np.ones(len(a)), a, a * a / 100, s, a * s]; med = np.nanmedian(Xi, 0); Xi, Xt = (np.where(np.isnan(q), med, q) for q in (Xi, Xt)); h = yi == 0
            B = np.linalg.lstsq(T(ai[h], si[h]), Xi[h], rcond=None)[0]; Xi, Xt = Xi - T(ai, si) @ B, Xt - T(aT, sT) @ B
        out.append(logit(fit_model(Xi, yi, w, NAME[m], seed * 10 + k), Xt))
    return np.mean(out, 0)
def wauc(y, p, w): fpr, tpr, _ = roc_curve(y, p, sample_weight=w); return np.trapezoid(tpr, fpr)
def base(m, seed): return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), BASE[NAME[m]](seed))
def tuned(X, y, a, s, m, how, seed, XT):
    cv = list(StratifiedKFold(4, shuffle=True, random_state=900000 + seed).split(X, y)); W = lambda i: weights(y[i], a[i], s[i], how == 'overlap'); best = []
    for g in GRID[m]:
        r = []
        for i, j in cv: e = base(m, seed); e[-1].set_params(**g); fit_w(e, X[i], y[i], W(i)); r.append(wauc(y[j], logit(e, X[j]), W(j)))
        best.append(np.mean(r))
    g = GRID[m][int(np.argmax(best))]; out = []
    for k, (i, _) in enumerate(StratifiedKFold(INNER, shuffle=True, random_state=seed).split(X, y)):
        e = base(m, seed * 10 + k); e[-1].set_params(**g); fit_w(e, X[i], y[i], W(i)); out.append(logit(e, XT))
    return np.mean(out, 0), g
def fit_w(e, X, y, w): return e.fit(X, y, **{e.steps[-1][0] + '__sample_weight': w})
def job(q, m, how, r, f):
    seed = 7000 + r if f is None else 1000 * r + f; tr = np.arange(len(yd)) if f is None else folds[5 * r + f][2]; te = None if f is None else folds[5 * r + f][3]
    XT, aT, sT = (Xe, EA, ES) if f is None else (Xd[te], aged[te], sexd[te])
    if q == 'tuned': z, g = tuned(Xd[tr], yd[tr], aged[tr], sexd[tr], m, how, seed, XT)
    else: z, g = ens(Xd[tr], yd[tr], aged[tr], sexd[tr], m, how, seed, XT, aT, sT), None
    return q, m, how, r, te, z, g
_a = np.load('work/age_sex.npz'); EA, ES = _a['voiced_age'], _a['voiced_male']
if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4; t = time.time(); J = [('corr', m, h) for m in NAME for h in ('none', 'overlap', 'ipw', 'pairs', 'residual')] + [('tuned', m, h) for m in NAME for h in ('none', 'overlap')]; O = {}
    for j in J:
        P, Q, G = np.zeros((5, len(yd))), np.zeros((5, len(ye))), []
        for q, m, h, r, te, z, g in Parallel(n)(delayed(job)(*j, r, f) for r in range(5) for f in (0, 1, 2, 3, 4, None)):
            if te is None: Q[r] = z
            else: P[r, te] = z
            G.append(g)
        O[j] = P, Q, G; print(*j, round(roc_auc_score(yd, P.mean(0)), 4), round(roc_auc_score(ye, Q.mean(0)), 4), round(time.time() - t), 's', flush=True); pickle.dump(O, open('work/other_corrections.pkl', 'wb'))
