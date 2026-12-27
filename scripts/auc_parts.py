"""Splits the AUC of a score into an age-sex part and a voice part (ANALYSIS_PLAN_2.md, part B).
H(s) = share of healthy speakers with a score below s (ties count half), so AUC = mean of H(S) in patients.
A_dem = mean over patients of g(Z), g(z) = E[H(S) | Z = z, healthy]: the AUC that the score would reach if every patient had the
voice score of a healthy person of the same age and sex.   AUC - 0.5 = (A_dem - 0.5) + (AUC - A_dem).
Three estimators of A_dem: 'reg' (regression of H on age and sex), 'odds' (healthy speakers weighted by the odds of being a patient), 'both' (doubly robust)."""
import numpy as np

def design(age, sex): a = (np.asarray(age, float) - 45) / 15; s = np.asarray(sex, float); return np.c_[np.ones(len(a)), a, a * a, s, a * s]
def placement(s0, s, w0):
    """weighted share of healthy scores s0 below s"""
    o = np.argsort(s0, kind='stable'); v = s0[o]; c = np.r_[0, np.cumsum(w0[o])]; return (c[np.searchsorted(v, s, 'left')] + c[np.searchsorted(v, s, 'right')]) / 2 / c[-1]
def odds(X0, X1, w0, w1, it=25):
    """odds of being a patient for healthy speakers, from a logistic regression with a very small penalty"""
    X = np.r_[X0, X1]; y = np.r_[np.zeros(len(X0)), np.ones(len(X1))]; w = np.r_[w0, w1]; b = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30))); g = X.T @ (w * (y - p)) - 1e-3 * b; d = np.linalg.solve((X * (w * p * (1 - p))[:, None]).T @ X + 1e-3 * np.eye(len(b)), g); b += d
        if abs(d).max() < 1e-6: break
    return np.exp(np.clip(X0 @ b, -30, 30))
def parts(s0, s1, X0, X1, w0=None, w1=None, how=('reg', 'odds', 'both')):
    """returns AUC and A_dem for each estimator; w0, w1 = bootstrap counts"""
    w0 = np.ones(len(s0)) if w0 is None else w0; w1 = np.ones(len(s1)) if w1 is None else w1
    H0, H1 = placement(s0, s0, w0), placement(s0, s1, w0); r = {'auc': (w1 @ H1) / w1.sum()}
    if 'reg' in how or 'both' in how:
        B = np.linalg.solve((X0 * w0[:, None]).T @ X0 + 1e-8 * np.eye(X0.shape[1]), X0.T @ (w0 * H0)); g0, g1 = np.clip(X0 @ B, 0, 1), np.clip(X1 @ B, 0, 1); m = (w1 @ g1) / w1.sum(); r['reg'] = m
    if 'odds' in how or 'both' in how:
        v = w0 * odds(X0, X1, w0, w1); v = v / v.sum(); r['odds'] = v @ H0
        if 'both' in how: r['both'] = m + v @ (H0 - g0)
    return r
def split(y, s, age, sex, how='reg', n=2000, seed=42):
    """AUC, age-sex part, voice part and share of the age-sex part, each with a 95% bootstrap interval (speakers drawn separately in each group)"""
    y = np.asarray(y); s = np.asarray(s, float); X = design(age, sex); i0, i1 = y == 0, y == 1; g = np.random.default_rng(seed)
    def one(a, b): r = parts(s[i0], s[i1], X[i0], X[i1], a, b, (how,)); return np.array([r['auc'], r[how], r[how] - .5, r['auc'] - r[how]])
    n0, n1 = i0.sum(), i1.sum(); e = one(None, None); B = np.array([one(np.bincount(g.integers(0, n0, n0), minlength=n0).astype(float), np.bincount(g.integers(0, n1, n1), minlength=n1).astype(float)) for _ in range(n)])
    return dict(zip(('auc', 'a_dem', 'demographic', 'voice'), zip(e, *np.quantile(B, [.025, .975], 0)))), B
