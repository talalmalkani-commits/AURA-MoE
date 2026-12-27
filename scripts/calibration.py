"""Calibration and decisions of each single ensemble (the object that was calibrated), averaged over the five repeats, with speakers resampled.
Also compares three ways to calibrate AURA-MoE: scores of single inner networks, cross-fitted ensembles (used in the paper), and a separate 25% of the training speakers.
Usage: calibration.py models | methods | separate (the last one trains the networks for the third way first)"""
import sys, pickle; sys.path.insert(0, 'scripts')
from core import *
from sklearn.model_selection import train_test_split
from scipy.optimize import brentq
SH = np.log((yd == 1).sum() / (yd == 0).sum())                      # log odds of a disorder in the SVD training speakers
def line(p, y):
    l = np.log(p / (1 - p)); s = LogisticRegression(C=1e6, max_iter=500).fit(l[:, None], y).coef_[0, 0]; return brentq(lambda a: (1 / (1 + np.exp(-(a + l)))).mean() - y.mean(), -10, 10), s
def stat(P, T, y):
    o = []
    for p, t in zip(P, T):
        p = np.clip(p, 1e-6, 1 - 1e-6); d = p >= t; pr = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + SH))); a, s = line(p, y); a2, _ = line(pr, y); se, sp = d[y == 1].mean(), 1 - d[y == 0].mean()
        o.append(dict(AUC=roc_auc_score(y, p), Sens=se, Spec=sp, BalAcc=(se + sp) / 2, MCC=matthews_corrcoef(y, d), Brier=((p - y) ** 2).mean(), ECE=ece(y, p), Intercept=a, Slope=s, Brier_prior=((pr - y) ** 2).mean(), ECE_prior=ece(y, pr), Intercept_prior=a2))
    return pd.DataFrame(o).mean()
def show(n, P, T, y, B=500):
    g = np.random.default_rng(42); h, d = np.where(y == 0)[0], np.where(y == 1)[0]; m = stat(P, T, y); T = np.broadcast_to(T, P.shape); R_ = pd.DataFrame([stat(P[:, i], T[:, i], y[i]) for i in (np.r_[g.choice(h, len(h)), g.choice(d, len(d))] for _ in range(B))])
    return n, '  '.join(f'{k} {m[k]:.3f} ({R_[k].quantile(.025):.3f} to {R_[k].quantile(.975):.3f})' for k in m.index)
def sep(use, r, k):
    torch.set_num_threads(1); tr, te = (np.arange(len(yd)), None) if k is None else folds[5 * r + k][2:]; seed = 60000 + 1000 * r + (9 if k is None else k); a = aged if use else np.full(len(yd), np.nan)
    f, c = train_test_split(tr, test_size=.25, stratify=yd[tr], random_state=seed); ms = fit_ensemble(Xd[f], yd[f], a[f], sexd[f], 'full', seed); z = score(ms, Xd[c])[:, None]
    pl = LogisticRegression(C=1e3, class_weight='balanced').fit(z, yd[c]); p = pl.predict_proba(z)[:, 1]; x, t, h = roc_curve(yd[c], p); return use, r, te, pl.predict_proba(score(ms, Xe if k is None else Xd[te])[:, None])[:, 1], float(np.clip(h[np.argmax(t - x)], .01, .99))
if __name__ == '__main__':
    q = sys.argv[1]; J = []; RUN = lambda v, w: pickle.load(open(f'work/runs/main_{v}_{w}.pkl', 'rb'))
    if q == 'separate':
        o = {u: dict(P=np.zeros((5, len(yd))), T=np.zeros((5, len(yd))), Pe=np.zeros((5, len(ye))), Te=np.zeros((5, len(ye)))) for u in (1, 0)}
        for u, r, te, p, t in Parallel(4)(delayed(sep)(u, r, k) for u in (1, 0) for r in range(5) for k in (0, 1, 2, 3, 4, None)):
            if te is None: o[u]['Pe'][r], o[u]['Te'][r] = p, t
            else: o[u]['P'][r, te], o[u]['T'][r, te] = p, t
        pickle.dump(o, open('work/separate_calibration.pkl', 'wb'))
    if q == 'models':
        for v, w in [('full', 1), ('full', 0)] + [(m, 1) for m in ('LogReg', 'SVM-RBF', 'RandomForest', 'GradientBoosting', 'hubert', 'wav2vec2')]: o = RUN(v, w); J += [(f'{n} {v} balanced={w}', o[a], o[b], y) for n, a, b, y in (('SVD', 'P', 'T', yd), ('VOICED', 'Pe', 'Te', ye))]
    if q == 'methods':
        old = pickle.load(open('work/single_network_calibration.pkl', 'rb')); new = RUN('full', 1); s = pickle.load(open('work/separate_calibration.pkl', 'rb'))[1]
        for m, o in (('single networks', old), ('cross-fitted ensembles', new), ('separate 25%', s)): J += [(f'{n} {m}', o[a], o[b], y) for n, a, b, y in (('SVD', 'P', 'T', yd), ('VOICED', 'Pe', 'Te', ye))]
    for n, t in Parallel(4)(delayed(show)(*j) for j in J): print(n, '\n   ', t, flush=True)
