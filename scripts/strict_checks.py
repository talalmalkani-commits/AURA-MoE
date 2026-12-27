"""Trains what the strict checks need, for all seven types of models, without (0) and with (1) age-sex weights.
 nested : the cross-fitted ensemble scores of the outer training speakers (used by strict_summary.py value). The test scores must be equal to those of train_all.py.
 fixed  : ONE fixed ensemble per outer fold. It is trained on 75% of the outer training part (four networks, each on three quarters of it), Platt scaling and the decision limit use the other 25%,
          and the same four networks score the test part. Calibration and test scores come from exactly the same predictor.
 parts10: cross-fitting with 10 instead of 4 calibration parts, so each network of the calibration ensembles sees 67.5% and not 56% of the outer training part (final networks: 75%).
Usage: python scripts/strict_checks.py nested|fixed|parts10 [processes] [folder with embeddings]"""
import sys, pickle, time, os; sys.path.insert(0, 'scripts')
import core
from core import *
from sklearn.model_selection import train_test_split
import train_all as TA
MODELS = dict(AURA=('main|full', 'full'), LR=('main|LogReg', 'LogReg'), SVM=('main|SVM-RBF', 'SVM-RBF'), RF=('main|RandomForest', 'RandomForest'), GB=('main|GradientBoosting', 'GradientBoosting'), hubert=('main|hubert', 'SSL'), wav2vec2=('main|wav2vec2', 'SSL'))
def platt(o, y):
    pl = LogisticRegression(C=1e3, class_weight='balanced').fit(o[:, None], y); p = pl.predict_proba(o[:, None])[:, 1]; fpr, tpr, th = roc_curve(y, p)
    return float(pl.coef_[0, 0]), float(pl.intercept_[0]), float(np.clip(th[np.argmax(tpr - fpr)], .01, .99))
def one(q, m, w, r, f):
    core.BASE['SSL'] = lambda s: LogisticRegression(C=.01, max_iter=3000); torch.set_num_threads(1); tag, v = MODELS[m]; XI, XE = TA.features_for(tag)
    tr = np.arange(len(yd)) if f is None else folds[5 * r + f][2]; X, y, a, sx = XI[tr], yd[tr], (aged if w else np.full(len(yd), np.nan))[tr], sexd[tr]; XT = XE if f is None else XI[folds[5 * r + f][3]]; seed = 7000 + r if f is None else 1000 * r + f
    if q == 'fixed':
        i, c = train_test_split(np.arange(len(y)), test_size=.25, stratify=y, random_state=60000 + seed); ms = core.fit_ensemble(X[i], y[i], a[i], sx[i], v, 60000 + seed); idx, o = c, score(ms, X[c])
    else:
        K = 10 if q == 'parts10' else INNER; o = np.zeros(len(y)); idx = np.arange(len(y))
        for k, (i, b) in enumerate(StratifiedKFold(K, shuffle=True, random_state=500000 + seed).split(X, y)): o[b] = score(core.fit_ensemble(X[i], y[i], a[i], sx[i], v, 10000000 + seed * 10 + k), X[b])
        ms = core.fit_ensemble(X, y, a, sx, v, seed) if q == 'nested' else None
    return q, m, w, r, f, dict(o=o, idx=tr[idx], z=None if ms is None else score(ms, XT), abt=platt(o, y[idx]))
if __name__ == '__main__':
    q = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 4; t = time.time(); os.makedirs('work/strict', exist_ok=True)
    for m in (('AURA', 'LR', 'SVM') if q == 'parts10' else MODELS):
        for w in (1, 0):
            fn = f'work/strict/{q}_{m}_{w}.pkl'
            if os.path.exists(fn): continue
            R_ = Parallel(n)(delayed(one)(q, m, w, r, f) for r in range(5) for f in (0, 1, 2, 3, 4, None)); pickle.dump({(x[3], x[4]): x[5] for x in R_}, open(fn, 'wb')); print(q, m, w, round(time.time() - t), 's', flush=True)
