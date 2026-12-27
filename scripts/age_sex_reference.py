"""Age and sex alone (no voice). Main reference: logistic regression on age, age squared, sex and age x sex, trained like the voice models:
same 25 test folds and average over five repeats in SVD, then trained on all SVD speakers and applied unchanged to VOICED.
Also: age itself and sex itself without any training, age within each sex, the random forest of the original check, and three recording properties."""
import sys; sys.path.insert(0, 'scripts')
from core import *
def terms(a, m, ref): q = (a - ref.mean()) / ref.std(); return np.c_[q, q * q, m, q * m]
def cv(X, y, make):
    P = np.zeros((5, len(y)))
    for r in range(5):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(X, y): P[r, te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return P
def ci(y, p): g = np.random.default_rng(42); h, d = np.where(y == 0)[0], np.where(y == 1)[0]; return np.quantile([roc_auc_score(y[i], p[i]) for i in (np.r_[g.choice(h, len(h)), g.choice(d, len(d))] for _ in range(2000))], [.025, .975]).round(3)
def say(n, y, p, P=None): print(f'{n:52s} {roc_auc_score(y, p):.3f} {ci(y, p)}', '' if P is None else f'single repeats {min(roc_auc_score(y, q) for q in P):.3f} to {max(roc_auc_score(y, q) for q in P):.3f}', flush=True)
forest = lambda: make_pipeline(SimpleImputer(), StandardScaler(), RandomForestClassifier(300, min_samples_leaf=5, random_state=0)); logistic = lambda: LogisticRegression(max_iter=1000)
if __name__ == '__main__':
    ea = ext.age.values.astype(float); es = (ext.sex == 'M').values.astype(float); print('VOICED speakers without age', np.isnan(ea).sum()); ea = np.where(np.isnan(ea), np.nanmedian(ea), ea)
    say('SVD age itself, no training', yd, aged); P = cv(terms(aged, sexd, aged), yd, logistic); say('SVD age and sex, logistic', yd, P.mean(0), P)
    F_ = cv(np.c_[aged, sexd], yd, forest); say('SVD age and sex, forest', yd, F_.mean(0), F_); Q = cv(dev[['q_dur', 'q_rms', 'q_crest']].values, yd, forest); say('SVD recording properties, forest', yd, Q.mean(0), Q)
    say('VOICED age itself, no training', ye, ea); pe = logistic().fit(terms(aged, sexd, aged), yd).predict_proba(terms(ea, es, aged))[:, 1]; say('VOICED age and sex, logistic frozen from SVD', ye, pe)
    P2 = cv(np.c_[ea, es], ye, forest); say('VOICED age and sex, forest inside VOICED', ye, P2.mean(0), P2); Q = cv(ext[['q_dur', 'q_rms', 'q_crest']].values, ye, forest); say('VOICED recording properties, forest', ye, Q.mean(0), Q)
    say('SVD sex itself (men higher)', yd, sexd); say('VOICED sex itself (men higher)', ye, es)
    for k, n in ((0, 'women'), (1, 'men')): say(f'SVD age itself, {n} only', yd[sexd == k], aged[sexd == k]); say(f'VOICED age itself, {n} only', ye[es == k], ea[es == k])
    np.savez('work/age_sex.npz', svd=P.mean(0), voiced=pe, forest=F_.mean(0), voiced_age=ea, voiced_male=es)
    for n, y, p, S in (('SVD', yd, P.mean(0), PI), ('VOICED', ye, pe, PE)):
        for v in ('full', 'no_age_weighting', 'RandomForest', 'LogReg'): print(n, 'reference minus', v, np.round(delong(y, p, S['p_' + v].values), 4))
    for v in ('full', 'no_age_weighting', 'LogReg', 'RandomForest'): h = ye == 0; print('VOICED score-age correlation', v, 'healthy', np.round(stats.spearmanr(ea[h], PE['p_' + v][h]), 3), 'patients', np.round(stats.spearmanr(ea[~h], PE['p_' + v][~h]), 3))
