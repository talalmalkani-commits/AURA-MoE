"""Models with all recordings of a session, and training on people of the same age and sex (ANALYSIS_PLAN_2.md, parts A and C).
One ensemble for each of the 13 recordings, with the folds, seeds, settings and weights of the main analysis. The scores of the test speakers
and the cross-fitted scores of the training speakers are saved for each recording; they are combined in all_recordings_summary.py.
Usage: python scripts/train_all_recordings.py <model> <training> <processes> [recordings] [file with embeddings]
  model: AURA LR SVM RF GB hubert wav2vec2     training: overlap | none | pairs (pairs only for AURA and LR)
Output: work/rec/<model>_<training>_<recording>.npz with Z (repeat, speaker), O (repeat, fold, speaker), E (repeat, VOICED voice; only for a_n)"""
import sys, os, time; sys.path.insert(0, 'scripts')
from core import *
torch.set_num_threads(1)
TYPES = [f'{v}_{p}' for v in 'aiu' for p in ('n', 'h', 'l', 'lhl')] + ['phrase']; VAR = dict(AURA='full', LR='LogReg', SVM='SVM-RBF', RF='RandomForest', GB='GradientBoosting', hubert='SSL', wav2vec2='SSL')
def ssl(s): return LogisticRegression(C=.01, max_iter=3000)
def table(m, rec, emb=None):
    """features of one recording for every speaker, in the order of the main analysis; missing recordings are rows of NaN"""
    if m in ('hubert', 'wav2vec2'):
        d = np.load(emb); assert list(d['id']) == list(dev.id) or set(d['id']) == set(dev.id); o = pd.Series(range(len(d['id'])), d['id']).loc[dev.id].values
        return d[m][o, list(d['types']).index(rec)].astype(float)
    d = pd.read_csv('work/res/svd_all_recordings.csv.gz'); d = d[d.rec == rec].drop_duplicates('id').set_index('id'); return d.reindex(dev.id)[FEATS].values.astype(float)
def partners(y, a, s, d=3):
    """every pair of a healthy speaker and a patient of the same sex, at most d years apart; each healthy speaker has the same total weight"""
    H, P = np.where(y == 0)[0], np.where(y == 1)[0]; M = (s[H][:, None] == s[P][None]) & (abs(a[H][:, None] - a[P][None]) <= d); i, j = np.where(M); w = 1 / M.sum(1)[i]; return H[i], P[j], w / w.sum()
class PairLR:
    def __init__(s, X, y, a, sx):
        s.f = make_pipeline(SimpleImputer(strategy='median'), StandardScaler()).fit(X); Z = s.f.transform(X); h, p, w = partners(y, a, sx); D = Z[p] - Z[h]; k = np.arange(len(D)) % 2 == 0; D[k] *= -1
        s.c = LogisticRegression(C=.1, max_iter=2000, fit_intercept=False).fit(D, (~k).astype(int), sample_weight=w * len(y)).coef_[0]
    def score(s, X): return s.f.transform(X) @ s.c
def pair_torch(X, y, a, sx, seed):
    """AURA-MoE as in train_torch, but every loss compares a patient with a healthy speaker of the same age and sex"""
    torch.manual_seed(seed); m = AuraMoE(X, 'full'); Xt = torch.tensor(X, dtype=torch.float32); h, p, w = partners(y, a, sx); h, p, w = torch.tensor(h), torch.tensor(p), torch.tensor(w, dtype=torch.float32)
    opt = torch.optim.AdamW(m.parameters(), lr=.01, weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, .02, total_steps=EPOCHS); los = lambda o: (F.softplus(o[h] - o[p]) * w).sum()
    for _ in range(EPOCHS):
        m.train(); out, L, q, *_ = m(Xt, True); loss = los(out) + .2 * (sum(los(L[:, i]) for i in range(L.shape[1])) + los(q))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 2.); opt.step(); sch.step()
    return m.eval()
def ens(X, y, a, s, v, how, seed):
    import core; core.BASE['SSL'] = ssl                    # set here, so that every worker process has it
    if how != 'pairs': return fit_ensemble(X, y, a if how == 'overlap' else np.full(len(y), np.nan), s, v, seed)
    return [(PairLR(X[i], y[i], a[i], s[i]) if v == 'LogReg' else pair_torch(X[i], y[i], a[i], s[i], seed * 10 + k)) for k, (i, _) in enumerate(StratifiedKFold(INNER, shuffle=True, random_state=seed).split(X, y))]
def sc(ms, X): return np.mean([m.score(X) for m in ms], 0) if isinstance(ms[0], PairLR) else score(ms, X)
def one(rec, m, how, r, f, emb):
    X = table(m, rec, emb); has = np.isfinite(X).any(1); v = VAR[m]; tr, te = (np.arange(len(yd)), None) if f is None else folds[5 * r + f][2:]; seed = 7000 + r if f is None else 1000 * r + f
    k = tr[has[tr]]; ms = ens(X[k], yd[k], aged[k], sexd[k], v, how, seed)
    if f is None: XE = Xe if m not in ('hubert', 'wav2vec2') else None; return rec, r, f, None, sc(ms, XE)
    z = np.full(len(yd), np.nan); o = z.copy(); t = te[has[te]]; z[t] = sc(ms, X[t])
    for j, (a, b) in enumerate(StratifiedKFold(INNER, shuffle=True, random_state=500000 + seed).split(tr, yd[tr])):      # the same parts for every recording
        a, b = tr[a], tr[b]; a, b = a[has[a]], b[has[b]]; o[b] = sc(ens(X[a], yd[a], aged[a], sexd[a], v, how, 10000000 + seed * 10 + j), X[b])
    return rec, r, f, z, o
if __name__ == '__main__':
    m, how, P = sys.argv[1], sys.argv[2], int(sys.argv[3]); R = sys.argv[4].split(',') if len(sys.argv) > 4 and sys.argv[4] != 'all' else TYPES; emb = sys.argv[5] if len(sys.argv) > 5 else None; os.makedirs('work/rec', exist_ok=True); t = time.time()
    R = [q for q in R if not os.path.exists(f'work/rec/{m}_{how}_{q}.npz')]; W = {q: [] for q in R}
    J = [(q, m, how, r, f, emb) for q in R for r in range(REPEATS) for f in (0, 1, 2, 3, 4) + ((None,) if q == 'a_n' and emb is None else ())]
    for o in Parallel(P, return_as='generator')(delayed(one)(*j) for j in J):
        W[o[0]].append(o)
        if len(W[o[0]]) == sum(j[0] == o[0] for j in J):
            Z = np.full((5, len(yd)), np.nan); O = np.full((5, 5, len(yd)), np.nan); E = np.full((5, len(ye)), np.nan)
            for _, r, f, z, x in W.pop(o[0]):
                if f is None: E[r] = x
                else: i = np.isfinite(z); Z[r, i] = z[i]; O[r, f] = x
            np.savez_compressed(f'work/rec/{m}_{how}_{o[0]}.npz', Z=Z.astype(np.float32), O=O.astype(np.float32), E=E.astype(np.float32)); p = Z.mean(0); i = np.isfinite(p); print(o[0], m, how, i.sum(), 'AUC', round(roc_auc_score(yd[i], p[i]), 4), round(time.time() - t), 's', flush=True)
