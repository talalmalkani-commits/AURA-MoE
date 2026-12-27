"""Trains every model of the paper with cross-fitted ensemble calibration (see fit_bundle in the notebook).
Each run is a complete nested cross-validation in SVD plus five final models applied to VOICED.
Usage: python scripts/train_all.py main|restricted|starts|bandwidth [number of processes] [folder with the two embedding files]
Output: one file per run in work/runs/ (scores, probabilities, thresholds, calibration constants)."""
import sys, os, pickle, re, time; sys.path.insert(0, 'scripts')
from core import *
import core
torch.set_num_threads(1); EMB = sys.argv[3] if len(sys.argv) > 3 else 'emb'; OUT = 'work/runs/'; os.makedirs(OUT + 'models', exist_ok=True)
pat = r'Vox senilis|Gesangsstimme|Sängerstimme|Balbuties|Poltersyndrom|Non-fluency|Rhinophonie'
only = dev.dx.apply(lambda s: s != 'healthy' and all(re.search(pat, t) for t in s.split(', '))).values      # labels that are not laryngeal disorders
short = dev.win_s.values < 1
KEEP = {'excl69': ~only, 'long': ~short, 'age40': aged >= 40, 'age30_60': (aged >= 30) & (aged <= 60), 'agelt40': aged < 40}
STD = dict(LR='LogReg', SVM='SVM-RBF', RF='RandomForest', GB='GradientBoosting')

class Control(QPhysMoE):
    """Simpler designs with the same scaling, loss, optimiser, epochs and inner folds."""
    def __init__(s, X, kind):
        QPhysMoE.__init__(s, X, 'no_quantum'); s.k = kind; d = len(FEATS)
        mlp = lambda d, h: nn.Sequential(nn.Dropout(.1), nn.Linear(d, h), nn.Tanh(), nn.Dropout(.2), nn.Linear(h, 1))
        if kind.startswith('mlp'): s.net = mlp(d, int(kind[3:])); s.ex = nn.ModuleList(); s.gate = None; s.q = None
        if kind == 'moe_all': s.ex = nn.ModuleList([mlp(d, 3) for _ in range(3)]); s.q = None                  # every expert sees all features
        if kind == 'groups_fixed': s.gate = None; s.q = None
    def forward(s, x, parts=False):
        z = s.standardise(x)
        if s.k.startswith('mlp'): return (s.net(z).squeeze(-1), None) if parts else s.net(z).squeeze(-1)
        L = torch.stack([e(z if s.k == 'moe_all' else z[:, SLICES[g]]).squeeze(-1) for e, g in zip(s.ex, EXPERTS)], 1)
        w = torch.softmax(s.gate(z), 1) if s.gate is not None else torch.full_like(L, 1 / 3); o = (w * L).sum(1); return (o, L) if parts else o
def train_control(X, y, sw, kind, seed):
    torch.manual_seed(seed); m = Control(X, kind); Xt, yt, wt = (torch.tensor(np.asarray(a), dtype=torch.float32) for a in (X, y, sw))
    opt = torch.optim.AdamW(m.parameters(), lr=.01, weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, .02, total_steps=EPOCHS)
    bce = lambda o: (F.binary_cross_entropy_with_logits(o, yt, reduction='none') * wt).mean()
    for _ in range(EPOCHS):
        m.train(); o, L = m(Xt, True); loss = bce(o) + (0 if L is None else .2 * sum(bce(L[:, i]) for i in range(3)))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 2.); opt.step(); sch.step()
    return m.eval()
_train = core.train_torch
def train_any(X, y, sw, v, seed): return train_control(X, y, sw, v[4:], seed) if v.startswith('ctl_') else _train(X, y, sw, v, seed)
def features_for(tag):
    k = tag.split('|')
    if k[1] in ('hubert', 'wav2vec2'): return tuple(np.load(f'{EMB}/emb_{c}.npz')[k[1]].astype(float).mean(1) for c in ('svd', 'voiced'))
    if k[0] in ('winwide', 'winwhole'): return pd.read_csv(f'work/win/svd_{k[0]}.csv').set_index('id').loc[dev.id][FEATS].values.astype(float), Xe      # 60 to 7,800 Hz, or the whole recording (kaggle_bandwidth.py); SVD only, the VOICED value has no meaning
    if k[0].startswith('win'): return tuple(pd.read_csv(f'work/win/{c}_{k[0]}.csv').set_index('id').loc[d.id][FEATS].values.astype(float) for c, d in (('svd', dev), ('voiced', ext)))
    return Xd, Xe
def one(tag, v, keep, start, use_w, r, f):
    """one ensemble: f = outer fold, or f = None for a final model trained on all speakers"""
    core.train_torch = train_any; core.BASE['SSL'] = lambda s: LogisticRegression(C=.01, max_iter=3000)
    k = np.arange(len(yd)) if keep is None else np.where(KEEP[keep])[0]; XI, XE = features_for(tag); X = XI[k]; y, sx = yd[k], sexd[k]
    a = (aged if use_w else np.full(len(yd), np.nan))[k]
    if f is None: tr, te, seed = np.arange(len(k)), None, 7000 + r + start * 100003
    else: tr, te = list(StratifiedKFold(OUTER, shuffle=True, random_state=SEED + r).split(X, y))[f]; seed = 1000 * r + f + start * 100003
    B = core.fit_bundle(X[tr], y[tr], a[tr], sx[tr], v, seed); z = score(B['models'], XE if f is None else X[te])
    if tag.startswith('main') and tag.split('|')[1] in ('full', 'no_quantum', 'classical_twin', *STD.values()): pickle.dump(B, open(f'{OUT}models/{tag.replace("|", "_")}_{r}_{f}.pkl', 'wb'))
    return tag, r, f, k, te, z, {x: B[x] for x in ('a', 'b', 'thr', 'q')}
def assemble(tag, R):
    k = R[0][3]; P = np.zeros((5, len(k))); T, Z, A, Q0, Q1 = (P.copy() for _ in range(5)); n = len(ye); E = np.zeros((5, n)); ET, EZ, EA, E0, E1 = (E.copy() for _ in range(5))
    for _, r, f, _, te, z, c in R:
        p = 1 / (1 + np.exp(-(c['a'] * z + c['b']))); t = (P, T, Z, A, Q0, Q1) if f is not None else (E, ET, EZ, EA, E0, E1); i = te if f is not None else slice(None)
        for M, x in zip(t, (p, c['thr'], z, c['a'], *c['q'])): M[r, i] = x
    pickle.dump(dict(k=k, P=P, T=T, Z=Z, A=A, Q0=Q0, Q1=Q1, Pe=E, Te=ET, Ze=EZ, Ae=EA, Q0e=E0, Q1e=E1), open(OUT + tag.replace('|', '_') + '.pkl', 'wb'))
    p = P.mean(0); return round(roc_auc_score(yd[k], p), 4), round(roc_auc_score(ye, E.mean(0)), 4)
if __name__ == '__main__':
    J = []; part = sys.argv[1]
    if part == 'main':
        J += [(f'main|{v}|1', v, None, 0, 1) for v in ('full', *BASE, 'no_quantum', 'classical_twin', 'ungated_quantum', 'uniform_gate', 'only_perturbation', 'only_noise', 'only_spectral', 'only_quantum')]
        J[1:1] = [(f'main|{v}|0', v, None, 0, 0) for v in ('full', *BASE)] + [(f'main|{k}|{w}', 'SSL', None, 0, w) for k in ('hubert', 'wav2vec2') for w in (1, 0)]
    if part == 'restricted':
        J += [(f'{c}|{n}|{w}', v, c, 0, w) for n, v in dict(AURA='full', **STD).items() for c in KEEP for w in (1, 0)]
        J += [(f'win{w}|AURA|1', 'full', None, 0, 1) for w in ('0.39', '2.0')]
    if part == 'bandwidth':
        J += [(f'{t}|{n}|{w}', v, None, 0, w) for t in ('winwide', 'winwhole') for n, v in (('AURA', 'full'), ('LR', 'LogReg'), ('RF', 'RandomForest')) for w in (1, 0)]
    if part == 'starts':
        J += [(f'start{s}|{v}|1', v, None, s, 1) for s in range(5) for v in ('ctl_mlp12', 'ctl_mlp64', 'ctl_moe_all', 'ctl_groups_fixed')]
        J += [(f'start{s}|{v}|{w}', v, None, s, w) for s in range(1, 5) for v, w in (('full', 1), ('full', 0), ('classical_twin', 1), ('no_quantum', 1), ('uniform_gate', 1))]
    J = [j for j in J if not os.path.exists(OUT + j[0].replace('|', '_') + '.pkl')]; t = time.time(); W = {j[0]: [] for j in J}
    gen = Parallel(int(sys.argv[2]) if len(sys.argv) > 2 else 4, return_as='generator')(delayed(one)(*j, r, f) for j in J for r in range(REPEATS) for f in (0, 1, 2, 3, 4, None))
    for o in gen:
        W[o[0]].append(o)
        if len(W[o[0]]) == 30: print(round(time.time() - t), o[0], *assemble(o[0], W.pop(o[0])), flush=True)
    print('done', flush=True)
