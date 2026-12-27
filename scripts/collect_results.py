"""Turns the runs of train_all.py into the prediction files and result tables that all other scripts read."""
import sys, pickle; sys.path.insert(0, 'scripts')
from core import *
L = lambda t: pickle.load(open('work/runs/' + t.replace('|', '_') + '.pkl', 'rb')); STD = ['LogReg', 'SVM-RBF', 'RandomForest', 'GradientBoosting']
V = ['full'] + STD + ['no_quantum', 'classical_twin', 'ungated_quantum', 'uniform_gate', 'only_perturbation', 'only_noise', 'only_spectral', 'only_quantum', 'no_age_weighting']
O = {v: L('main|full|0' if v == 'no_age_weighting' else f'main|{v}|1') for v in V}
INT = {v: dict(p=o['P'], t=o['T'], q0=o['Q0'], q1=o['Q1']) for v, o in O.items()}; EXT = {v: dict(p=o['Pe'], t=o['Te'], q0=o['Q0e'], q1=o['Q1e']) for v, o in O.items()}
VARIANTS = V
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); a = np.empty(len(p)); a[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p))))); return a
def table(S, y, name):
    pf, df = pooled(S['full']); T = []; H = []
    for v, (r, t) in zip(V, Parallel(4)(delayed(row)(S[v], S['full'], y, v) for v in V)): T.append(r); H += [t] if t else []
    T, H = pd.DataFrame(T), pd.DataFrame(H); H['DeLong_p_holm'], H['McNemar_p_holm'] = holm(H.DeLong_p), holm(H.McNemar_p)
    T.to_csv(R + f'table_{name}_performance.csv', index=False); H.to_csv(R + f'table_{name}_tests.csv', index=False); print('\n===', name); print(T.drop(columns='AUC_raw').to_string(index=False)); print(H.round(4).to_string(index=False), flush=True)
def row(s, f, y, v):
    p, d = pooled(s); pf, df = pooled(f); m = metrics(y, p, d); lo, hi = boot(y, p, d); r = {'model': v, **{k: f'{m[k]:.3f} ({lo[k]:.3f}-{hi[k]:.3f})' for k in m}, 'AUC_raw': m['AUC']}
    if v == 'full': return r, None
    a, b = delong(y, pf, p); return r, {'comparison': f'full vs {v}', 'delta_AUC': a, 'DeLong_p': b, 'McNemar_p': mcnemar(y, df, d)}
if __name__ == '__main__':
    table(INT, yd, 'internal'); table(EXT, ye, 'external')
    for n, d, S in (('internal', dev, INT), ('external', ext, EXT)):
        P = d[['id', 'y', 'age', 'sex', 'dx']].copy()
        for v in V: P['p_' + v], P['pred_' + v] = pooled(S[v])
        P.to_csv(R + f'predictions_{n}.csv', index=False)
    src = cut('rows = []\nfor name, d, S in [("internal"', '# %% [markdown]\n# ### Sensitivity analysis: label-free').replace('OUT / "', 'R + "'); exec(src, {**globals()})
    # with and without balancing, one file per type of model
    for k, v in dict(AURA='full', LR='LogReg', SVM='SVM-RBF', RF='RandomForest', GB='GradientBoosting', hubert='hubert', wav2vec2='wav2vec2').items():
        b, u = L(f'main|{v}|1'), L(f'main|{v}|0'); z = lambda P, T: ((P - T).mean(0) >= 0).astype(int)
        np.savez(f'work/aud_{k}.npz', bal=b['P'].mean(0), unb=u['P'].mean(0), dbal=z(b['P'], b['T']), dunb=z(u['P'], u['T']), ebal=b['Pe'].mean(0), eunb=u['Pe'].mean(0), debal=z(b['Pe'], b['Te']), deunb=z(u['Pe'], u['Te']))
    # networks of the main model, for the explanation scripts
    B = lambda r, f: pickle.load(open(f'work/runs/models/main_full_1_{r}_{f}.pkl', 'rb')); S = lambda b: ({x: b[x] for x in ('a', 'b', 'thr', 'q')}, [m.state_dict() for m in b['models']])
    pickle.dump(dict(P=O['full']['P'], E=O['full']['Pe'], out=[(r, k, a, b, *S(B(r, k))) for r, k, a, b in folds], fin=[S(B(r, None)) for r in range(5)]), open('work/run_full.pkl', 'wb'))
    # alignment of the VOICED features without labels
    med = lambda A: (np.nanmedian(A, 0), np.nanpercentile(A, 75, axis=0) - np.nanpercentile(A, 25, axis=0) + 1e-9); (md, sd), (me, se) = med(Xd), med(Xe); Xa = (Xe - me) / se * sd + md; rows = []
    for v in ['full', 'no_quantum', 'classical_twin'] + STD:
        P = np.stack([predict(pickle.load(open(f'work/runs/models/main_{v}_1_{r}_None.pkl', 'rb')), Xa) for r in range(5)]); p = P.mean(0); d = ((P - EXT[v]['t']).mean(0) >= 0).astype(int); m = metrics(ye, p, d); lo, hi = boot(ye, p, d)
        rows.append({'model': v, 'AUC_frozen': roc_auc_score(ye, EXT[v]['p'].mean(0)), 'AUC_aligned': m['AUC'], 'lo': lo['AUC'], 'hi': hi['AUC'], 'Sensitivity': m['Sensitivity'], 'Specificity': m['Specificity']})
    al = pd.DataFrame(rows); al.to_csv(R + 'table_external_aligned.csv', index=False); print(al.round(3).to_string(index=False))
    # one file with all restricted groups, random starts and control designs
    import glob, os
    A = {}
    for f in glob.glob('work/runs/*.pkl'):
        t = os.path.basename(f)[:-4]
        if t.startswith('main'): continue
        o = pickle.load(open(f, 'rb')); A[t] = {k: o[k].astype(np.float32) if o[k].dtype == float else o[k] for k in ('k', 'P', 'T', 'Pe', 'Te')}
    pickle.dump(A, open('work/e1.pkl', 'wb')); print(len(A), 'further runs')
