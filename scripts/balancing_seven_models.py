"""Effect of age-sex balancing in seven types of models: all speakers, 200 matchings, weighted AUC, link of score and age (Table 5, Figure 7)."""
import sys; sys.path.insert(0, 'scripts')
from core import *
K = ['AURA', 'LR', 'SVM', 'RF', 'GB', 'hubert', 'wav2vec2']; Z = {k: dict(np.load(f'work/aud_{k}.npz')) for k in K}; w = weights(yd, aged, sexd); sx = dev.sex.values; A = roc_auc_score
def holm(p): p = np.asarray(p, float); o = np.argsort(p); a = np.empty(len(p)); a[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p))))); return a
def pairs(seed):
    g = np.random.default_rng(seed); free = set(np.where(yd == 1)[0]); o = []
    for x in g.permutation(np.where(yd == 0)[0]):
        c = [q for q in free if sx[q] == sx[x] and abs(aged[q] - aged[x]) <= 3]
        if c: q = min(c, key=lambda q: abs(aged[q] - aged[x])); free.remove(q); o += [x, q]
    return np.array(o)
def wauc(a, b, p):
    o = np.argsort(p[a]); cw = np.r_[0, np.cumsum(w[a][o])]; s = p[a][o]; l = cw[np.searchsorted(s, p[b], 'left')]; r = cw[np.searchsorted(s, p[b], 'right')]; return (w[b] * (l + r) / 2).sum() / w[b].sum() / cw[-1]
def one(k):
    b, u = Z[k]['bal'], Z[k]['unb']; mb = np.array([A(yd[q], b[q]) for q in M]); mu = np.array([A(yd[q], u[q]) for q in M]); pv = np.array([delong(yd[q], b[q], u[q])[1] for q in M]); g = np.random.default_rng(42)
    D = np.array([wauc(i, j, b) - wauc(i, j, u) for i, j in ((g.choice(h, len(h)), g.choice(d, len(d))) for _ in range(2000))]); return k, mu, mb, pv, D
if __name__ == '__main__':
    h, d = np.where(yd == 0)[0], np.where(yd == 1)[0]; M = Parallel(4)(delayed(pairs)(s) for s in range(200)); i = matched(aged, sx, yd); Rk = Parallel(4)(delayed(one)(k) for k in K); z = []; T = []
    for k, mu, mb, pv, D in Rk:
        b, u = Z[k]['bal'], Z[k]['unb']; v = wauc(h, d, b) - wauc(h, d, u); z.append(v); r = [stats.spearmanr(aged[h], x[h])[0] for x in (u, b)]; f = (h[aged[h] >= 40], d[aged[d] >= 40]); T.append((mu.mean(), mb.mean(), *r))
        print(f"{k:9s} all {A(yd,u):.3f} / {A(yd,b):.3f} | first matching {A(yd[i],u[i]):.3f} / {A(yd[i],b[i]):.3f} diff {delong(yd[i],b[i],u[i])[0]:.3f} P {delong(yd[i],b[i],u[i])[1]:.3f} | 200: {mu.mean():.3f} / {mb.mean():.3f} median gain {np.median(mb-mu):.3f} range {np.quantile(mb-mu,[.025,.975]).round(3)} median P {np.median(pv):.3f}, P<.05 in {(pv<.05).sum()} | weighted {wauc(h,d,u):.3f} / {wauc(h,d,b):.3f} gain {v:.4f} {np.quantile(D,[.025,.975]).round(3)} | rho {r[0]:.2f} / {r[1]:.2f} | false alarms 40+ {Z[k]['dunb'][f[0]].mean():.3f} / {Z[k]['dbal'][f[0]].mean():.3f} sensitivity 40+ {Z[k]['dunb'][f[1]].mean():.3f} / {Z[k]['dbal'][f[1]].mean():.3f} | VOICED {A(ye,Z[k]['eunb']):.3f} / {A(ye,Z[k]['ebal']):.3f}", flush=True)
        if k == 'AURA': q = [delong(yd[i], b[i], u[i])[0]]; g = np.random.default_rng(42); print('  CI of the first matching (pairs resampled)', np.quantile([A(yd[j], b[j]) - A(yd[j], u[j]) for j in (np.r_[i[::2][x], i[1::2][x]] for x in (g.integers(0, len(i) // 2, len(i) // 2) for _ in range(2000)))], [.025, .975]).round(3), len(i) // 2, 'pairs')
    z = np.array(z); D = np.array([r[4] for r in Rk]).T; m = D.mean(1); p = 2 * stats.norm.sf(z / D.std(0, ddof=1)); print('mean weighted gain', z.mean().round(4), np.quantile(m, [.025, .975]).round(3), 'P', (2 * stats.norm.sf(z.mean() / m.std(ddof=1))).round(4)); print('Holm', dict(zip(K, holm(p).round(3))))
    np.savez('work/families.npz', matched=np.array(T)[:, :2], rho=np.array(T)[:, 2:]); print('correlations between the seven gains over bootstrap samples', np.corrcoef(D.T)[np.triu_indices(7, 1)].min().round(2), np.corrcoef(D.T)[np.triu_indices(7, 1)].max().round(2))
