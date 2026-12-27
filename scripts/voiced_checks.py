"""VOICED: does the age shortcut also exist there, and how much does one changed label matter?"""
import sys; sys.path.insert(0, 'scripts')
from core import *
A = roc_auc_score; S = np.load('work/age_sex.npz'); ref, ea, es = S['voiced'], S['voiced_age'], S['voiced_male']; K = ['AURA', 'LR', 'SVM', 'RF', 'GB', 'hubert', 'wav2vec2']; Z = {k: np.load(f'work/aud_{k}.npz') for k in K}; h, d = np.where(ye == 0)[0], np.where(ye == 1)[0]
g = np.random.default_rng(42); bs = [np.r_[g.choice(h, len(h)), g.choice(d, len(d))] for _ in range(2000)]; diff = []
print('reference (age and sex, frozen from SVD)', round(A(ye, ref), 3), np.quantile([A(ye[i], ref[i]) for i in bs], [.025, .975]).round(3))
for k in K:
    u, b = Z[k]['eunb'], Z[k]['ebal']; r = [stats.spearmanr(ea[h], x[h]) for x in (u, b)]; q = [A(ye[i], b[i]) - A(ye[i], u[i]) for i in bs]; diff.append(q)
    print(f'{k:9s} VOICED {A(ye,u):.3f} / {A(ye,b):.3f} change {A(ye,b)-A(ye,u):+.3f} {np.quantile(q,[.025,.975]).round(3)} DeLong P {delong(ye,b,u)[1]:.2f} | reference minus unbalanced {delong(ye,ref,u)[0]:+.3f} P {delong(ye,ref,u)[1]:.2f}, minus balanced {delong(ye,ref,b)[0]:+.3f} P {delong(ye,ref,b)[1]:.2f} | score and age in healthy {r[0][0]:.2f} (P {r[0][1]:.3f}) / {r[1][0]:.2f} (P {r[1][1]:.3f}) | false alarms 40+ {Z[k]["deunb"][h][ea[h]>=40].mean():.3f} / {Z[k]["debal"][h][ea[h]>=40].mean():.3f}, below 40 {Z[k]["deunb"][h][ea[h]<40].mean():.3f} / {Z[k]["debal"][h][ea[h]<40].mean():.3f}')
m = np.mean(diff, 0); print('mean change over seven types', np.round(np.mean([A(ye, Z[k]['ebal']) - A(ye, Z[k]['eunb']) for k in K]), 4), np.quantile(m, [.025, .975]).round(3), 'P', (2 * stats.norm.sf(abs(np.mean([A(ye, Z[k]['ebal']) - A(ye, Z[k]['eunb']) for k in K])) / m.std(ddof=1))).round(3))
i = matched(ea, np.where(es == 1, 'M', 'F'), ye); print('one matching', len(i) // 2, 'pairs', [(k, A(ye[i], Z[k]['eunb'][i]).round(3), A(ye[i], Z[k]['ebal'][i]).round(3)) for k in ('AURA',)], delong(ye[i], Z['AURA']['ebal'][i], Z['AURA']['eunb'][i]))
p = Z['AURA']['ebal']; f = []
for j in range(len(ye)): y = ye.copy(); y[j] = 1 - y[j]; f.append((A(y, p), ye[j]))
print('AUC with one label changed: disorder to healthy', min(a for a, c in f if c == 1).round(3), max(a for a, c in f if c == 1).round(3), 'healthy to disorder', min(a for a, c in f if c == 0).round(3), max(a for a, c in f if c == 0).round(3))
