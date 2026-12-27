"""What the voice adds to age and sex when all recordings of a session are used: the strictly nested analysis of strict_summary.py value, with the scores of train_all_recordings.py.
The logistic model with age, sex and voice is trained in each outer training part, on scores of speakers that the models had not seen. Not part of ANALYSIS_PLAN_2.md; added after the results of the plan were known.
Also: speaking time of the sentence as a simple score, as a check of what the sentence models may use.
Usage: python scripts/added_value_all_recordings.py <processes>   Result: work/res/table_added_value_recordings.csv"""
import sys, os, warnings; sys.path.insert(0, 'scripts')
from core import *
from age_sex_reference import terms, logistic
from errors_by_age_and_sex import holm, boot
from train_all_recordings import TYPES, VAR
REF = np.load('work/age_sex.npz')['svd']
def value(m, how, name, types):
    F = [np.load(f'work/rec/{m}_{how}_{t}.npz') for t in types]
    with warnings.catch_warnings(): warnings.simplefilter('ignore'); Z = np.nanmean([f['Z'] for f in F], 0).astype(float); O = np.nanmean([f['O'] for f in F], 0).astype(float)
    P = np.zeros((5, len(yd)))
    for r in range(5):
        for f in range(5):
            tr, te = folds[5 * r + f][2:]; o = O[r, f, tr]; mu, sd = o.mean(), o.std()
            P[r, te] = logistic().fit(np.c_[terms(aged[tr], sexd[tr], aged[tr]), (o - mu) / sd], yd[tr]).predict_proba(np.c_[terms(aged[te], sexd[te], aged[tr]), (Z[r, te] - mu) / sd])[:, 1]
    p = P.mean(0); d, u = delong(yd, p, REF)[:2]; l = boot(yd, p, REF); return dict(balancing=how, model=m, input=name, auc=roc_auc_score(yd, p), gain=d, lo=l[0], hi=l[1], p=u)
if __name__ == '__main__':
    J = [(m, h, n, t) for h in ('none', 'overlap') for n, t in (('a_n', ['a_n']), ('vowels', TYPES[:12]), ('all', TYPES)) for m in VAR if all(os.path.exists(f'work/rec/{m}_{h}_{q}.npz') for q in t)]
    T = pd.DataFrame(Parallel(int(sys.argv[1]))(delayed(value)(*j) for j in J)); T['p_holm'] = T.groupby(['balancing', 'input']).p.transform(holm); T.to_csv('work/res/table_added_value_recordings.csv', index=False); print('age and sex alone', roc_auc_score(yd, REF).round(4)); print(T.round(4).to_string())
    d = pd.read_csv('work/res/svd_all_recordings.csv.gz'); d = d[d.rec == 'phrase'].drop_duplicates('id').set_index('id').reindex(dev.id); x = d.win_s.values.astype(float); k = np.isfinite(x); H, D = np.where(k & (yd == 0))[0], np.where(k & (yd == 1))[0]
    M = (sexd[H][:, None] == sexd[D][None]) & (abs(aged[H][:, None] - aged[D][None]) <= 2); C = (x[D][None] > x[H][:, None]) + .5 * (x[D][None] == x[H][:, None]); print('speaking time of the sentence as a score: AUC', C.mean().round(3), 'similar age', C[M].mean().round(3))
