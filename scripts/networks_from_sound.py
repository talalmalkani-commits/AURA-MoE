"""Networks that learn from the sound (kaggle_end_to_end.py): the two parts of the AUC, and paired comparisons with AURA-MoE and with the frozen HuBERT, all with balancing.
The comparisons were added after the results of these networks were seen; P values are not corrected.
Usage: python scripts/networks_from_sound.py <processes>   Result: work/res/table_networks_parts.csv, work/res/table_networks_tests.csv"""
import sys; sys.path.insert(0, 'scripts')
from core import *
from auc_parts import split
from all_recordings_summary import wins, three, test
EA, ES = ext.age.values.astype(float), (ext.sex == 'M').values.astype(float); ok = np.isfinite(EA)
N = {(m, b): dict(np.load(f'work/net_{m}_{b}.npz')) for m in ('cnn', 'hubert') for b in (0, 1)}; S7 = {m: np.load(f'work/aud_{m}.npz')['bal'] for m in ('AURA', 'hubert')}
def part(m, b, c):
    p = N[m, b]['P' if c == 'SVD' else 'Q'].mean(0); e = (split(yd, p, aged, sexd) if c == 'SVD' else split(ye[ok], p[ok], EA[ok], ES[ok]))[0]; r = dict(cohort=c, model=m, training=('none', 'overlap')[b], share=e['demographic'][0] / (e['auc'][0] - .5))
    for k in ('auc', 'demographic', 'voice'): r[k], r[k + '_lo'], r[k + '_hi'] = e[k]
    return r
if __name__ == '__main__':
    n = int(sys.argv[1]); T = pd.DataFrame(Parallel(n)(delayed(part)(m, b, c) for c in ('SVD', 'VOICED') for m, b in N)); T.to_csv('work/res/table_networks_parts.csv', index=False); print(T.round(3).to_string())
    Q = pd.DataFrame(Parallel(n)(delayed(test)('network against model, balanced', (m, 'end to end'), (o, 'main'), N[m, 1]['P'].mean(0), S7[o]) for m in ('cnn', 'hubert') for o in S7)); Q.to_csv('work/res/table_networks_tests.csv', index=False); print(Q.round(3).to_string())
