"""Random forest with balancing under a newer scikit-learn (Section 4.8). In version 1.9.1 the speakers for each tree are drawn with a chance proportional to their weight (see random_forest_draw.py).
First install it into its own folder:  pip install --target sk19 --no-deps scikit-learn==1.9.1
Usage: python scripts/random_forest_new_version.py [folder] [number of processes]"""
import sys; D = sys.argv[1] if len(sys.argv) > 1 else 'sk19'; sys.path.insert(0, D); sys.path.insert(0, 'scripts')
from core import *
import sklearn
def job(r, k, tr, te):
    sys.path.insert(0, D); B = fit_bundle(Xd[tr], yd[tr], aged[tr], sexd[tr], 'RandomForest', 1000 * r + k); return r, te, predict(B, Xd[te]), __import__('sklearn').__version__
if __name__ == '__main__':
    R_ = Parallel(int(sys.argv[2]) if len(sys.argv) > 2 else 4)(delayed(job)(*f) for f in folds); P = np.zeros((5, len(yd)))
    for r, te, p, _ in R_: P[r, te] = p
    p = P.mean(0); h = yd == 0; print('scikit-learn', {x[3] for x in R_}, 'AUC', roc_auc_score(yd, p).round(3), 'score and age in healthy speakers', stats.spearmanr(aged[h], p[h])[0].round(3))
