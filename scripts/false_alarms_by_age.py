# age audit of every model family from the supplied predictions, with CIs; ageing direction in patients; age-stratified AUC
import sys; sys.path.insert(0,'scripts')
from core import *
f,u=PI.p_full.values,PI.p_no_age_weighting.values; h=np.where(yd==0)[0]; g=np.random.default_rng(42); bs=[g.choice(h,len(h)) for _ in range(2000)]
for n in ['full','no_age_weighting','LogReg','SVM-RBF','RandomForest','GradientBoosting']:
    p=PI['p_'+n].values; r=[stats.spearmanr(aged[b],p[b])[0] for b in bs]; print(n,'rho CI',np.quantile(r,[.025,.975]).round(2))
# false-alarm rate in healthy by age, balanced vs unbalanced
for lo,hi in[(18,40),(40,120)]:
    k=(yd==0)&(aged>=lo)&(aged<hi); q=(yd==1)&(aged>=lo)&(aged<hi)
    a,b=PI.pred_full.values,PI.pred_no_age_weighting.values
    print(lo,hi,'healthy n',k.sum(),'false alarm bal',a[k].mean().round(3),'unb',b[k].mean().round(3),'sens bal',a[q].mean().round(3),'unb',b[q].mean().round(3),'n',q.sum())
    if lo==40:
        d=[a[x].mean()-b[x].mean() for x in [g.choice(np.where(k)[0],k.sum()) for _ in range(2000)]]; print('diff CI',np.quantile(d,[.025,.975]),'mcnemar',mcnemar(yd[k],a[k],b[k]))
# external older healthy
ea=ext.age.values
for lo,hi in[(18,40),(40,120)]:
    k=(ye==0)&(ea>=lo)&(ea<hi); print('ext',lo,k.sum(),PE.pred_full.values[k].mean(),PE.pred_no_age_weighting.values[k].mean())
