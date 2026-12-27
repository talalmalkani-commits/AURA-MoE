# Fixed before seeing any result: mean over time, mean over all 13 hidden states, standardise, L2 logistic regression C=0.01,
# same folds, same age-sex weights, same Platt/Youden/conformal steps as every other model.
import sys; sys.path.insert(0,'scripts')
from core import *
d=sys.argv[1]; a=np.load(d+'/emb_svd.npz'); b=np.load(d+'/emb_voiced.npz')
assert list(a['id'])==list(dev.id) and list(b['id'])==list(ext.id); print('ids match; dur diff',abs(a['dur']-dev.q_dur).max(),abs(b['dur']-ext.q_dur).max())
import core
ag,sx=aged,dev.sex.values; i=matched(ag,sx,yd); je=matched(ext.age.values.astype(float),ext.sex.values,ye)
f,fe=PI.p_full.values,PE.p_full.values
core.BASE['SSL']=lambda s:LogisticRegression(C=.01,max_iter=3000)
def M(seed):
    g=np.random.default_rng(seed);free=set(np.where(yd==1)[0]);o=[]
    for x in g.permutation(np.where(yd==0)[0]):
        c=[q for q in free if sx[q]==sx[x] and abs(ag[q]-ag[x])<=3]
        if c: q=min(c,key=lambda q:abs(ag[q]-ag[x])); free.remove(q); o+=[x,q]
    return np.array(o)
prs=[M(s) for s in range(200)]; out={}
for k in [sys.argv[2]]:
    X=a[k].astype(float).mean(1); Z=b[k].astype(float).mean(1)
    for use in ['SSL','no_age_weighting']:
        # no_age_weighting maps to the same classifier without age weights
        S=np.zeros((5,len(yd)));T=S.copy()
        def fb(tr,seed):
            if use=='SSL': return fit_bundle(X[tr],yd[tr],aged[tr],sexd[tr],'SSL',seed)
            return fit_bundle(X[tr],yd[tr],np.full(len(tr),np.nan),sexd[tr],'SSL',seed)
        for r,kk,tr,te in folds: B=fb(tr,1000*r+kk); S[r,te]=predict(B,X[te]); T[r,te]=B['thr']
        fin=[fb(np.arange(len(yd)),7000+r) for r in range(5)]; Ez=np.stack([predict(B,Z) for B in fin]); Et=np.array([B['thr'] for B in fin])[:,None]
        p,dd=pooled(dict(p=S,t=T)); pe=Ez.mean(0); de=((Ez-Et).mean(0)>=0).astype(int)
        m=metrics(yd,p,dd);lo,hi=boot(yd,p,dd); me=metrics(ye,pe,de);l2,h2=boot(ye,pe,de)
        q=np.array([roc_auc_score(yd[z],p[z]) for z in prs]); rh=stats.spearmanr(ag[yd==0],p[yd==0])
        print('\n',k,'weighted' if use=='SSL' else 'UNWEIGHTED'); 
        for n,x,l,h in(('SVD',m,lo,hi),('VOICED',me,l2,h2)): print(n,{c:f'{x[c]:.3f} ({l[c]:.3f} to {h[c]:.3f})' for c in('AUC','Sensitivity','Specificity','BalAcc')})
        print('full minus it: SVD',delong(yd,f,p),mcnemar(yd,PI.pred_full.values,dd),'VOICED',delong(ye,fe,pe),mcnemar(ye,PE.pred_full.values,de))
        print('matched',roc_auc_score(yd[i],p[i]),delong(yd[i],f[i],p[i]),'200:',q.mean(),q.min(),q.max(),'rho',rh,'ext matched',roc_auc_score(ye[je],pe[je]))
        out[k+use]=(p,pe)
import pickle; pickle.dump(out,open("work/ssl_%s.pkl"%sys.argv[2],'wb'))
