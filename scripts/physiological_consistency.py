import sys,pickle; sys.path.insert(0,'scripts')
from core import *
dirs={**{k:1 for k in 'jitter_local jitter_rap jitter_ppq5 shimmer_local shimmer_apq3 shimmer_apq5 f0_sd_st amp_cv'.split()},'voiced_frac':-1,'hnr_mean':-1,'cpps':-1}
v=sys.argv[1]
def job(r,k,a,b):
    B=pickle.load(open(f'work/runs/models/main_{v}_1_{r}_{k}.pkl','rb')); med=np.nanmedian(Xd[a],0); sd=np.nanstd(Xd[a],0)
    X=np.where(np.isfinite(Xd[b]),Xd[b],med); p=predict(B,X); ok=n=0
    for f,d in dirs.items():
        X2=X.copy(); X2[:,FEATS.index(f)]+=.25*sd[FEATS.index(f)]; D=predict(B,X2)-p; m=abs(D)>1e-4; n+=m.sum(); ok+=(d*D[m]>0).sum()
    return ok/n,roc_auc_score(yd[b],p)
if __name__=='__main__':
    o=np.array(Parallel(2)(delayed(job)(*f) for f in folds)); print(v,'PCS',o[:,0].mean().round(3),o[:,0].std(ddof=1).round(3),flush=True); np.save(f'work/pcs_{v}.npy',o)
