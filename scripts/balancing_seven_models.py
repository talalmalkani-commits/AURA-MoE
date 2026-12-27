import sys,pickle; sys.path.insert(0,'scripts')
from core import *
k=sys.argv[1]; n={'LR':'LogReg','SVM':'SVM-RBF','RF':'RandomForest','GB':'GradientBoosting'}.get(k)
def job(r,kk,tr,te):
    B=fit_bundle(Xd[tr],yd[tr],np.full(len(tr),np.nan),sexd[tr],n,1000*r+kk); return r,te,predict(B,Xd[te]),B['thr']
if __name__=='__main__':
    if k=='AURA': bal,unb,db,du=PI.p_full.values,PI.p_no_age_weighting.values,PI.pred_full.values,PI.pred_no_age_weighting.values
    elif n:
        S=np.zeros((5,len(yd)));T=S.copy()
        for r,te,p,t in Parallel(2)(delayed(job)(*f) for f in folds): S[r,te]=p;T[r,te]=t
        unb,du=pooled(dict(p=S,t=T)); bal,db=PI['p_'+n].values,PI['pred_'+n].values
    else:
        o=pickle.load(open(f'work/ssl_{k}.pkl','rb')); bal,unb=o[k+'SSL'][0],o[k+'no_age_weighting'][0]
    ag,sx=aged,dev.sex.values; w=weights(yd,aged,sexd); A=roc_auc_score
    def M(seed):
        g=np.random.default_rng(seed);free=set(np.where(yd==1)[0]);o=[]
        for x in g.permutation(np.where(yd==0)[0]):
            c=[q for q in free if sx[q]==sx[x] and abs(ag[q]-ag[x])<=3]
            if c: q=min(c,key=lambda q:abs(ag[q]-ag[x])); free.remove(q); o+=[x,q]
        return np.array(o)
    P=[M(s) for s in range(200)]; i=matched(ag,sx,yd)
    mb=np.array([A(yd[q],bal[q]) for q in P]);mu=np.array([A(yd[q],unb[q]) for q in P]); pv=[delong(yd[q],bal[q],unb[q])[1] for q in P]
    def wa(a,b,p):
        o=np.argsort(p[a]);cw=np.r_[0,np.cumsum(w[a][o])];s=p[a][o];l=cw[np.searchsorted(s,p[b],'left')];r=cw[np.searchsorted(s,p[b],'right')]; return (w[b]*(l+r)/2).sum()/w[b].sum()/cw[-1]
    h,d=np.where(yd==0)[0],np.where(yd==1)[0]; g=np.random.default_rng(42); D=[];R=[]
    for _ in range(2000):
        a,b=g.choice(h,len(h)),g.choice(d,len(d)); D.append(wa(a,b,bal)-wa(a,b,unb))
    z=(wa(h,d,bal)-wa(h,d,unb)); D=np.array(D); se=D.std(ddof=1); pz=2*stats.norm.sf(abs(z)/se)
    rb,ru=stats.spearmanr(ag[h],bal[h])[0],stats.spearmanr(ag[h],unb[h])[0]
    print(f"{k:9s} all {A(yd,unb):.3f}->{A(yd,bal):.3f} | m1 {A(yd[i],unb[i]):.3f}->{A(yd[i],bal[i]):.3f} P {delong(yd[i],bal[i],unb[i])[1]:.3f} | m200 {mu.mean():.3f}->{mb.mean():.3f} wins {(mb>mu).mean():.3f} medP {np.median(pv):.3f} n<.05 {sum(x<.05 for x in pv)} | wAUC {wa(h,d,unb):.3f}->{wa(h,d,bal):.3f} diff {z:.4f} [{np.quantile(D,.025):.3f},{np.quantile(D,.975):.3f}] P {pz:.4f} | rho {ru:.2f}->{rb:.2f}",flush=True)
    np.savez(f'work/aud_{k}.npz',bal=bal,unb=unb)
