# analyses of saved predictions and design checks (no retraining except independent-calibration conformal in e2.py)
import sys; sys.path.insert(0,'scripts')
from core import *
import re
g0=lambda:np.random.default_rng(42)
# ---- balance diagnostics
def smd(x,y,w): 
    a,b=y==1,y==0; m=lambda k:np.average(x[k],weights=w[k]); v=lambda k:np.average((x[k]-m(k))**2,weights=w[k]); 
    return m(a)-m(b)
def SM(x): s=np.sqrt((x[yd==1].var(ddof=1)+x[yd==0].var(ddof=1))/2); return s
w=weights(yd,aged,sexd); u=np.ones(len(yd))
C={'age':aged,'male':sexd,'age^2':aged**2,'age x male':aged*sexd}
for b in [(18,30),(30,45),(45,60),(60,120)]:
    for s in (0,1): C[f"{b[0]}-{b[1]} {'M' if s else 'F'}"]=((aged>=b[0])&(aged<b[1])&(sexd==s)).astype(float)
print('SMD before / after'); 
for n,x in C.items(): print(f'  {n:14s} {smd(x,yd,u)/SM(x):.3f} {smd(x,yd,w)/SM(x):.3f}  n h/d {int(x[yd==0].sum()) if "-" in n else ""} {int(x[yd==1].sum()) if "-" in n else ""}')
a=(aged-aged.mean())/aged.std(); Z=np.c_[a,a**2,sexd,a*sexd]; e=LogisticRegression(max_iter=1000).fit(Z,yd).predict_proba(Z)[:,1]; raw=np.where(yd==1,1-e,e)
print('e healthy q',np.quantile(e[yd==0],[0,.05,.25,.5,.75,.95,1]).round(3),'disorder',np.quantile(e[yd==1],[0,.05,.25,.5,.75,.95,1]).round(3)); lo,hi=e[yd==0].max(),e[yd==1].min(); print('common support',hi,lo,'outside: patients',(e[yd==1]>e[yd==0].max()).sum(),'healthy',(e[yd==0]<e[yd==1].min()).sum())
for c in(0,1): r=raw[yd==c]; print('class',c,'raw weight q',np.quantile(r,[0,.05,.25,.5,.75,.95,1]).round(3),'clipped',(r<.02).sum(),'ESS',(w[yd==c].sum()**2/(w[yd==c]**2).sum()).round(0))
cl=[]
for r,k,tr,te in folds:
    q=(aged[tr]-aged[tr].mean())/aged[tr].std(); zz=np.c_[q,q**2,sexd[tr],q*sexd[tr]]; ee=LogisticRegression(max_iter=1000).fit(zz,yd[tr]).predict_proba(zz)[:,1]; cl.append((np.where(yd[tr]==1,1-ee,ee)<.02).sum())
print('clipped per training fold',min(cl),max(cl))
# ---- matching
def m2(seed,y,ag,sx,cal=3):
    g=np.random.default_rng(seed);free=set(np.where(y==1)[0]);o=[]
    for a in g.permutation(np.where(y==0)[0]):
        c=[b for b in free if sx[b]==sx[a] and abs(ag[b]-ag[a])<=cal]
        if c: b=min(c,key=lambda b:abs(ag[b]-ag[a])); free.remove(b); o+=[a,b]
    return np.array(o)
f,un=PI.p_full.values,PI.p_no_age_weighting.values; A=roc_auc_score
for cal in (1,2,3,5):
    M=[m2(s,yd,aged,sexd,cal) for s in range(200)]; d=np.array([A(yd[q],f[q])-A(yd[q],un[q]) for q in M]); pv=[delong(yd[q],f[q],un[q])[1] for q in M]
    print('caliper',cal,'pairs',len(M[0])//2,min(len(q)//2 for q in M),max(len(q)//2 for q in M),'age diff',np.mean([aged[q[1::2]].mean()-aged[q[::2]].mean() for q in M]).round(2),'AUC',np.mean([A(yd[q],f[q]) for q in M]).round(3),np.mean([A(yd[q],un[q]) for q in M]).round(3),'dAUC q0,2.5,25,50,75,97.5,100',np.quantile(d,[0,.025,.25,.5,.75,.975,1]).round(3),'P<.05',np.mean(np.array(pv)<.05),'medP',np.median(pv).round(3))
    if cal==3: M3=M; np.save('work/match_d.npy',d)
# speaker bootstrap of the mean over pairings (match inside each resample)
g=g0(); h,di=np.where(yd==0)[0],np.where(yd==1)[0]; B=[]
for b in range(400):
    ix=np.r_[g.choice(h,len(h)),g.choice(di,len(di))]; q=m2(b,yd[ix],aged[ix]+g.normal(0,1e-6,len(ix)),sexd[ix]); B.append(A(yd[ix][q],f[ix][q])-A(yd[ix][q],un[ix][q]))
print('bootstrap incl. rematching dAUC',np.mean(B).round(3),np.quantile(B,[.025,.975]).round(3))
# ---- operating points etc
def op(y,p,B=2000):
    g=g0(); h,d=np.where(y==0)[0],np.where(y==1)[0]
    def st(y,p):
        fpr,tpr,_=roc_curve(y,p); o={f'sens@{int(s*100)}spec':tpr[fpr<=1-s+1e-12].max() for s in(.9,.95)}; o.update({f'spec@{int(s*100)}sens':1-fpr[tpr>=s-1e-12].min() for s in(.8,.9,.95)}); return o
    z=st(y,p); R=pd.DataFrame([st(y[i],p[i]) for i in (np.r_[g.choice(h,len(h)),g.choice(d,len(d))] for _ in range(B))]); return {k:f'{v:.3f} ({R[k].quantile(.025):.3f} to {R[k].quantile(.975):.3f})' for k,v in z.items()}
for n,y,P in(('SVD',yd,PI),('VOICED',ye,PE)):
    p,d=P.p_full.values,P.pred_full.values; print(n,op(y,p))
    se,sp=d[y==1].mean(),1-d[y==0].mean(); g=g0(); h,di=np.where(y==0)[0],np.where(y==1)[0]; bb=[(d[g.choice(di,len(di))].mean(),1-d[g.choice(h,len(h))].mean()) for _ in range(2000)]
    for pr in(.07,.2,.3,.5):
        F=lambda s,q:(s*pr/(s*pr+(1-q)*(1-pr)),q*(1-pr)/(q*(1-pr)+(1-s)*pr)); v=F(se,sp); c=np.array([F(*x) for x in bb]); print('  prev',pr,'PPV',v[0].round(3),np.quantile(c[:,0],[.025,.975]).round(3),'NPV',v[1].round(3),np.quantile(c[:,1],[.025,.975]).round(3))
    lp=np.log(p/(1-p))[:,None]
    def cal(i): m=LogisticRegression(C=1e6,max_iter=500).fit(lp[i],y[i]); s=m.coef_[0,0]; from scipy.optimize import brentq; a=brentq(lambda a:(1/(1+np.exp(-(a+lp[i,0])))).mean()-y[i].mean(),-10,10); return a,s
    v=cal(np.arange(len(y))); g=g0(); c=np.array([cal(np.r_[g.choice(h,len(h)),g.choice(di,len(di))]) for _ in range(500)]); print('  calib-in-large, slope',np.round(v,3),np.quantile(c,[.025,.975],0).round(3).tolist())
    # uncertainty rankings / AURC: final max prob
# ---- strata
def wil(k,n): r=stats.binomtest(int(k),int(n)).proportion_ci(method='wilson'); return f'{k/n:.3f} ({r.low:.3f}-{r.high:.3f}) n={n}'
def auc_ci(y,p):
    if min((y==0).sum(),(y==1).sum())<5: return '-'
    g=g0(); h,d=np.where(y==0)[0],np.where(y==1)[0]; b=[A(y[i],p[i]) for i in(np.r_[g.choice(h,len(h)),g.choice(d,len(d))] for _ in range(1000))]; return f'{A(y,p):.3f} ({np.quantile(b,.025):.3f}-{np.quantile(b,.975):.3f})'
for n,y,P in(('SVD',yd,PI),('VOICED',ye,PE)):
    for lab,k in [(f'{s} {l}',(P.sex==s)&(P.age>=a)&(P.age<b)) for s in 'FM' for l,a,b in(('<40',0,40),('40+',40,200))]:
        k=k.values; 
        for v in('full','no_age_weighting'):
            d,p=P['pred_'+v].values,P['p_'+v].values; print(n,lab,v,auc_ci(y[k],p[k]),'sens',wil(d[k&(y==1)].sum(),(k&(y==1)).sum()),'spec',wil((1-d[k&(y==0)]).sum(),(k&(y==0)).sum()))
for n,P,y in(('VOICED',PE,ye),):
    for dx in P.dx[y==1].unique(): k=((P.dx==dx)&(y==1)).values; print(n,dx,wil(P.pred_full[k].sum(),k.sum()))
SM_=pd.read_csv(R+'table_subgroups.csv'); 
for r in SM_[(SM_.model=='full')].itertuples():
    if r.healthy==0 or r.AUC!=r.AUC: k=round(r.Sensitivity*r.disorder); print(r.corpus,r.subgroup,wil(k,r.disorder))
