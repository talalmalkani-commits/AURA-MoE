import sys,pickle; sys.path.insert(0,'scripts')
from core import *
R0=pickle.load(open('work/e1.pkl','rb')); R_={}
for k_,o_ in R0.items():
    a_=k_.split('_'); w_=a_[-1]; c_='_'.join(a_[:-1])
    if c_.startswith('start'): t_,v_=c_.split('_',1); v_=v_.replace('ctl_','').replace('full','AURA'); R_[(f'arch|{v_}|{w_}' if t_=='start0' else t_.replace('start','seed')+f'|{v_}|{w_}')]=o_
    else: t_,v_=c_.rsplit('_',1); R_[f'{t_}|{v_}|{w_}']=o_
A=roc_auc_score; sx=np.asarray(dev.sex.values,dtype=object).astype(str)
def m2(seed,y,ag,sx,cal=3):
    g=np.random.default_rng(seed);free=set(np.where(y==1)[0]);o=[]
    for a in g.permutation(np.where(y==0)[0]):
        c=[b for b in free if sx[b]==sx[a] and abs(ag[b]-ag[a])<=cal]
        if c: b=min(c,key=lambda b:abs(ag[b]-ag[a])); free.remove(b); o+=[a,b]
    return np.array(o)
def cva(a,m,y):
    """reference model: logistic regression on age, age squared, sex, age by sex (as in age_sex_reference.py)"""
    p=np.zeros(len(y))
    for r in range(5):
        for tr,te in StratifiedKFold(5,shuffle=True,random_state=SEED+r).split(a,y):
            q=(a-a[tr].mean())/a[tr].std(); X=np.c_[q,q**2,m,q*m]; p[te]+=LogisticRegression(max_iter=1000).fit(X[tr],y[tr]).predict_proba(X[te])[:,1]
    return A(y,p)
def dci(y,a,b,B=1000):
    g=np.random.default_rng(42);h,d=np.where(y==0)[0],np.where(y==1)[0]; z=[A(y[i],a[i])-A(y[i],b[i]) for i in (np.r_[g.choice(h,len(h)),g.choice(d,len(d))] for _ in range(B))]; return np.quantile(z,[.025,.975]).round(3)
def ci(y,a,B=1000):
    g=np.random.default_rng(42);h,d=np.where(y==0)[0],np.where(y==1)[0]; return np.quantile([A(y[i],a[i]) for i in (np.r_[g.choice(h,len(h)),g.choice(d,len(d))] for _ in range(B))],[.025,.975]).round(3)
def dec(o): return (o['P']-o['T']).mean(0)>=0
print('=== cohorts')
full={0:(PI.p_no_age_weighting.values,PI.pred_no_age_weighting.values),1:(PI.p_full.values,PI.pred_full.values)}
for c in (sys.argv[2:] or ('all',)):
    for n in ('AURA','LR','SVM','RF','GB'):
        if c=='all':
            if n!='AURA': continue
            k=np.arange(len(yd)); (pu,du),(pb,db)=full[0],full[1]; eb,eu=PE.p_full.values,PE.p_no_age_weighting.values
        else:
            if f'{c}|{n}|0' not in R_ or f'{c}|{n}|1' not in R_: continue
            u,b=R_[f'{c}|{n}|0'],R_[f'{c}|{n}|1']; k=b['k']; pu,pb=u['P'].mean(0),b['P'].mean(0); du,db=dec(u).astype(int),dec(b).astype(int); eu,eb=u['Pe'].mean(0),b['Pe'].mean(0)
        y,a,s=yd[k],aged[k],sx[k]; M=[m2(q,y,a,s) for q in range(100)]; mu=np.mean([A(y[q],pu[q]) for q in M]); mb=np.mean([A(y[q],pb[q]) for q in M]); pv=np.median([delong(y[q],pb[q],pu[q])[1] for q in M]); h=y==0; o=h&(a>=40); od=(y==1)&(a>=40)
        ln=f'{c:9s}{n:5s} n {h.sum()}/{(y==1).sum()} age {a[h].mean():.1f}/{a[~h].mean():.1f}'
        if n=='AURA': ln+=f' men {(s[h]=="M").mean():.2f}/{(s[~h]=="M").mean():.2f} age+sex {cva(a,(s=="M").astype(float),y):.3f}'
        ln+=f' | unb {A(y,pu):.3f} bal {A(y,pb):.3f} {ci(y,pb)} diff {dci(y,pb,pu)} | matched {len(M[0])//2} {mu:.3f}->{mb:.3f} medP {pv:.2f} win {np.mean([A(y[q],pb[q])>A(y[q],pu[q]) for q in M]):.2f} | rho {stats.spearmanr(a[h],pu[h])[0]:.2f}->{stats.spearmanr(a[h],pb[h])[0]:.2f} | sens {db[y==1].mean():.3f} spec {1-db[h].mean():.3f}'
        if o.sum()>20: ln+=f' | FA40+ {du[o].mean():.3f}->{db[o].mean():.3f} sens40+ {du[od].mean():.3f}->{db[od].mean():.3f}'
        print(ln+f' | ext {A(ye,eu):.3f}->{A(ye,eb):.3f} {dci(ye,eb,eu)}',flush=True)
if sys.argv[1]=='c': sys.exit()
print('=== seeds / architecture (balanced)')
f,fe=PI.p_full.values,PE.p_full.values; M=[m2(q,yd,aged,sx) for q in range(200)]
nm={'AURA':'full','no_quantum':'no_quantum','classical_twin':'classical_twin','uniform_gate':'uniform_gate'}
def line(t,Pi,Pe):  # lists over seeds
    a=[A(yd,p) for p in Pi]; e=[A(ye,p) for p in Pe]; m=[np.mean([A(yd[q],p[q]) for q in M]) for p in Pi]
    print(f'{t:16s} seeds {len(a)} SVD {np.mean(a):.4f} ± {np.std(a,ddof=1):.4f} [{min(a):.3f},{max(a):.3f}] matched {np.mean(m):.4f} ± {np.std(m,ddof=1):.4f} VOICED {np.mean(e):.4f} ± {np.std(e,ddof=1):.4f} [{min(e):.3f},{max(e):.3f}]',flush=True)
for w in (1,0):
    b0,b1=('p_full',) *2 if w else ('p_no_age_weighting',)*2
    line('AURA w%d'%w,[PI[b0].values]+[R_[f'seed{s}|AURA|{w}']['P'].mean(0) for s in range(1,5) if f'seed{s}|AURA|{w}' in R_],[PE[b0].values]+[R_[f'seed{s}|AURA|{w}']['Pe'].mean(0) for s in range(1,5) if f'seed{s}|AURA|{w}' in R_])
for v in ('no_quantum','classical_twin','uniform_gate'): K=[f'seed{s}|{v}|1' for s in range(1,5) if f'seed{s}|{v}|1' in R_]; line(v,[PI['p_'+v].values]+[R_[k]['P'].mean(0) for k in K],[PE['p_'+v].values]+[R_[k]['Pe'].mean(0) for k in K])
for v in ('mlp12','mlp64','moe_all','groups_fixed'): K=[f'arch|{v}|1']+[f'seed{s}|{v}|1' for s in range(1,5) if f'seed{s}|{v}|1' in R_]; line(v,[R_[k]['P'].mean(0) for k in K],[R_[k]['Pe'].mean(0) for k in K])
for v in ('mlp12','mlp64','moe_all','groups_fixed'):
    b=R_[f'arch|{v}|1']; p,pe=b['P'].mean(0),b['Pe'].mean(0); de=dec(b).astype(int); dee=((b['Pe']-b['Te']).mean(0)>=0).astype(int)
    print(v,'AUC',A(yd,p).round(3),ci(yd,p),'AURA minus',delong(yd,f,p),dci(yd,f,p),'mcn',mcnemar(yd,PI.pred_full.values,de),'| VOICED',A(ye,pe).round(3),ci(ye,pe),delong(ye,fe,pe),dci(ye,fe,pe),'mcn',mcnemar(ye,PE.pred_full.values,dee))
# paired seeds: AURA balanced minus unbalanced
s=[(np.mean([A(yd[q],R_[f'seed{i}|AURA|1']['P'].mean(0)[q])-A(yd[q],R_[f'seed{i}|AURA|0']['P'].mean(0)[q]) for q in M]),A(ye,R_[f'seed{i}|AURA|1']['Pe'].mean(0))-A(ye,R_[f'seed{i}|AURA|0']['Pe'].mean(0))) for i in range(1,5) if f'seed{i}|AURA|0' in R_]; print('matched gain and external gain per new seed',np.round(s,4).tolist())
