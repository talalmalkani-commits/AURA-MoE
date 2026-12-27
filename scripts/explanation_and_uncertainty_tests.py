import sys,pickle; sys.path.insert(0,'scripts')
from core import *
from itertools import combinations
torch.set_num_threads(1)
D=pickle.load(open('work/run_full.pkl','rb'))
def mk_(sd): m=QPhysMoE(Xd[:50],'full'); m.load_state_dict(sd); return m.eval()
fin=[dict(b,models=[mk_(s) for s in S_]) for b,S_ in D['fin']]; B0=fin[0]; part=sys.argv[1]
med=np.nanmedian(Xd,0); fill=lambda X:np.where(np.isfinite(X),X,med); G={g:SLICES[g] for g in GROUPS}
if part=='values':   # SHAP values of single features for every VOICED speaker (first final model)
    import shap; f=lambda X:B0['a']*np.mean([logit(m,X) for m in B0['models']],0)+B0['b']; rs=np.random.default_rng(SEED); ix=rs.choice(len(Xe),len(Xe),replace=False); bg=fill(Xd[rs.choice(len(Xd),50,replace=False)])
    sv=shap.Explainer(f,shap.maskers.Independent(bg,max_samples=50),algorithm='permutation',feature_names=FEATS,seed=SEED)(fill(Xe[ix]),max_evals=4*len(FEATS)+4,silent=True).values
    T_=pd.DataFrame({'feature':FEATS,'group':[g for g in GROUPS for _ in GROUPS[g]],'mean_abs_shap':np.abs(sv).mean(0)}).sort_values('mean_abs_shap',ascending=False); T_.to_csv(R+'table_shap.csv',index=False)
    np.savez(R+'shap_values.npz',shap=sv,X=Xe[ix],ids=np.array([str(i) for i in ext.id.values[ix]],dtype='U')); print(T_.head(12).round(3).to_string(index=False)); print((T_.groupby('group').mean_abs_shap.sum()/T_.mean_abs_shap.sum()).round(3))
if part=='shap':
    f=lambda X:B0['a']*np.mean([logit(m,X) for m in B0['models']],0)+B0['b']; rs=np.random.default_rng(42); bg=fill(Xd[rs.choice(len(Xd),200,replace=False)]); X=fill(Xe); K=list(G)
    v={}
    for r in range(4):
        for S in combinations(range(3),r):
            idx=sum([G[K[i]] for i in S],[]); o=np.zeros(len(X))
            for i in range(len(X)): Z=bg.copy(); Z[:,idx]=X[i,idx]; o[i]=f(Z).mean()
            v[S]=o
    ph={}
    for i in range(3):
        o=np.zeros(len(X))
        for r in range(3):
            for S in combinations([j for j in range(3) if j!=i],r): o+=math.factorial(r)*math.factorial(2-r)/6*(v[tuple(sorted(S+(i,)))]-v[S])
        ph[K[i]]=o
    t=sum(np.abs(o).mean() for o in ph.values()); json.dump({k:100*np.abs(o).mean()/t for k,o in ph.items()},open('work/group_shares.json','w')); print('grouped Shapley share (joint masking)',{k:(round(np.abs(o).mean(),3),round(np.abs(o).mean()/t,3)) for k,o in ph.items()})
    print('AUC of each group contribution alone VOICED',{k:round(roc_auc_score(ye,o),3) for k,o in ph.items()}); print('mean contribution healthy/disorder',{k:(round(o[ye==0].mean(),3),round(o[ye==1].mean(),3)) for k,o in ph.items()})
    g=np.random.default_rng(1)
    for nm,X0,y,pr in(('VOICED',Xe,ye,None),):
        base=roc_auc_score(y,np.mean([predict(b,X0) for b in fin],0))
        for k,ix in G.items():
            d=[]
            for _ in range(50): Z=X0.copy(); q=g.permutation(len(Z)); Z[:,ix]=Z[q][:,ix]; d.append(base-roc_auc_score(y,np.mean([predict(b,Z) for b in fin],0)))
            print('group permutation AUC drop',nm,k,round(np.mean(d),4),np.round(np.quantile(d,[.025,.975]),3))
    # within SVD on the held-out folds
    base=[];dd={k:[] for k in G}
    for r,k_,a_,b_,Bq,S_ in D['out'][:25]:
        BB=dict(Bq,models=[mk_(s) for s in S_]); b0=roc_auc_score(yd[b_],predict(BB,Xd[b_]))
        for k,ix in G.items():
            for _ in range(3): Z=Xd[b_].copy(); q=g.permutation(len(Z)); Z[:,ix]=Z[q][:,ix]; dd[k].append(b0-roc_auc_score(yd[b_],predict(BB,Z)))
    print('group permutation AUC drop SVD folds',{k:(round(np.mean(v),4),round(np.std(v),3)) for k,v in dd.items()})
if part=='del':
    m0=B0['models'][0]; Xs=lambda X:m0.standardise(torch.tensor(np.asarray(X),dtype=torch.float32)).numpy().astype(float); lo,hi,mu,sd=[getattr(m0,k).numpy() for k in('lo','hi','mu','sd')]; back=lambda Z:Z*sd+mu
    H=Xs(Xd[yd==0]); mh=H.mean(0); Sg=.95*np.cov(H.T)+.05*np.diag(H.var(0)); P=np.linalg.inv(Sg); mah=lambda Z:np.sqrt(np.einsum('ij,jk,ik->i',Z-mh,P,Z-mh)); print('Mahalanobis healthy SVD median, 95%',np.quantile(mah(H),[.5,.95]).round(2))
    Zs=np.load(R+'shap_values.npz'); od={i:k for k,i in enumerate(Zs['ids'])}; sv=Zs['shap'][[od[i] for i in ext.id]]; pe=predict(B0,Xe); fl=np.where((ye==1)&(pe>=B0['thr']))[0]; X=Xs(Xe[fl]); hm=np.median(H,0)
    def curve(o,cond):
        c=[predict(B0,back(X))]; M=[np.median(mah(X))]
        for s in range(1,36):
            Z=X.copy()
            for i in range(len(X)):
                S=o[i,:s]; K=np.setdiff1d(np.arange(35),S)
                Z[i,S]=(mh[S]+(Sg[np.ix_(S,K)]@np.linalg.solve(Sg[np.ix_(K,K)],X[i,K]-mh[K]) if len(K) else 0)) if cond else hm[S]
            c.append(predict(B0,back(Z))); M.append(np.median(mah(Z)))
        c=np.array(c).mean(1); return c,np.array(M)
    o=np.argsort(-sv[fl],1); g=np.random.default_rng(0); res={}
    for cond in(0,1):
        a,Ma=curve(o,cond); z,_=curve(o[:,::-1],cond); r=np.mean([curve(np.array([g.permutation(35) for _ in fl]),cond)[0] for _ in range(5)],0); res[cond]=(a,r,z)
        print('conditional' if cond else 'healthy median',len(fl),'start',a[0].round(3),'after5',a[5].round(3),r[5].round(3),z[5].round(3),'mean drop incl step0',[(c[0]-c).mean().round(3) for c in(a,r,z)],'Mahal after 0,5,10',Ma[[0,5,10]].round(2))
    pickle.dump(res,open('work/del.pkl','wb'))
if part=='cf':
    exec(cut('def counterfactual(','torch.set_num_threads(max').replace('FINAL["full"][0]','B0'))
    pe=predict(B0,Xe); th=B0['thr']; sick=np.where((ye==1)&(pe>=th))[0]; sick=sick[np.argsort(np.abs(pe[sick]-np.median(pe[sick])))][:40]; m0=B0['models'][0]; ST=lambda X:m0.standardise(torch.tensor(np.asarray(X),dtype=torch.float32)).numpy().astype(float)
    C=[counterfactual(Xe[i],0) for i in sick]; ok=[k for k,c in enumerate(C) if c is not None]; Z0=ST(Xe[sick])[ok]; Z1=Z0+np.array([C[k] for k in ok]); A_=ST(Xd); H=A_[yd==0]; print('found',len(ok),'of',len(sick))
    def knn(Z,Q,k=5,self_=False): d=np.sort(np.sqrt(((Z[:,None]-Q[None])**2).sum(-1)),1); return d[:,1:k+1].mean(1) if self_ else d[:,:k].mean(1)
    ra=np.quantile(knn(A_,A_,self_=True),.95); print('5NN distance to SVD: 95th pct real',ra.round(2),'before',np.median(knn(Z0,A_)).round(2),'after',np.median(knn(Z1,A_)).round(2),'share of cf within real 95%',(knn(Z1,A_)<=ra).mean().round(3),'originals',(knn(Z0,A_)<=ra).mean().round(3))
    ch=np.array([C[k] for k in ok]); J=[FEATS.index(f) for f in('jitter_local','jitter_rap','jitter_ppq5')]; print('features changed >0.1 SD median',np.median((abs(ch)>.1).sum(1)),'share',{f:round((abs(ch[:,FEATS.index(f)])>.1).mean(),3) for f in('jitter_local','jitter_ppq5','shimmer_local','jitter_rap','mfcc9')}); 
    s=np.sign(ch[:,J]); print('jitter changed inconsistently (one measure moved >0.5SD, another <0.1)',((abs(ch[:,J]).max(1)>.5)&(abs(ch[:,J]).min(1)<.1)).mean().round(3))
if part=='unc':
    def Uo(ms,X):
        with torch.no_grad(): o=[m(torch.tensor(X,dtype=torch.float32),True) for m in ms]
        return np.mean([(q[5]+q[6]).numpy() for q in o],0),np.mean([q[5].numpy() for q in o],0),np.mean([q[6].numpy() for q in o],0),np.std([q[0].numpy() for q in o],0)
    Ui=np.zeros((4,5,len(yd)))
    for r,k,a_,b_,_,S_ in D['out']: Ui[:,r,b_]=Uo([mk_(s) for s in S_],Xd[b_])
    Ue=np.array([Uo(b['models'],Xe) for b in fin]).mean(0); np.savez('work/U.npz',U=Ui.mean(1)[0],H=Ui.mean(1)[1],Ue=Ue[0],He=Ue[1]); g=np.random.default_rng(42)
    for n,y,p,V in(('SVD',yd,PI.p_full.values,Ui.mean(1)),('VOICED',ye,PE.p_full.values,Ue)):
        H=-(p*np.log(p)+(1-p)*np.log(1-p)); sc={'U (routing)':V[0],'entropy of classical score':V[1],'expert disagreement':V[2],'spread of 4 networks':V[3],'final probability (entropy = max prob)':H}; e=((p>=.5)!=y).astype(float)
        def au(s,e): o=np.argsort(s,kind='stable'); return (np.cumsum(e[o])/np.arange(1,len(e)+1)).mean()
        bs=[g.choice(len(y),len(y)) for _ in range(1000)]
        for k,s in sc.items(): o=np.argsort(s); d=[au(s[i],e[i])-au(H[i],e[i]) for i in bs]; print(n,k,'AURC',round(au(s,e),4),'minus final-prob',np.quantile(d,[.025,.975]).round(4),'error-detection AUC',roc_auc_score(e,s).round(3),'err@20/40/60%',[round(e[o[:int(q*len(e))]].mean(),3) for q in(.2,.4,.6)],'patients@40%',y[o[:int(.4*len(e))]].mean().round(3))
if part=='pcs':
    exec([l for l in open('scripts/physiological_consistency.py') if l.startswith('dirs=')][0]); R_={(st,t):[] for st in(.1,.25,.5,1.) for t in(1e-5,1e-4,1e-3,1e-2)}; per={f:[] for f in dirs}
    for r,k,a,b_,Bq,S_ in D['out']:
        B=dict(Bq,models=[mk_(s) for s in S_]); md=np.nanmedian(Xd[a],0); sd=np.nanstd(Xd[a],0); X=np.where(np.isfinite(Xd[b_]),Xd[b_],md); p=predict(B,X)
        for st in(.1,.25,.5,1.):
            De={}
            for f,d in dirs.items(): X2=X.copy(); X2[:,FEATS.index(f)]+=st*sd[FEATS.index(f)]; De[f]=d*(predict(B,X2)-p)
            for t in(1e-5,1e-4,1e-3,1e-2): z=np.concatenate(list(De.values())); m=abs(z)>t; R_[st,t].append((z[m]>0).mean())
            if st==.25: [per[f].append((v[abs(v)>1e-4]>0).mean()) for f,v in De.items()]
    print({k:(round(np.mean(v),3),round(np.std(v,ddof=1),3)) for k,v in R_.items()}); print({f:round(np.mean(v),2) for f,v in per.items()})
