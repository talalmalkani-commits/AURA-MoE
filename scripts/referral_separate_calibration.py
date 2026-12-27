# independent-calibration referral: outer training part split 80/20 (stratified by label); 4 networks (4 seeds) trained on the 80%,
# their mean log-odds is ONE fixed predictor; Platt scaling uses half of the 20%, conformal limits the other half
import sys,pickle,time; sys.path.insert(0,'scripts')
from core import *
from sklearn.model_selection import train_test_split
torch.set_num_threads(1)
def Uof(ms,X):
    with torch.no_grad(): return np.mean([(lambda o:(o[5]+o[6]).numpy())(m(torch.tensor(X,dtype=torch.float32),True)) for m in ms],0)
def sp(X,y,a,s,seed,XT):
    i=np.arange(len(y)); fit,cal=train_test_split(i,test_size=.25,stratify=y,random_state=seed); c1,c2=train_test_split(cal,test_size=.6,stratify=y[cal],random_state=seed)
    ms=[fit_model(X[fit],y[fit],weights(y[fit],a[fit],s[fit]),'full',seed*10+k) for k in range(4)]; z=lambda Q:np.mean([logit(m,Q) for m in ms],0)
    pl=LogisticRegression(C=1e3,class_weight='balanced').fit(z(X[c1])[:,None],y[c1]); pr=lambda Q:pl.predict_proba(z(Q)[:,None])[:,1]; p=pr(X[c2]); yc=y[c2]; q={}
    for al in(.05,.1,.2,.3):
        t=[]
        for c in(0,1): sc=np.sort(1-(p if c else 1-p)[yc==c]); k=math.ceil((len(sc)+1)*(1-al)); t.append(sc[k-1] if k<=len(sc) else 1.)
        q[al]=t
    return pr(XT),q,Uof(ms,XT),(sum(yc==0),sum(yc==1))
def job(r,k,tr,te): return r,te,*sp(Xd[tr],yd[tr],aged[tr],sexd[tr],50000+1000*r+k,Xd[te])
def show(n,y,L):
    R={}
    for al in(.05,.1,.2,.3):
        o=[]
        for p,q0,q1,U in L[al]:
            s0,s1=p<=q0,1-p<=q1; cov=np.where(y==1,s1,s0); one=s0^s1; em=~s0&~s1; pred=s1.astype(int); o.append(dict(cov=cov.mean(),cov_h=cov[y==0].mean(),cov_d=cov[y==1].mean(),size=(s0*1+s1).mean(),empty=em.mean(),refer=1-one.mean(),ref_h=1-one[y==0].mean(),ref_d=1-one[y==1].mean(),err=(pred!=y)[one].mean(),sens_ans=(pred==1)[one&(y==1)].mean(),spec_ans=(pred==0)[one&(y==0)].mean(),npv=(y==0)[one&(pred==0)].mean(),ppv=(y==1)[one&(pred==1)].mean()))
        R[al]=pd.DataFrame(o).mean()
    print(n); print(pd.DataFrame(R).T.round(3).to_string())
if __name__=='__main__':
    t=time.time(); res=Parallel(int(sys.argv[1]))(delayed(job)(*f) for f in folds); ex=Parallel(int(sys.argv[1]))(delayed(sp)(Xd,yd,aged,sexd,90000+r,Xe) for r in range(5)); pickle.dump((res,ex),open('work/e2.pkl','wb')); print('s',time.time()-t,'cal sizes',res[0][5],ex[0][3])
    n=len(yd); P=np.zeros((5,n));U=P.copy(); L={}
    for r,te,p,q,u,_ in res: P[r,te]=p;U[r,te]=u
    for al in(.05,.1,.2,.3):
        Q=np.zeros((2,5,n))
        for r,te,p,q,u,_ in res: Q[0,r,te],Q[1,r,te]=q[al]
        L[al]=[(P[r],Q[0,r],Q[1,r],U[r]) for r in range(5)]
    show('SVD',yd,L); show('VOICED',ye,{al:[(p,np.full(len(ye),q[al][0]),np.full(len(ye),q[al][1]),u) for p,q,u,_ in ex] for al in(.05,.1,.2,.3)})
    print('AUC SVD',roc_auc_score(yd,P.mean(0)),'VOICED',roc_auc_score(ye,np.mean([e[0] for e in ex],0)))
