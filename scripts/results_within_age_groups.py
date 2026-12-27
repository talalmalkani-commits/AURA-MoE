import sys; sys.path.insert(0,'scripts')
from core import *
A=roc_auc_score; b,u=PI.p_full.values,PI.p_no_age_weighting.values; g=np.random.default_rng(42)
for n,k in (('<40',aged<40),('>=40',aged>=40),('40-59',(aged>=40)&(aged<60)),('60+',aged>=60)):
    h,d=np.where(k&(yd==0))[0],np.where(k&(yd==1))[0]; q=[np.r_[g.choice(h,len(h)),g.choice(d,len(d))] for _ in range(1000)]
    print(n,len(h),len(d),'AUC unb',A(yd[k],u[k]).round(3),'bal',A(yd[k],b[k]).round(3),'diff CI',np.quantile([A(yd[i],b[i])-A(yd[i],u[i]) for i in q],[.025,.975]).round(3))
    # specificity at sens .60 and .76 within group
    for s in(.6,.76): print('   spec at sens',s,[round((p[h]<np.quantile(p[d],1-s)).mean(),3) for p in(u,b)])
# gap in false alarm between older and younger
dp,du=PI.pred_full.values,PI.pred_no_age_weighting.values; y0,o0=np.where((aged<40)&(yd==0))[0],np.where((aged>=40)&(yd==0))[0]
B=[(dp[o].mean()-dp[y].mean(),du[o].mean()-du[y].mean()) for o,y in((g.choice(o0,len(o0)),g.choice(y0,len(y0))) for _ in range(2000))]; B=np.array(B); print('FA gap older-younger bal',dp[o0].mean()-dp[y0].mean(),np.quantile(B[:,0],[.025,.975]),'unb',du[o0].mean()-du[y0].mean(),np.quantile(B[:,1],[.025,.975]))
# share of weights at the floor in inner folds
c=t=0
for r,k,tr,te in folds:
    for a,_ in StratifiedKFold(4,shuffle=True,random_state=1000*r+k).split(Xd[tr],yd[tr]):
        i=tr[a]; ag=(aged[i]-aged[i].mean())/aged[i].std(); Z=np.c_[ag,ag**2,sexd[i],ag*sexd[i]]; e=LogisticRegression(max_iter=1000).fit(Z,yd[i]).predict_proba(Z)[:,1]; q=np.where(yd[i]==1,1-e,e); c+=(q<.02).sum(); t+=len(i)
print('floor hits',c,t,c/t)
