import sys; sys.path.insert(0,'scripts')
from core import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Liberation Sans'],'font.size':8,'axes.titlesize':8,'axes.linewidth':.6,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5})
def holm(p):
    p=np.asarray(p,float);o=np.argsort(p);a=np.empty(len(p));a[o]=np.minimum(1,np.maximum.accumulate(p[o]*(len(p)-np.arange(len(p)))));return a
K=['AURA','LR','SVM','RF','GB','hubert','wav2vec2']; L=['AURA-MoE','Logistic regression','SVM (RBF)','Random forest','Gradient boosting','HuBERT (frozen)','wav2vec 2.0 (frozen)']
Z={k:np.load(f'work/aud_{k}.npz') for k in K}; w=weights(yd,aged,sexd)
def wa(a,b,p):
    o=np.argsort(p[a]);cw=np.r_[0,np.cumsum(w[a][o])];s=p[a][o];l=cw[np.searchsorted(s,p[b],'left')];r=cw[np.searchsorted(s,p[b],'right')]; return (w[b]*(l+r)/2).sum()/w[b].sum()/cw[-1]
h,d=np.where(yd==0)[0],np.where(yd==1)[0]; g=np.random.default_rng(42); D=[]
f=lambda a,b:[wa(a,b,Z[k]['bal'])-wa(a,b,Z[k]['unb']) for k in K]
z=np.array(f(h,d))
for _ in range(2000): a,b=g.choice(h,len(h)),g.choice(d,len(d)); D.append(f(a,b))
D=np.array(D); m=D.mean(1); print('joint mean',z.mean(),np.quantile(m,[.025,.975]),'P',2*stats.norm.sf(z.mean()/m.std(ddof=1)))
p=2*stats.norm.sf(z/D.std(0,ddof=1)); print(dict(zip(K,zip(z.round(4),np.quantile(D,.025,0).round(3),np.quantile(D,.975,0).round(3),p.round(4),holm(p).round(3)))))
# false alarms age>=40 for SSL not computed (thresholds differ); external matched pairs only
pr=__import__('pickle')

A=roc_auc_score; y=np.arange(7)[::-1]
U=[0.649,0.650,0.640,0.643,0.648,0.651,0.637]; B=[0.675,0.665,0.674,0.659,0.674,0.684,0.670]
fig,ax=plt.subplots(1,3,figsize=(6.5,2.3),sharey=True)
q=[(A(yd,Z[k]['unb']),A(yd,Z[k]['bal'])) for k in K]
for a,V,t in((ax[0],q,'(a) All speakers'),(ax[1],list(zip(U,B)),'(b) Matched pairs')):
    for i,(u,b) in enumerate(V): a.plot([u,b],[y[i]]*2,color='#999999',lw=.8,zorder=1)
    a.plot([v[0] for v in V],y,'o',mfc='white',mec='k',ms=4.5,label='Not balanced'); a.plot([v[1] for v in V],y,'o',color='k',ms=4.5,label='Balanced'); a.set_xlabel('AUC in SVD'); a.set_title(t,loc='left')
ax[0].set_xlim(.715,.80); ax[1].set_xlim(.63,.69); h_,l_=ax[0].get_legend_handles_labels()
lo,hi=np.quantile(D,[.025,.975],0); ax[2].errorbar(z,y,xerr=[z-lo,hi-z],fmt='o',color='k',lw=.9,capsize=2,ms=4.5); ax[2].axvline(0,color='#8c8c8c',ls='--',lw=.6); ax[2].set_xlabel('Difference in AUC'); ax[2].set_title('(c) Weighted AUC, gain',loc='left')
ax[0].set_yticks(y,L); ax[0].set_ylim(-.6,6.6)
for x in ax: x.spines[['top','right']].set_visible(False)
fig.legend(h_,l_,ncol=2,loc='lower center',frameon=False,bbox_to_anchor=(.55,-.02)); fig.tight_layout(rect=(0,.07,1,1)); fig.savefig('work/f/fig6.png',dpi=400)
