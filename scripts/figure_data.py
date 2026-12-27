"""Numbers for the result figures that need bootstrap samples (writes figdata.npz)."""
from figure_helpers import *
K=['AURA','LR','SVM','RF','GB','hubert','wav2vec2']; Z={k:np.load(f'work/aud_{k}.npz') for k in K}; w=weights(yd,aged,sexd)
def wa(a,b,p):
    o=np.argsort(p[a]);cw=np.r_[0,np.cumsum(w[a][o])];s=p[a][o];l=cw[np.searchsorted(s,p[b],'left')];r=cw[np.searchsorted(s,p[b],'right')]; return (w[b]*(l+r)/2).sum()/w[b].sum()/cw[-1]
h,d=np.where(yd==0)[0],np.where(yd==1)[0]; g=np.random.default_rng(42); f=lambda a,b:[wa(a,b,Z[k]['bal'])-wa(a,b,Z[k]['unb']) for k in K]
z=np.array(f(h,d)); D=np.array([f(g.choice(h,len(h)),g.choice(d,len(d))) for _ in range(2000)]); o=dict(fam_z=z,fam_lo=np.quantile(D,.025,0),fam_hi=np.quantile(D,.975,0),fam_all=np.array([(roc_auc_score(yd,Z[k]['unb']),roc_auc_score(yd,Z[k]['bal'])) for k in K]))
VR=['no_quantum','classical_twin','ungated_quantum','uniform_gate','only_perturbation','only_noise','only_spectral','only_quantum','no_age_weighting']; g=np.random.default_rng(42)
for y,P,tb in((yd,PI,'internal'),(ye,PE,'external')):
    T_=pd.read_csv(R+f'table_{tb}_tests.csv').set_index('comparison'); h,d=np.where(y==0)[0],np.where(y==1)[0]; bs=[np.r_[g.choice(h,len(h)),g.choice(d,len(d))] for _ in range(1000)]
    M=P[['p_full']+['p_'+v for v in VR]].values; bb=np.array([(stats.rankdata(M[i],axis=0)[len(h):].sum(0)-len(d)*(len(d)+1)/2)/len(h)/len(d) for i in bs]); dd=bb[:,:1]-bb[:,1:]
    o['abl_'+tb]=np.array([[T_.loc['full vs '+v].delta_AUC,*np.quantile(dd[:,i],[.025,.975]),T_.loc['full vs '+v].DeLong_p_holm] for i,v in enumerate(VR)])
np.savez('work/figdata.npz',**o); print(z.round(3),o['fam_lo'].round(3),o['fam_hi'].round(3)); print(o['abl_internal'].round(3)); print(o['abl_external'].round(3))
