# age-and-sex-conditional AUC: every healthy speaker is compared only with patients of the same sex and at most 2 years apart
import sys; sys.path.insert(0,'scripts')
from core import *
K=['AURA','LR','SVM','RF','GB','hubert','wav2vec2']; Z={k:np.load(f'work/aud_{k}.npz') for k in K}
for name,y,age,sx,U,B in(('SVD',yd,aged,sexd,'unb','bal'),('VOICED',ye,ext.age.values.astype(float),(ext.sex=='M').values.astype(float),'eunb','ebal')):
    H,D=np.where(y==0)[0],np.where(y==1)[0]
    def pairs(c): ia,ib=np.meshgrid(H,D,indexing='ij'); k=(sx[ia]==sx[ib])&(abs(age[ia]-age[ib])<=c); return ia[k],ib[k]
    for c in (1,2,3):
        ia,ib=pairs(c); C=np.array([[((p[ib]>p[ia])+.5*(p[ib]==p[ia])) for p in (Z[k][U],Z[k][B])] for k in K]).reshape(14,-1).astype(np.float32); pt=C.mean(1).reshape(7,2)
        print(name,'caliper',c,'pairs',len(ia),'healthy',len(set(ia)),'patients',len(set(ib)),dict(zip(K,pt.round(3).tolist())),'mean diff',(pt[:,1]-pt[:,0]).mean().round(4),flush=True)
        if c==2:
            g=np.random.default_rng(42); T=[]
            for _ in range(1000):
                w=np.bincount(g.choice(H,len(H)),minlength=len(sx))+np.bincount(g.choice(D,len(D)),minlength=len(sx)); q=(w[ia]*w[ib]).astype(np.float32); T.append((C@q/q.sum()).reshape(7,2))
            T=np.array(T); df=T[...,1]-T[...,0]
            for i,k in enumerate(K): print(' ',k,'unb',np.quantile(T[:,i,0],[.025,.975]).round(3),'bal',np.quantile(T[:,i,1],[.025,.975]).round(3),'diff',(pt[i,1]-pt[i,0]).round(3),np.quantile(df[:,i],[.025,.975]).round(3),'P',(2*stats.norm.sf(abs(pt[i,1]-pt[i,0])/df[:,i].std(ddof=1))).round(3))
            m=df.mean(1); d0=(pt[:,1]-pt[:,0]).mean(); print('  mean',np.quantile(m,[.025,.975]).round(3),'P',2*stats.norm.sf(abs(d0)/m.std(ddof=1)))
