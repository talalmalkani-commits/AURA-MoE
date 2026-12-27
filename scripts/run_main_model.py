import sys,pickle,time; sys.path.insert(0,'scripts')
from core import *
v=sys.argv[1]; t=time.time()
def job(r,k,a,b): return r,k,a,b,fit_bundle(Xd[a],yd[a],aged[a],sexd[a],v,1000*r+k)
if __name__=='__main__':
    import core
    nn_=v not in BASE
    out=Parallel(4 if len(sys.argv)<3 else int(sys.argv[2]))(delayed(job)(*f) for f in folds)
    fin=[fit_bundle(Xd,yd,aged,sexd,v,7000+r) for r in range(5)]
    P=np.zeros((5,len(yd)))
    for r,k,a,b,B in out: P[r,b]=predict(B,Xd[b])
    E=np.stack([predict(B,Xe) for B in fin])
    print(v,'int',roc_auc_score(yd,P.mean(0)),'maxdiff',abs(P.mean(0)-PI['p_'+v]).max(),'ext',roc_auc_score(ye,E.mean(0)),'maxdiff',abs(E.mean(0)-PE['p_'+v]).max(),round(time.time()-t),'s',flush=True)
    pickle.dump(dict(P=P,E=E,out=[(r,k,a,b,{x:B[x] for x in('a','b','thr','q')},[m.state_dict() if hasattr(m,'state_dict') else None for m in B['models']]) for r,k,a,b,B in out],fin=[({x:B[x] for x in('a','b','thr','q')},[m.state_dict() if hasattr(m,'state_dict') else None for m in B['models']]) for B in fin]),open(f'work/run_{v}.pkl','wb'))
