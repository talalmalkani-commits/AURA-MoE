import sys; sys.path.insert(0,'scripts')
from core import *
part=sys.argv[1]; torch.set_num_threads(1); A=roc_auc_score
def L(c,w,d): q=pd.read_csv(f'work/win/{c}_win{w}.csv').set_index('id').loc[d.id]; return q[FEATS].values.astype(float)
if part=='agree':
    print('same as main 1.0:',np.nanmax(abs(L('svd','1.0',dev)-Xd)),np.nanmax(abs(L('voiced','1.0',ext)-Xe)))
    for c,d,ws in(('svd',dev,('0.39','0.5','0.75','2.0')),('voiced',ext,('0.39','0.5','0.75','2.0','4.0'))):
        X1=L(c,'1.0',d)
        for w in ws:
            X=L(c,w,d); r=np.array([stats.spearmanr(X[:,j],X1[:,j],nan_policy='omit')[0] for j in range(35)]); o=np.argsort(r); print(c,w,'median rho',np.median(r).round(2),'groups',{g:np.median(r[SLICES[g]]).round(2) for g in GROUPS},'lowest',[(FEATS[j],r[j].round(2)) for j in o[:4]])
    s=dev.win_s.values; print('AUC of window length',A(yd,s).round(3),'share<1',(s[yd==0]<1).mean(),(s[yd==1]<1).mean(),'by age rho',stats.spearmanr(s,aged)); p=PI.p_full.values
    for n,k in(('short',s<1),('long',s>=1)): print(n,k.sum(),'AUC',A(yd[k],p[k]).round(3),'sens',PI.pred_full.values[k&(yd==1)].mean().round(3),'spec',1-PI.pred_full.values[k&(yd==0)].mean().round(3))
else:
    w=part; X=L('svd',w,dev); E=L('voiced',w,ext); P=np.zeros((5,len(yd)))
    for r,k,tr,te in folds: P[r,te]=predict(fit_bundle(X[tr],yd[tr],aged[tr],sexd[tr],'full',1000*r+k),X[te])
    fin=[fit_bundle(X,yd,aged,sexd,'full',7000+r) for r in range(5)]; print('retrained window',w,'SVD',A(yd,P.mean(0)).round(3),'VOICED same window',A(ye,np.mean([predict(b,E) for b in fin],0)).round(3),{q:A(ye,np.mean([predict(b,L('voiced',q,ext)) for b in fin],0)).round(3) for q in(('0.39','0.5','0.75','1.0','2.0','4.0') if w=='1.0' else ())},flush=True)
