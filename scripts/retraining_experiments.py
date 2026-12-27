# retraining experiments: cohort restrictions, seeds, architecture controls
import sys,pickle,re,time; sys.path.insert(0,'scripts')
from core import *
import core
torch.set_num_threads(1)
pat=r'Vox senilis|Gesangsstimme|Sängerstimme|Balbuties|Poltersyndrom|Non-fluency|Rhinophonie'
only=dev.dx.apply(lambda s:s!='healthy' and all(re.search(pat,t) for t in s.split(', '))).values
short=dev.win_s.values<1
print('only',only.sum(),'short',short.sum(),short[yd==0].sum(),short[yd==1].sum(),flush=True)
# ---- architecture controls (same scaling, loss, optimiser, epochs, inner folds)
class Ctl(QPhysMoE):
    def __init__(s,X,kind):
        QPhysMoE.__init__(s,X,'no_quantum'); s.k=kind; mlp=lambda d,h:nn.Sequential(nn.Dropout(.1),nn.Linear(d,h),nn.Tanh(),nn.Dropout(.2),nn.Linear(h,1)); d=len(FEATS)
        if kind.startswith('mlp'): s.net=mlp(d,int(kind[3:])); s.ex=nn.ModuleList(); s.gate=None; s.q=None
        if kind=='moe_all': s.ex=nn.ModuleList([mlp(d,3) for _ in range(3)]); s.q=None     # experts see all features
        if kind=='groups_fixed': s.gate=None; s.q=None
    def forward(s,x,parts=False):
        z=s.standardise(x)
        if s.k.startswith('mlp'): return (s.net(z).squeeze(-1),None) if parts else s.net(z).squeeze(-1)
        L=torch.stack([e(z if s.k=='moe_all' else z[:,SLICES[g]]).squeeze(-1) for e,g in zip(s.ex,EXPERTS)],1)
        w=torch.softmax(s.gate(z),1) if s.gate is not None else torch.full_like(L,1/3); o=(w*L).sum(1); return (o,L) if parts else o
def tr_ctl(X,y,sw,kind,seed):
    torch.manual_seed(seed); m=Ctl(X,kind); Xt,yt,wt=(torch.tensor(np.asarray(a),dtype=torch.float32) for a in(X,y,sw))
    opt=torch.optim.AdamW([p for p in m.parameters()],lr=.01,weight_decay=.02); sch=torch.optim.lr_scheduler.OneCycleLR(opt,.02,total_steps=EPOCHS)
    bce=lambda o:(F.binary_cross_entropy_with_logits(o,yt,reduction='none')*wt).mean()
    for _ in range(EPOCHS):
        m.train(); o,L=m(Xt,True); loss=bce(o)+(0 if L is None else .2*sum(bce(L[:,i]) for i in range(3))); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),2.); opt.step(); sch.step()
    return m.eval()
_o=core.train_torch
def tt(X,y,sw,v,seed): return tr_ctl(X,y,sw,v[4:],seed) if v.startswith('ctl_') else _o(X,y,sw,v,seed)
core.train_torch=tt
def run(tag,v,keep=None,seed0=0,use_w=True,Xi=None,Xo=None):
    """full nested CV on a cohort; returns pooled speaker predictions and external predictions"""
    core.train_torch=tt   # needed in worker processes too
    k=np.arange(len(yd)) if keep is None else np.where(keep)[0]; X=(Xd if Xi is None else Xi)[k]; XE=Xe if Xo is None else Xo; y,a,sx=yd[k],(aged if use_w else np.full(len(yd),np.nan))[k],sexd[k]
    P=np.zeros((5,len(k)));T=P.copy()
    for r in range(REPEATS):
        for f,(i,j) in enumerate(StratifiedKFold(OUTER,shuffle=True,random_state=SEED+r).split(X,y)):
            B=core.fit_bundle(X[i],y[i],a[i],sx[i],v,1000*r+f+seed0*100003); P[r,j]=predict(B,X[j]);T[r,j]=B['thr']
    Bs=[core.fit_bundle(X,y,a,sx,v,7000+r+seed0*100003) for r in range(5)]; Pe=np.stack([predict(B,XE) for B in Bs]); Te=np.array([B['thr'] for B in Bs])[:,None]
    return tag,dict(k=k,P=P,T=T,Pe=Pe,Te=Te)
if __name__=='__main__':
    M=dict(LR='LogReg',SVM='SVM-RBF',RF='RandomForest',GB='GradientBoosting'); J=[]
    for w in(1,0):
        for n,v in dict(AURA='full',**M).items():
            J+= [(f'excl69|{n}|{w}',v,~only,0,w),(f'long|{n}|{w}',v,~short,0,w),(f'age40|{n}|{w}',v,aged>=40,0,w),(f'agelt40|{n}|{w}',v,aged<40,0,w),(f'age30_60|{n}|{w}',v,(aged>=30)&(aged<=60),0,w)]
        J+=[(f'seed{s}|AURA|{w}','full',None,s,w) for s in range(1,5)]
        J+=[(f'arch|{c}|{w}','ctl_'+c,None,0,w) for c in('mlp12','mlp64','moe_all','groups_fixed')]
        J+=[(f'seed{s}|{c}|1','ctl_'+c,None,s,1) for s in range(1,5) for c in('mlp12','mlp64','moe_all','groups_fixed')] if w else []
        J+=[(f'seed{s}|{c}|1',c,None,s,1) for s in range(1,5) for c in('no_quantum','classical_twin','uniform_gate')] if w else []
    m0=Ctl(Xd[:60],'mlp12'); print({c:sum(p.numel() for p in Ctl(Xd[:60],c).parameters()) for c in('mlp12','mlp64','moe_all','groups_fixed')},len(J),flush=True)
    J.sort(key=lambda q:(0 if 'arch' in q[0] else 2 if 'seed' in q[0] else 1))
    t=time.time(); R=pickle.load(open('work/e1.pkl','rb')) if __import__('os').path.exists('work/e1.pkl') else {}
    J=[q for q in J if q[0] not in R]
    for tag,o in Parallel(3,return_as='generator_unordered')(delayed(run)(*q) for q in J):
        R[tag]=o; pickle.dump(R,open('work/e1.pkl.tmp','wb')); __import__('os').replace('work/e1.pkl.tmp','work/e1.pkl')
        p=o['P'].mean(0); print(round(time.time()-t),tag,len(p),round(roc_auc_score(yd[o['k']],p),4),round(roc_auc_score(ye,o['Pe'].mean(0)),4),flush=True)
    print('ALLDONE',flush=True)
