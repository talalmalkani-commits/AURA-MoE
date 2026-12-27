"""Figures 3, 6 to 14 and A1, drawn from the saved results."""
from figure_helpers import *
from style import *
FD=np.load('work/figdata.npz'); fp,un=PI.p_full.values,PI.p_no_age_weighting.values; pe=PE.p_full.values
def wilson(k,n,z=1.96): p=k/n; c=(p+z*z/2/n)/(1+z*z/n); h=z*np.sqrt(p*(1-p)/n+z*z/4/n**2)/(1+z*z/n); return 100*p,100*(c-h),100*(c+h)
def dot(a,x,y,c,hollow=False,ms=5,m='o',**k): return a.plot(x,y,m,ms=ms,mfc='white' if hollow else c,mec=c,mew=1.1,**k)
def ages():
    f,A=plt.subplots(1,3,figsize=(6.5,2.35),sharey=True); ea=ext.age.values.astype(float); ok=np.isfinite(ea); bins=np.arange(15,96,5)
    for a,s,t,ag,y,w in zip(A,('(a)','(b)','(c)'),('SVD, no weights','SVD, overlap weights','VOICED'),(aged,aged,ea[ok]),(yd,yd,ye[ok]),(np.ones(len(yd)),weights(yd,aged,sexd),np.ones(ok.sum()))):
        for c,g,col,l in((0,1,HEALTHY,'Healthy'),(1,-1,DISORDER,'Disorder')):
            k=y==c; v,_=np.histogram(ag[k],bins,weights=100*w[k]/w[k].sum()); a.bar(bins[:-1]+.4,g*v,4.2,align='edge',color=col,lw=0,label=l); m=np.average(ag[k],weights=w[k]); top=56 if g>0 else -27; a.plot([m,m],[0,top],color=col,lw=.9,ls=(0,(3,2)),zorder=0); a.text(m+1.5,top,f'mean {m:.0f}',color=MUTE,fontsize=6.8,va='top' if g>0 else 'bottom')
        a.axhline(0,color=INK,lw=.6); a.set_ylim(-28,57); a.set_xlim(14,96); a.set_xlabel('Age (years)'); a.set_yticks([-20,0,20,40],['20','0','20','40']); a.set_xticks([20,40,60,80]); ygrid(a)
    A[0].set_ylabel('Speakers in the group (%)'); f.tight_layout(w_pad=1.2,rect=(0,.07,1,.95)); h,l=A[0].get_legend_handles_labels(); f.legend(h,l,ncol=2,loc='lower center',bbox_to_anchor=(.53,.005),handlelength=.9,handleheight=.8)
    for a,s,t in zip(A,('(a)','(b)','(c)'),('SVD, no weights','SVD, overlap weights','VOICED')): letter(f,a,s,t) if a is A[0] else letter(f,a,s,t,a.get_position().x0,18)
    save(f,'Figure_3')
def shortcut():
    AS=np.load('work/age_sex.npz'); f,A=plt.subplots(1,3,figsize=(6.5,2.3),gridspec_kw=dict(width_ratios=[1,1,1.35])); L=['Age and sex alone,\nno voice','Voice, not balanced','Voice, balanced']
    for a,y,V in((A[0],yd,(AS['svd'],un,fp)),(A[1],ye,(AS['voiced'],PE.p_no_age_weighting.values,pe))):
        g=np.random.default_rng(42); h,d=np.where(y==0)[0],np.where(y==1)[0]; ix=[np.r_[g.choice(h,len(h)),g.choice(d,len(d))] for _ in range(2000)]
        for i,(p,c) in enumerate(zip(V,(DISORDER,OFF,ON))): q=roc_auc_score(y,p); lo,hi=np.quantile([roc_auc_score(y[k],p[k]) for k in ix],[.025,.975]); print(i,round(q,3),lo.round(3),hi.round(3)); a.plot([lo,hi],[i,i],color=c,lw=1.5); dot(a,q,i,c,ms=5); a.text(q,i-.2,f'{q:.3f}',ha='center',va='bottom',fontsize=7.6,weight='bold')
        a.axvline(.5,color=INK,lw=.6); a.set_xlim(.5,1); a.set_xticks([.5,.6,.7,.8,.9]); a.set_ylim(2.6,-.6); a.set_yticks(range(3),L if a is A[0] else ['']*3); a.set_xlabel('AUC'); a.spines['left'].set_visible(False); a.tick_params(axis='y',length=0); xgrid(a)
    a=A[2]; ed=[18,25,35,45,120]
    for p,c,m,l,dx,h in((un,OFF,'s','Not balanced',-.06,True),(fp,ON,'o','Balanced',.06,False)):
        q=[p[(yd==0)&(aged>=lo)&(aged<hi)] for lo,hi in zip(ed,ed[1:])]; mu=[x.mean() for x in q]; e=[1.96*x.std(ddof=1)/len(x)**.5 for x in q]; a.errorbar(np.arange(4)+dx,mu,yerr=e,color=c,marker=m,ms=5,lw=1.3,mfc='white' if h else c,mew=1.1,elinewidth=.9,label=l)
    a.set_xticks(range(4),['18-24','25-34','35-44','45+']); a.set_xlabel('Age of healthy speakers (years)'); a.set_ylabel('Mean disorder score'); a.set_ylim(.32,.61); ygrid(a); a.legend(loc='upper left',bbox_to_anchor=(.02,1)); f.tight_layout(w_pad=1.3,rect=(0,0,1,.95)); letter(f,A[0],'(a)','SVD'); letter(f,A[1],'(b)','VOICED',A[1].get_position().x0,18); letter(f,a,'(c)','SVD, healthy speakers'); save(f,'Figure_6')
def families():
    L=['AURA-MoE','Logistic regression','SVM (RBF)','Random forest','Gradient boosting','HuBERT (frozen)','wav2vec 2.0 (frozen)']; y=np.arange(7); M=np.load('work/families.npz')['matched']
    f,A=plt.subplots(1,3,figsize=(6.5,2.6),sharey=True)
    for a,V in((A[0],FD['fam_all']),(A[1],M)):
        rows(a,7)
        for i,(u,b) in enumerate(V): a.annotate('',(b,i),(u,i),arrowprops=dict(arrowstyle='-',color=RULE,lw=2.2,shrinkA=0,shrinkB=0),zorder=1); dot(a,u,i,OFF,True,label='Not balanced' if i==0 else None); dot(a,b,i,ON,label='Balanced' if i==0 else None)
        a.set_xlabel('AUC')
    A[0].set_xlim(.715,.805); A[0].set_xticks([.72,.74,.76,.78,.80]); A[1].set_xlim(.63,.69); A[1].set_xticks([.64,.66,.68]); a=A[2]; rows(a,7); z,lo,hi=FD['fam_z'],FD['fam_lo'],FD['fam_hi']; a.axvline(0,color=INK,lw=.6,ls=(0,(3,2))); a.hlines(y,lo,hi,color=ON,lw=1.3); dot(a,z,y,ON,m='D',ms=4.5); a.set_xlim(-.02,.07); a.set_xlabel('Gain in AUC (95% CI)')
    A[0].set_yticks(y,L); A[0].set_ylim(6.5,-.5); f.tight_layout(w_pad=1.2,rect=(0,.07,1,.95)); h,l=A[0].get_legend_handles_labels(); f.legend(h,l,ncol=2,loc='lower left',bbox_to_anchor=(.33,.005),handlelength=1)
    letter(f,A[0],'(a)'); 
    for a,s,t in zip(A,('(a)','(b)','(c)'),('All speakers','Matched pairs','Weighted AUC')):
        if s=='(a)': a.annotate(t,(0,1),(0,7),xycoords='axes fraction',textcoords='offset points',fontsize=7.5)
        else: letter(f,a,s,t,a.get_position().x0,18)
    save(f,'Figure_7')
def matching():
    dp,du=PI.pred_full.values,PI.pred_no_age_weighting.values; d=np.load('work/match_d.npy'); f,A=plt.subplots(1,3,figsize=(6.5,2.35),gridspec_kw=dict(width_ratios=[1.1,1,1])); a=A[0]
    a.hist(d,np.arange(.008,.0441,.003),color=ON,ec='white',lw=.8); a.axvline(0,color=INK,lw=.6,ls=(0,(3,2))); a.text(-.0005,48,'no gain',rotation=90,ha='right',va='top',fontsize=6.8,color=MUTE); a.set_xlim(-.005,.046); a.set_ylim(0,52); a.set_xticks([0,.02,.04]); a.set_xlabel('Gain in AUC, matched pairs'); a.set_ylabel('Pairings (of 200)'); ygrid(a)
    ed=[(18,40,'18-39'),(40,60,'40-59'),(60,120,'60+')]
    for a,c,l in((A[1],0,'False alarms (%)'),(A[2],1,'Sensitivity (%)')):
        n=[int(((yd==c)&(aged>=lo)&(aged<hi)).sum()) for lo,hi,_ in ed]
        for q,lab,col,dx,h in((du,'Not balanced',OFF,-.09,True),(dp,'Balanced',ON,.09,False)):
            V=np.array([wilson(q[(yd==c)&(aged>=lo)&(aged<hi)].sum(),m) for (lo,hi,_),m in zip(ed,n)]); x=np.arange(3)+dx; print(l,lab,V[:,0].round(1),n); a.errorbar(x,V[:,0],yerr=[V[:,0]-V[:,1],V[:,2]-V[:,0]],color=col,marker='s' if h else 'o',ms=5,mfc='white' if h else col,mew=1.1,lw=1.3,elinewidth=.9,label=lab)
        a.set_xticks(range(3),[f'{e[2]}\nn = {m}' for e,m in zip(ed,n)]); a.set_xlim(-.4,2.4); a.set_ylim(0,100); a.set_ylabel(l); a.set_xlabel('Age (years)'); ygrid(a)
    A[1].legend(loc='upper left',bbox_to_anchor=(.02,1)); f.tight_layout(w_pad=1.2,rect=(0,0,1,.95)); letter(f,A[0],'(a)'); letter(f,A[1],'(b)','Healthy speakers'); letter(f,A[2],'(c)','Patients'); save(f,'Figure_9')
def roc():
    f,A=plt.subplots(1,2,figsize=(6.5,3.35)); S=(('LogReg','Logistic regression',SPEC,'-',1),('SVM-RBF','SVM (RBF)',PERT,'-',1),('RandomForest','Random forest',DISORDER,'-',1),('GradientBoosting','Gradient boosting',NOISE,'-',1),('classical_twin','Classical twin',OFF,(0,(3,1.5)),1.2),('full','AURA-MoE',ON,'-',2))
    for a,y,P in((A[0],yd,PI),(A[1],ye,PE)):
        a.plot([0,1],[0,1],color=RULE,lw=.8)
        for n,l,c,ls,lw in S: x,z,_=roc_curve(y,P['p_'+n].values); a.plot(x,z,color=c,ls=ls,lw=lw,solid_joinstyle='round',label=l)
        a.set_aspect('equal'); a.set_xlim(0,1); a.set_ylim(0,1.005); a.set_xticks(np.arange(0,1.1,.2)); a.set_yticks(np.arange(0,1.1,.2)); a.set_xlabel('1 − specificity'); a.set_ylabel('Sensitivity')
        h=[Line2D([],[],color=c,ls=ls,lw=lw) for _,_,c,ls,lw in S][::-1]; V=[roc_auc_score(y,P['p_'+n].values) for n,*_ in S][::-1]; a.text(.975,.435,'AUC',ha='right',va='center',fontsize=6.8,color=MUTE)
        for i,((_,l,c,ls,lw),v) in enumerate(zip(S[::-1],V)): yy=.375-.063*i; a.plot([.40,.47],[yy,yy],color=c,ls=ls,lw=lw); a.text(.49,yy,l,va='center',fontsize=6.8,weight='bold' if i==0 else 'normal'); a.text(.975,yy,f'{v:.3f}',ha='right',va='center',fontsize=6.8,weight='bold' if i==0 else 'normal')
    f.tight_layout(w_pad=1.5,rect=(0,0,1,.96)); letter(f,A[0],'(a)','SVD, internal'); letter(f,A[1],'(b)','VOICED, external'); save(f,'Figure_10')
def ablation():
    L=['No quantum expert','Classical twin','Quantum expert always on','Equal expert weights','Perturbation expert only','Noise expert only','Spectral expert only','Quantum expert only','No age-sex balancing']; f,A=plt.subplots(1,2,figsize=(6.5,2.9),sharey=True)
    for a,k in((A[0],'internal'),(A[1],'external')):
        rows(a,9); T=FD['abl_'+k]; a.axvline(0,color=INK,lw=.6,ls=(0,(3,2)))
        for i,(m,lo,hi,p) in enumerate(T): c=ON if p<.05 else MUTE; a.plot([lo,hi],[i,i],color=c,lw=1.3); dot(a,m,i,c,not p<.05)
        a.set_xlabel('AUC of the full model minus changed model'); a.set_xlim(-.115,.115); a.set_xticks([-.1,-.05,0,.05,.1])
    A[0].set_yticks(range(9),L); A[0].set_ylim(8.5,-.5); f.tight_layout(w_pad=1.5,rect=(0,.07,1,.96)); f.legend(handles=[Line2D([],[],color=ON,marker='o',ms=5,lw=1.3,label='Significant after Holm correction'),Line2D([],[],color=MUTE,marker='o',ms=5,mfc='white',mew=1.1,lw=1.3,label='Not significant')],ncol=2,loc='lower center',bbox_to_anchor=(.6,.005))
    letter(f,A[0],'(a)'); A[0].annotate('SVD, internal',(0,1),(0,7),xycoords='axes fraction',textcoords='offset points',fontsize=7.5); letter(f,A[1],'(b)','VOICED, external',A[1].get_position().x0,18); save(f,'Figure_11')
def calibration():
    U=np.load('work/U.npz'); f,A=plt.subplots(1,3,figsize=(6.5,2.4)); a=A[0]; a.plot([0,1],[0,1],color=RULE,lw=1)
    for p,y,l,h in((fp,yd,'SVD',False),(pe,ye,'VOICED',True)):
        q=np.array_split(np.argsort(p),10 if len(y)>500 else 6); a.plot([p[i].mean() for i in q],[y[i].mean() for i in q],marker='s' if h else 'o',color=PERT if h else ON,mfc='white' if h else ON,mew=1.1,ms=4.5,lw=1.3,label=l)
    a.set_xlim(0,1); a.set_ylim(0,1.02); a.set_xticks(np.arange(0,1.1,.25),['0','0.25','0.50','0.75','1']); a.set_xlabel('Predicted probability'); a.set_ylabel('Observed share of disorders'); a.legend(loc='lower right'); a.text(.09,.035,'ideal',rotation=41,fontsize=6.8,color=MUTE)
    for a,y,p,u,e in((A[1],yd,fp,U['U'],U['H']),(A[2],ye,pe,U['Ue'],U['He'])):
        er=((p>=.5)!=y).astype(float); n=np.arange(1,len(y)+1); k=n>=.1*len(y)
        for s,l,c,ls,lw in((-abs(p-.5),'Final probability',NOISE,'-',1),(e,'Entropy only',PERT,'-',1),(u,'Routing score $U$',ON,'-',1.7)): r=100*np.cumsum(er[np.argsort(s,kind='stable')])/n; a.plot(100*n[k]/len(y),r[k],color=c,ls=ls,lw=lw,label=l)
        a.set_xlim(8,100); a.set_xticks([20,40,60,80,100]); a.set_ylim(0,50); a.set_xlabel('Voices answered (%)'); a.set_ylabel('Errors (%)'); ygrid(a)
    h,l=A[1].get_legend_handles_labels(); A[1].legend(h[::-1],l[::-1],loc='lower right'); f.tight_layout(w_pad=1.2,rect=(0,0,1,.95)); letter(f,A[0],'(a)'); letter(f,A[1],'(b)','SVD'); letter(f,A[2],'(c)','VOICED'); save(f,'Figure_12')
def referral():
    res,ex=pickle.load(open('work/e2.pkl','rb')); n=len(yd); al=.1; P=np.zeros((5,n)); Q=np.zeros((2,5,n))
    for r,te,p,q,*_ in res: P[r,te]=p; Q[0,r,te],Q[1,r,te]=q[al]
    def sh(p,q0,q1,y): s0,s1=p<=q0,1-p<=q1; return np.array([[(s0&~s1)[y==c].mean(),(s0==s1)[y==c].mean(),(s1&~s0)[y==c].mean()] for c in(0,1)]),np.array([s0[y==0].mean(),s1[y==1].mean()])
    a1=[sh(P[r],Q[0,r],Q[1,r],yd) for r in range(5)]; a2=[sh(p,*q[al],ye) for p,q,*_ in ex]; V=100*np.r_[np.mean([z[0] for z in a1],0),np.mean([z[0] for z in a2],0)]; C=100*np.r_[np.mean([z[1] for z in a1],0),np.mean([z[1] for z in a2],0)]; print('ref',V.round(1).tolist(),C.round(1))
    f,A=plt.subplots(1,2,figsize=(6.5,2.1),gridspec_kw=dict(width_ratios=[1,1.75]),sharey=True); a=A[0]; rows(a,4); a.axvline(90,color=INK,lw=.8,ls=(0,(3,2))); a.text(90,-.62,'target 90%',ha='center',va='bottom',fontsize=6.8,color=MUTE)
    for i,v in enumerate(C): c=(HEALTHY,DISORDER)[i%2]; a.plot([90,v],[i,i],color=c,lw=2); dot(a,v,i,c,ms=6.5); s=-1 if v<90 else 1; a.text(v+s*.9,i,f'{v:.1f}',ha='right' if s<0 else 'left',va='center',fontsize=7.2)
    a.set_xlim(78,96); a.set_xticks([80,85,90,95]); a.set_xlabel('True label kept (%)'); a.set_yticks(range(4),['SVD, healthy','SVD, disorder','VOICED, healthy','VOICED, disorder']); a.set_ylim(3.5,-.5)
    a=A[1]; left=np.zeros(4)
    for j,(l,c,tc) in enumerate((('Answer: healthy',HEALTHY,'white'),('Referred to a clinician',tint(OFF,.55),INK),('Answer: disorder',DISORDER,'white'))):
        a.barh(range(4),V[:,j],.62,left=left,color=c,ec='white',lw=1.2,label=l)
        for i in range(4): a.text(left[i]+V[i,j]/2,i,f'{V[i,j]:.0f}',ha='center',va='center',fontsize=7.2,color=tc,weight='bold')
        left+=V[:,j]
    a.spines['left'].set_visible(False); a.tick_params(axis='y',length=0,labelleft=False); a.set_xlim(0,100.5); a.set_xlabel('Share of voices (%)'); f.tight_layout(w_pad=1.6,rect=(0,0,1,.955)); a.legend(ncol=3,loc='lower left',bbox_to_anchor=(.065,1.035),handlelength=.9,handleheight=.8,columnspacing=1.1); letter(f,A[0],'(a)'); letter(f,a,'(b)','',a.get_position().x0); save(f,'Figure_13')
def explain():
    T=pd.read_csv(R+'table_shap.csv'); S=T.sort_values('mean_abs_shap').tail(12); s1=100*T.groupby('group').mean_abs_shap.sum()/T.mean_abs_shap.sum(); J=json.load(open('work/group_shares.json'))
    f,A=plt.subplots(1,3,figsize=(6.5,2.75),gridspec_kw=dict(width_ratios=[1.15,.95,1.25])); a=A[0]; a.barh(range(12),S.mean_abs_shap,.66,color=[GC[q] for q in S.group]); a.set_yticks(range(12),[nm(q) for q in S.feature]); a.set_ylim(-.6,11.6); a.tick_params(axis='y',length=0); a.set_xlabel('Mean |SHAP| (log-odds)'); a.set_xticks([0,.1,.2]); xgrid(a); a.legend(handles=[Rectangle((0,0),1,1,fc=GC[q],label=q.capitalize()) for q in GC],loc='lower right',handlelength=.9,handleheight=.8,bbox_to_anchor=(1.04,.0))
    a=A[1]
    for q in GC:
        v=[s1[q],J[q]]; a.plot([0,1],v,color=GC[q],marker='o',ms=5.5,lw=1.8); d=0
        for x,h,s in((0,'right',-.08),(1,'left',.08)): a.text(x+s,v[x],f'{v[x]:.0f}',ha=h,va='center',fontsize=7.5,weight='bold')
        a.text(1.42,v[1]+(5 if q=='perturbation' else -5),q.capitalize(),ha='right',va='center',fontsize=6.8)
    a.set_xlim(-.4,1.4); a.set_ylim(0,70); a.set_xticks([0,1],['Features\nadded up','Groups taken\njointly']); a.set_ylabel('Share of total |SHAP| (%)'); ygrid(a)
    a=A[2]; r=pickle.load(open('work/del.pkl','rb')); x=range(36)
    for (i,j),c,ls,l in(((1,1),OFF,(0,(3,1.5)),'Random, conditional'),((0,1),OFF,'-','Random, median'),((1,0),ON,(0,(3,1.5)),'SHAP order, conditional'),((0,0),ON,'-','SHAP order, median')): a.plot(x,r[i][j],color=c,ls=ls,lw=1.6,label=l)
    a.set_xlim(0,35); a.set_xticks([0,10,20,30]); a.set_ylim(0,1.18); a.set_yticks(np.arange(0,1.1,.2)); a.set_xlabel('Features replaced'); a.set_ylabel('Mean disorder probability'); ygrid(a); a.legend(loc='upper right',labelspacing=.22,fontsize=6.6,handlelength=2)
    f.tight_layout(w_pad=1,rect=(0,0,1,.96)); letter(f,A[0],'(a)'); letter(f,A[1],'(b)'); letter(f,A[2],'(c)'); save(f,'Figure_14')
def features():
    T=pd.read_csv(R+'table_feature_statistics.csv'); T=T[T.feature.isin(FEATS)]; S=T.reindex(T.train_cliffs_delta.abs().sort_values(ascending=False).index[:14]); f,A=plt.subplots(1,2,figsize=(6.5,3.2),gridspec_kw=dict(width_ratios=[1,1])); a=A[0]; rows(a,14); a.axvline(0,color=INK,lw=.6)
    for i,(u,v,q) in enumerate(zip(S.train_cliffs_delta,S.external_cliffs_delta,S.feature)): c=GC[grp[q]]; a.plot([u,v],[i,i],color=tint(c,.45),lw=2,zorder=1); dot(a,v,i,c,True); dot(a,u,i,c)
    a.set_yticks(range(14),[nm(q) for q in S.feature]); a.set_ylim(13.5,-.5); a.set_xlim(-.45,.45); a.set_xlabel("Cliff's delta"); a.legend(handles=[Line2D([],[],marker='o',ls='',ms=5,mfc=MUTE,mec=MUTE,label='SVD'),Line2D([],[],marker='o',ls='',ms=5,mfc='white',mec=MUTE,mew=1.1,label='VOICED')],loc='center left',bbox_to_anchor=(.08,.5),handlelength=1)
    a=A[1]; a.axhline(0,color=RULE,lw=.7); a.axvline(0,color=RULE,lw=.7); a.plot([-.45,.45],[-.45,.45],color=MUTE,lw=.7,ls=(0,(3,2)))
    for g,m in(('perturbation','o'),('noise','^'),('spectral','s')): k=T.feature.map(grp)==g; a.plot(T.train_cliffs_delta[k],T.external_cliffs_delta[k],m,mfc=GC[g],mec='white',mew=.6,ms=6,label=g.capitalize())
    a.set_xlim(-.45,.45); a.set_ylim(-.45,.45); a.set_xticks([-.4,-.2,0,.2,.4]); a.set_yticks([-.4,-.2,0,.2,.4]); a.set_xlabel("Cliff's delta in SVD"); a.set_ylabel("Cliff's delta in VOICED"); a.legend(loc='upper left',bbox_to_anchor=(.02,.99),handlelength=1); f.tight_layout(w_pad=1.5,rect=(0,0,1,.96)); letter(f,A[0],'(a)'); letter(f,A[1],'(b)'); save(f,'Figure_A1')
def parts():
    """age-sex part and voice part of the AUC (split_main.py, all_recordings_summary.py)"""
    from matplotlib.patches import Patch
    M=['AURA','LR','SVM','RF','GB','hubert','wav2vec2']; L=['AURA-MoE','Logistic regression','SVM (RBF)','Random forest','Gradient boosting','HuBERT (frozen)','wav2vec 2.0 (frozen)']; AGE='#D9A441'
    T=pd.read_csv('work/res/table_split_main.csv').set_index(['cohort','model']); Q=pd.read_csv('work/res/table_all_recordings.csv'); Q=Q[Q.input=='all'].set_index(['training','model'])
    V=[('SVD, one /a/',lambda m,b:(T.loc[('SVD',m),b+'_demographic'],T.loc[('SVD',m),b+'_voice'])),('SVD, all recordings',lambda m,b:tuple(Q.loc[('none' if b=='unb' else 'overlap',m),['demographic','voice']])),('VOICED, one /a/',lambda m,b:(T.loc[('VOICED',m),b+'_demographic'],T.loc[('VOICED',m),b+'_voice']))]
    f,A=plt.subplots(1,3,figsize=(6.5,3.15),sharey=True)
    for a,(t,v) in zip(A,V):
        for i,m in enumerate(M):
            for b,d,k in (('unb',-.19,.5),('bal',.19,1)): x,z=v(m,b); a.barh(i+d,x,.32,left=.5,color=tint(AGE,k),lw=0); a.barh(i+d,z,.32,left=.5+x,color=tint(ON,k),lw=0); a.text(.5+x+z+.006,i+d,f'{.5+x+z:.3f}',va='center',fontsize=6.3,color=MUTE)
        a.set_xlim(.5,.95); a.set_xticks([.5,.6,.7,.8,.9]); a.set_xlabel('AUC'); a.spines['left'].set_visible(False); a.tick_params(axis='y',length=0); xgrid(a); a.axvline(.5,color=INK,lw=.6)
    A[0].set_yticks(range(7),L); A[0].set_ylim(6.55,-.55); f.tight_layout(w_pad=1.1,rect=(0,.1,1,.95))
    f.legend([Patch(fc=tint(AGE,.5)),Patch(fc=tint(ON,.5)),Patch(fc=AGE),Patch(fc=ON)],['Age-sex part, not balanced','Voice part, not balanced','Age-sex part, balanced','Voice part, balanced'],ncol=4,loc='lower center',bbox_to_anchor=(.5,.01),handlelength=.9,handleheight=.8,columnspacing=1.3)
    letter(f,A[0],'(a)'); A[0].annotate(V[0][0],(0,1),(0,7),xycoords='axes fraction',textcoords='offset points',fontsize=7.5)
    for a,s,(t,_) in zip(A[1:],('(b)','(c)'),V[1:]): letter(f,a,s,t,a.get_position().x0,18)
    save(f,'Figure_8')
if __name__=='__main__':
    F=dict(ages=ages,shortcut=shortcut,families=families,parts=parts,matching=matching,roc=roc,ablation=ablation,calibration=calibration,referral=referral,explain=explain,features=features)
    for q in sys.argv[1:] or F: F[q]()
