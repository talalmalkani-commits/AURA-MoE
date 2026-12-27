"""Figures 1, 2, 4 and 5 (diagrams)."""
from figure_helpers import *
from style import *
FAM=np.load('work/figdata.npz')['fam_all']; W_=weights(yd,aged,sexd); SOFT=tint(ON,.2)
def pyramid(a,ag,y,w,bins,gap=.8):
    for c,s,col in((0,1,HEALTHY),(1,-1,DISORDER)):
        k=y==c; v,_=np.histogram(ag[k],bins,weights=100*w[k]/w[k].sum()); a.bar(bins[:-1],s*v,np.diff(bins)-gap,align='edge',color=col,lw=0)
    a.axhline(0,color=INK,lw=.6)
def head_(a,x,y,l,t): a.text(x,y,f'({l})',fontsize=9.5,weight='bold'); a.text(x+.25,y,t,fontsize=8,weight='bold')
def node(a,x,y,r,c,t='',hollow=False,fs=7.5,z=4,tc=None):
    a.add_patch(Circle((x,y),r,fc='white' if hollow else c,ec=c,lw=1,zorder=z))
    if t: a.text(x,y-.005,t,ha='center',va='center',fontsize=fs,color=tc or (INK if hollow else 'white'),zorder=z+1)
def bare(a): a.set_xticks([]); a.set_yticks([])
def voice(n,per,jit,shim,noise,seed):
    """schematic vowel: a sum of harmonics; period, level and noise vary from cycle to cycle"""
    g=np.random.default_rng(seed); k=np.arange(1,14); am=1/k**.9*(1+2.6*np.exp(-((k-5)/1.6)**2)+1.2*np.exp(-((k-9)/1.4)**2)); out=[]
    for _ in range(per): p=np.arange(int(n*(1+jit*g.normal())))/n; p=p/(p[-1]+p[1]); out.append((1+shim*g.normal())*(am[:,None]*np.sin(2*np.pi*k[:,None]*p+.9*k[:,None]**1.2)).sum(0))
    v=np.concatenate(out); v=v+noise*np.std(v)*np.convolve(g.normal(size=len(v)),np.ones(4)/2,'same'); return v/abs(v).max()
def overview():
    """one method figure: data, features, balancing, model, decision, audit"""
    W,H=6.5,5.3; f,a=canvas(W,H); ax=lambda x,y,w,h: f.add_axes([(x+.01)/W,y/H,w/W,h/H]); T=lambda x,y,s,**k: a.text(x,y,s,**{'fontsize':8.2,'weight':'bold','va':'center',**k}); S=lambda x,y,s,**k: a.text(x,y,s,**{'fontsize':6.9,'va':'center',**k})
    # recordings
    T(0,5.2,'Recordings')
    for y,n,l1,l2,sd in((4.98,'SVD','1,618 German speakers','training and internal test',1),(3.2,'VOICED','208 Italian speakers','external test only',7)):
        S(0,y,n,weight='bold',color=ON,fontsize=7.6); S(0,y-.14,l1); S(0,y-.27,l2,color=MUTE)
        for k,(c,l,q) in enumerate(((HEALTHY,'healthy',(.004,.02,.0)),(DISORDER,'disorder',(.05,.2,.3)))): v=voice(150,7,*q,sd+k); yy=y-.63-.43*k; a.plot(np.linspace(0,1.1,len(v)),yy+.15*v,color=c,lw=.7); S(1.1,yy+.2,l,ha='right',fontsize=6.5,color=c)
    # feature matrix, one block of rows for each group (real data)
    g=np.random.default_rng(3); Z=np.nan_to_num((Xd-np.nanmean(Xd,0))/np.nanstd(Xd,0)); pk=np.r_[g.choice(np.where(yd==0)[0],8,replace=False),g.choice(np.where(yd==1)[0],8,replace=False)]; u=.054; xm=1.72; yt=3.86; B_=[]; y=yt
    T(xm-.1,4.05,'35 voice features')
    for q,c in GC.items():
        ix=[FEATS.index(v) for v in GROUPS[q]] if q in GROUPS else None; cm=matplotlib.colors.LinearSegmentedColormap.from_list(q,[tint(c,.05),c]); rowsy=[]
        for r in ix:
            y-=u; rowsy.append(y+u/2)
            for j,p in enumerate(pk): a.add_patch(Rectangle((xm+u*j+(.03 if j>7 else 0),y),u,u,fc=cm(np.clip((Z[p,r]+2)/4,0,1)),ec='white',lw=.25,zorder=2))
        B_.append((c,rowsy,np.mean(rowsy))); y-=.1
    yb=y+.1; xr=xm+16*u+.03
    for x0,l,c in((xm+4*u,'healthy',HEALTHY),(xm+12*u+.03,'disorder',DISORDER)): S(x0,yb-.075,l,ha='center',fontsize=6.5,color=c)
    path(a,[(1.16,4.2),(1.36,4.2),(1.36,3.0),(xm-.07,3.0)],lw=1); path(a,[(1.16,2.42),(1.36,2.42),(1.36,2.6),(xm-.07,2.6)],lw=1,ls=(0,(4,2)))
    # balancing (real data)
    bins=np.arange(15,96,5); xb=2.0; T(xb-.38,5.2,'Age-sex balancing'); path(a,[(1.16,4.75),(xb-.1,4.75)],lw=1); S(1.52,4.83,'age, sex',ha='center',fontsize=6.6)
    for k,(q,l) in enumerate(((np.ones(len(yd)),'before'),(W_,'after'))): b=ax(xb+1.12*k,4.4,.86,.68); pyramid(b,aged,yd,q,bins); b.set_ylim(-22,53); b.set_xlim(14,96); bare(b); b.spines[:].set_visible(False); b.patch.set_alpha(0); b.text(94,40,l,ha='right',fontsize=6.8)
    path(a,[(xb+.9,4.62),(xb+1.1,4.62)],lw=1); xh,xo=3.12,3.66
    a.plot([xb+1.55,xb+1.55],[4.42,4.27],color=INK,lw=1); path(a,[(xb+1.55,4.27),(xh,4.27),(xh,3.93)],lw=1); S(xb+1.63,4.3,'training weights',fontsize=6.6)
    # experts
    xc,yc=4.42,2.98
    for i,((c,R_,ym),n) in enumerate(zip(B_,('perturbation','noise','spectral'))):
        hh=[ym+(m-3.5)*.055 for m in range(8)]
        for p in R_:
            for q in hh: a.plot([xr+.03,xh],[p,q],color=tint(c,.32),lw=.18,zorder=1)
        for q in hh: a.plot([xh,xo],[q,ym],color=tint(c,.6),lw=.5,zorder=1); node(a,xh,q,.021,c)
        node(a,xo,ym,.1,c,f'$l_{i+1}$',tc=INK if c==NOISE else 'white',fs=7); a.plot([xo+.1,xc-.13],[ym,yc],color=c,lw=1.6,zorder=1); S(xo,ym+(.17 if i<2 else -.17),n,ha='center',fontsize=6.8)
    T(3.78,4.05,'Mixture of experts'); node(a,xc,yc,.14,ON,'gate',fs=6.8); S(xc-.12,yc+.24,'classical score $c$')
    # fourth expert
    yq=1.62; xf,yf=5.12,2.62; a.plot([xm+8*u,xm+8*u],[yb-.14,yq],color=INK,lw=.8); path(a,[(xm+8*u,yq),(2.52,yq)]); [node(a,2.59+.075*i,yq,.024,INK) for i in range(4)]; S(2.6,yq-.14,'4 principal components',ha='center',fontsize=6.6); path(a,[(2.87,yq),(3.14,yq)])
    for i in range(4):
        yy=yq+.135-.09*i; a.plot([3.2,3.96],[yy,yy],color=INK,lw=.5,zorder=1)
        for x0,c in((3.27,SOFT),(3.4,'white')): a.add_patch(Rectangle((x0,yy-.032),.1,.064,fc=c,ec=INK,lw=.45,zorder=2))
        xq=3.6+.09*i; y2=yq+.135-.09*((i+1)%4); a.plot([xq,xq],[yy,y2],color=INK,lw=.5,zorder=2); a.add_patch(Circle((xq,yy),.015,fc=INK,ec='none',zorder=3)); a.add_patch(Circle((xq,y2),.026,fc='white',ec=INK,lw=.5,zorder=3)); a.plot([xq-.026,xq+.026],[y2,y2],color=INK,lw=.4,zorder=4); a.plot([xq,xq],[y2-.026,y2+.026],color=INK,lw=.4,zorder=4)
    S(3.58,yq-.25,'quantum circuit',ha='center',fontsize=6.6); path(a,[(4.0,yq),(xc-.13,yq)]); node(a,xc,yq,.13,MUTE,'$q$',hollow=True,fs=8.5); S(xc,yq-.2,'fourth expert',ha='center',fontsize=6.8)
    path(a,[(xc+.14,yc),(xf-.12,yf+.07)],lw=1); path(a,[(xc+.13,yq+.03),(xf-.09,yf-.11)],lw=1,ls=(0,(4,2))); S(4.92,1.98,'uncertain',fontsize=6.6,color=MUTE); S(4.92,1.87,'voices only',fontsize=6.6,color=MUTE); node(a,xf,yf,.13,ON,'$f$',fs=8.5)
    # decision
    xd=5.62; path(a,[(xf+.13,yf),(xd-.13,yf)],lw=1); T(xd-.18,3.3,'Decision'); b=ax(xd,2.18,.86,.88); q=np.linspace(-4,4,400); p=1/(1+np.exp(-q))
    for lo,hi,c in((0,.35,HEALTHY),(.35,.65,OFF),(.65,1,DISORDER)): k=(p>=lo-.005)&(p<=hi+.005); b.plot(q[k],p[k],color=c,lw=2.6,solid_capstyle='butt')
    b.set_xlim(-4,4); b.set_ylim(0,1.05); bare(b); b.text(-1.0,.08,'healthy',fontsize=6.6,va='center'); b.text(-.55,.5,'refer',ha='right',fontsize=6.6,va='center'); b.text(.75,.86,'disorder',ha='right',fontsize=6.6,va='center'); S(xd+.43,2.08,'calibrated probability',ha='center',fontsize=6.8)
    # validation
    xv=5.0; T(xv-.02,5.2,'Nested cross-validation')
    for i in range(5):
        for j in range(5): a.add_patch(Rectangle((xv+.2*j,4.93-.125*i),.185,.1,fc=ON if i==j else SOFT,ec='none'))
    for k,(c,l) in enumerate(((SOFT,'fit'),(ON,'test'))): a.add_patch(Rectangle((xv+1.1,4.93-.16*k),.1,.09,fc=c,ec='none')); S(xv+1.25,4.975-.16*k,l,fontsize=6.6)
    S(xv,4.29,'5 folds, 5 repeats; every step',fontsize=6.6); S(xv,4.18,'is fitted in the training folds',fontsize=6.6)
    # audit
    yl=1.13; path(a,[(xd+.43,1.98),(xd+.43,yl)],False,lw=1); T(0,yl+.16,'Shortcut audit'); a.plot([.43,xd+.43],[yl,yl],color=INK,lw=1); L=('age and sex alone','matched pairs','errors by age','seven model types','external test','explanations'); xs=[.02+1.1*i for i in range(6)]; w,h=.82,.5; ya=.28
    for x,l in zip(xs,L): path(a,[(x+w/2,yl),(x+w/2,yl-.22)],lw=1); S(x+w/2,.14,l,ha='center',fontsize=7)
    b=ax(xs[0],ya,w,h); q=np.linspace(15,95,200)
    for c,col in((0,HEALTHY),(1,DISORDER)): v=stats.gaussian_kde(aged[yd==c],.35)(q); b.fill_between(q,0,v,color=tint(col,.25),lw=0,zorder=1); b.plot(q,v,color=col,lw=1.2)
    b.set_ylim(0,.07); b.set_xlim(15,95)
    b=ax(xs[1],ya,w,h); g=np.random.default_rng(4)
    for i in range(6): v=.3+.35*g.random(); d=.1*g.normal(); b.plot([i,i],[v-.13+d*0,v+.17],color=RULE,lw=1.2,zorder=1); b.plot(i,v-.13,'o',color=HEALTHY,ms=3.6); b.plot(i,v+.17,'o',color=DISORDER,ms=3.6)
    b.set_xlim(-.6,5.6); b.set_ylim(0,1)
    b=ax(xs[2],ya,w,h); b.plot([0,1,2],[.25,.5,.72],color=OFF,marker='o',ms=3.6,mfc='white',lw=1.3); b.plot([0,1,2],[.24,.31,.36],color=ON,marker='o',ms=3.6,lw=1.3); b.set_xlim(-.3,2.3); b.set_ylim(0,1)
    b=ax(xs[3],ya,w,h)
    for i,(p0,p1) in enumerate(FAM): b.plot([p0,p1],[i,i],color=RULE,lw=1.4,zorder=1); b.plot(p0,i,'o',ms=3,mfc='white',mec=OFF); b.plot(p1,i,'o',ms=3,color=ON)
    b.set_ylim(6.7,-.7); b.set_xlim(.715,.803)
    b=ax(xs[4],ya,w,h)
    for y_,p_,c,ls in((yd,PI.p_full.values,ON,'-'),(ye,PE.p_full.values,PERT,'-')): q1,q2,_=roc_curve(y_,p_); b.plot(q1,q2,color=c,lw=1.2,ls=ls)
    b.plot([0,1],[0,1],color=RULE,lw=.7); b.set_xlim(0,1); b.set_ylim(0,1.02)
    b=ax(xs[5],ya,w,h); V=pd.read_csv(R+'table_shap.csv').sort_values('mean_abs_shap',ascending=False).head(7); b.barh(range(7),V.mean_abs_shap,.62,color=[GC[q] for q in V.group]); b.set_ylim(6.7,-.6)
    for b in f.axes[-6:]: bare(b)
    save(f,'Figure_1')
def flow():
    """band width is proportional to the number of speakers"""
    W,H=6.5,2.9; f,a=canvas(W,H); k=1.15/1853; top=2.58; X=[.0,1.35,2.7,4.05]; N=[1853,1832,1776,1618]; ex=[21,56,158]; T=['with both healthy and\ndisorder labels','without a recording at\n18 years or older','without audio (157 healthy,\n1 disorder)']
    x_end=4.75; x2=5.55; col=tint(ON,.32)
    def ribbon(x0,x1,t0,b0,t1,b1,c,z=1):
        from matplotlib.path import Path as P_; from matplotlib.patches import PathPatch
        m=(x0+x1)/2; a.add_patch(PathPatch(P_([(x0,t0),(m,t0),(m,t1),(x1,t1),(x1,b1),(m,b1),(m,b0),(x0,b0),(x0,t0)],[1,4,4,4,2,4,4,4,79]),fc=c,ec='none',zorder=z))
    for i in range(4): a.add_patch(Rectangle((X[i],top-N[i]*k),(X[i+1] if i<3 else x_end)-X[i],N[i]*k,fc=col,ec=col,lw=.3,zorder=1))
    for i in range(3):
        x=X[i+1]; b=top-N[i]*k; h=ex[i]*k; yb=.83; from matplotlib.path import Path as P_; from matplotlib.patches import PathPatch
        r=.13; bo=top-N[i]*k; t_=np.linspace(np.pi/2,0,40); cx,cy=x,bo-r   # strip of the band that bends down
        ring=[(cx+(r+h)*np.cos(q),cy+(r+h)*np.sin(q)) for q in t_]+[(cx+r+h,1.03),(cx+r,1.03)]+[(cx+r*np.cos(q),cy+r*np.sin(q)) for q in t_[::-1]]; a.add_patch(Polygon(ring,fc=OFF,ec=OFF,lw=.3,zorder=2)); r=r+h
        a.text(x+r-h/2,.92,str(ex[i]),ha='center',va='center',fontsize=8.5,weight='bold')
        for m,l in enumerate(T[i].split('\n')): a.text(x+r-h/2,.775-.125*m,l,ha='center',va='center',fontsize=6.8)
        a.text(X[i]+.08,top-.2,f'{N[i]:,}',fontsize=10,weight='bold',va='center',zorder=5)
    a.text(X[3]+.08,top-.2,'1,618',fontsize=10,weight='bold',va='center',zorder=5); a.text(.08,top-.4,'speakers',fontsize=7,va='center',zorder=5); a.text(.08,top-.54,'(2,225 sessions)',fontsize=6.8,va='center',zorder=5); a.text(X[3]+.08,top-.4,'analysed',fontsize=7,va='center',zorder=5)
    a.text(-.0,2.76,'SVD',fontsize=8.5,weight='bold'); a.text(X[1]+.16,.98,'',fontsize=7)
    def split(t,h,d,x0,x1,gap):
        m=t-h*k; e=m-d*k; g=gap; ribbon(x0,x1,t,m,t+g,m+g,HEALTHY,2); ribbon(x0,x1,m,e,m-g,e-g,DISORDER,2)
        for y0,y1,c,n,l in((t+g,m+g,HEALTHY,h,'healthy'),(m-g,e-g,DISORDER,d,'disorder')): a.add_patch(Rectangle((x1-.003,y1),.1,y0-y1,fc=c,ec='none',zorder=2)); ym=(y0+y1)/2; a.text(x1+.16,ym+.065,str(n),fontsize=9,weight='bold',va='center'); a.text(x1+.16,ym-.075,l,fontsize=7,va='center')
    split(top,641,977,x_end,x2,.08)
    # VOICED at the same scale
    t=.3; a.text(0,.42,'VOICED',fontsize=8.5,weight='bold'); h=208*k; a.add_patch(Rectangle((0,t-h),x_end,h,fc=col,ec=col,lw=.3)); a.text(.08,t-h/2-.005,'208 speakers, no exclusions',fontsize=6.8,va='center',zorder=5)
    return f,a,split,t
def flow_fig():
    f,a,split,t=flow(); k=1.15/1853; m=t-57*k; e=m-151*k; x0,x1=4.75,5.55
    for y0,y1,c,n,l,yt in((t,m,HEALTHY,57,'healthy',t+.03),(m,e,DISORDER,151,'disorder',(m+e)/2-.025)): a.add_patch(Rectangle((x0,y1),x1+.1-x0,y0-y1,fc=c,ec='none',zorder=2)); a.text(x1+.16,yt,str(n),fontsize=8,weight='bold',va='center'); a.text(x1+.4,yt,l,fontsize=7,va='center')
    save(f,'Figure_2')
def model():
    W,H=6.5,4.6; f,a=canvas(W,H); y0=1.75; a.text(0,H-.14,'(a)',fontsize=9.5,weight='bold')
    xi,xh,xo,xc=.42,1.35,2.12,3.12; G=[('Perturbation',PERT,9,2.38),('Noise',NOISE,5,1.72),('Spectral',SPEC,21,.92)]; yc=y0+1.72; O=[]
    for (n,c,k,ym) in G:
        ym+=y0; I=[ym+(i-(k-1)/2)*.047 for i in range(k)]; Hh=[ym+(i-3.5)*(.06 if k>5 else .055) for i in range(8)]
        for p in I:
            for q in Hh: a.plot([xi,xh],[p,q],color=tint(c,.3),lw=.18,zorder=1)
        for q in Hh: a.plot([xh,xo],[q,ym],color=tint(c,.6),lw=.5,zorder=1); node(a,xh,q,.022,c)
        for p in I: node(a,xi,p,.017,c)
        O.append(ym)
    for i,((n,c,k,_),ym) in enumerate(zip(G,O)):
        node(a,xo,ym,.11,c,f'$l_{i+1}$',tc=INK if c==NOISE else 'white'); a.plot([xo+.11,xc-.13],[ym,yc],color=c,lw=1.5,zorder=1); a.text((xo+xc)/2,(ym+yc)/2+(.1 if i<2 else -.13),f'$g_{i+1}$',ha='center',va='center',fontsize=7.5)
        a.text(xi-.08,ym+.055,str(k),ha='right',va='center',fontsize=7.5,weight='bold'); a.text(xo-.02,ym+(.2 if i<2 else -.2),n+' expert',ha='center',va='center',fontsize=7)
    a.text(xi,y0+.3,'features $z$',ha='center',va='center',fontsize=7); a.text(xh,y0+.62,'8 units',ha='center',va='center',fontsize=6.8,color=MUTE)
    node(a,xc,yc,.13,ON,'$c$',fs=9); a.text(xc,yc+.25,'classical score',ha='center',va='center',fontsize=7)
    # gate line
    path(a,[(xi,O[0]+.24),(xi,H-.12),((xo+xc)/2,H-.12),((xo+xc)/2,O[0]-.02)],c=MUTE,lw=.7); a.text(1.35,H-.06,'gate: weights $g$ from all 35 features',ha='center',va='center',fontsize=7)
    a.patches[-1]
    # routing weight (Eq. 6)
    b=f.add_axes([4.02/W,(y0+1.98)/H,.95/W,.62/H]); u=np.linspace(0,.5,60); b.plot([-.5,0],[0,0],color=ON,lw=1.6); b.plot([0,0],[0,.5],color=ON,lw=.8,ls=(0,(2,1.5))); b.plot(u,1/(1+np.exp(-8*u)),color=ON,lw=1.6); b.set_ylim(-.04,1.05); b.set_xlim(-.5,.5); b.set_yticks([0,.5,1],['0','0.5','1']); b.set_xticks([0],['$τ$']); b.set_xlabel('uncertainty $U$',labelpad=1); b.set_ylabel('weight $r$',labelpad=2); b.tick_params(labelsize=6.8)
    # fourth expert
    yq=y0+.13; xf=5.42; a.plot([xi,xi],[y0+.2,yq],color=INK,lw=.8,zorder=1); path(a,[(xi,yq),(xh-.12,yq)]); [node(a,xh-.06+.075*i,yq,.024,INK) for i in range(4)]; a.text(xh+.05,yq+.13,'4 principal components',ha='center',va='center',fontsize=6.8)
    path(a,[(xh+.24,yq),(xc-.13,yq)]); a.text((xh+.24+xc-.13)/2+.12,yq+.13,'',fontsize=6.8); node(a,xc,yq,.13,MUTE,'$q$',hollow=True,fs=9); a.text(xc,yq+.24,'fourth expert',ha='center',va='center',fontsize=7); a.text((xh+.24+xc-.13)/2,yq-.12,'quantum circuit or classical twin',ha='center',va='center',fontsize=6.8)
    yf=y0+1.2; path(a,[(xc+.13,yc),(xf-.14,yf+.05)],lw=1); path(a,[(xc+.13,yq),(xf-.13,yf-.07)],lw=1,ls=(0,(4,2))); a.text(3.72,yc-.03,'1 − $r$',ha='center',va='center',fontsize=7.5); a.text(4.25,y0+.78,'$r$',ha='center',va='center',fontsize=7.5); a.text(4.42,y0+.5,'only if $U$ > $τ$',ha='left',va='center',fontsize=7)
    node(a,xf,yf,.14,ON,'$f$',fs=9); a.text(xf,yf-.27,'final score',ha='center',va='center',fontsize=7); path(a,[(xf+.14,yf),(xf+.5,yf)]); a.text(xf+.31,yf+.1,'Platt',ha='center',va='center',fontsize=6.8); a.text(xf+.54,yf,'$p$',ha='left',va='center',fontsize=10); a.text(6.0,yf-.44,'calibrated probability',ha='center',va='center',fontsize=7) if False else a.text(6.48,yf-.11,'calibrated\nprobability',ha='right',va='top',fontsize=6.8,linespacing=1.15)
    # circuit
    a.text(0,1.36,'(b)',fontsize=9.5,weight='bold'); ys=[1.08-.29*i for i in range(4)]; x0=.68
    for i,y in enumerate(ys): a.plot([x0,6.1],[y,y],color=INK,lw=.6,zorder=1); txt(a,x0-.05,y,'|0⟩',ha='right',fontfamily='DejaVu Sans',fontsize=6.5); txt(a,x0-.27,y,f'$v_{i+1}$',ha='right',fontsize=7.5)
    for m in range(2):
        xb=.74+2.66*m; a.plot([xb+.05,xb+2.5],[1.27,1.27],color=INK,lw=.6); [a.plot([q,q],[1.23,1.27],color=INK,lw=.6) for q in(xb+.05,xb+2.5)]; txt(a,xb+1.27,1.36,f'layer {m+1}',ha='center',fontsize=7.2)
        for i,y in enumerate(ys):
            for k,(l,c) in enumerate((('$R_Y$($sθ$)',ON),('$R_Y$($α$)',None),('$R_Z$($β$)',None))): a.add_patch(Rectangle((xb+.05+.5*k,y-.1),.45,.2,fc=SOFT if c else 'white',ec=INK,lw=.5,zorder=2)); a.text(xb+.275+.5*k,y-.005,l,ha='center',va='center',fontsize=6.3,zorder=3)
            xc_=xb+1.75+.22*i; j=(i+1)%4; a.plot([xc_]*2,[y,ys[j]-(.055 if j>i else -.055)],color=INK,lw=.7,zorder=2); a.add_patch(Circle((xc_,y),.026,fc=INK,ec='none',zorder=3)); a.add_patch(Circle((xc_,ys[j]),.055,fc='white',ec=INK,lw=.7,zorder=3)); a.plot([xc_-.055,xc_+.055],[ys[j]]*2,color=INK,lw=.7,zorder=4); a.plot([xc_]*2,[ys[j]-.055,ys[j]+.055],color=INK,lw=.7,zorder=4)
    for i,y in enumerate(ys): txt(a,6.14,y,f'$Z_{i+1}$',fontsize=7.5)
    txt(a,6.24,1.3,'measured',ha='center',fontsize=7.2); save(f,'Figure_4')
def protocol():
    W,H=6.5,3.1; f,a=canvas(W,H); TR,TE,VA=SOFT,ON,tint(ON,.62); x0,cw,ch=.5,.36,.17; ax=lambda x,y,w,h: f.add_axes([(x+.01)/W,y/H,w/W,h/H])
    head_(a,0,H-.13,'a','Outer loop: 5 folds, 5 repeats'); y0=H-.36
    for i in range(5):
        y=y0-.24*i; txt(a,x0-.08,y-ch/2,f'fold {i+1}',ha='right')
        for j in range(5): a.add_patch(Rectangle((x0+cw*j,y-ch),cw-.02,ch,fc=TE if j==i else TR,ec='none'))
    for k,(c,l) in enumerate(((TR,'training part, 80% of speakers'),(TE,'test part, 20%, scored once'))): a.add_patch(Rectangle((x0,y0-1.42-.16*k),.12,.09,fc=c,ec='none')); txt(a,x0+.18,y0-1.375-.16*k,l,fontsize=6.8)
    bx=2.85; head_(a,bx,H-.13,'b','Inside every training part'); xs=[bx+.05,bx+1.3,bx+2.55]; yt=H-1.02
    q=np.linspace(-1,1,121); b=ax(xs[0],yt,.9,.62); b.fill_between(q,0,np.exp(-(q*2.3)**2/2),color=TR,lw=0); b.plot(q,np.exp(-(q*2.3)**2/2),color=ON,lw=1.2); b.vlines([-.72,.72],0,.55,color=INK,lw=.7,ls=(0,(2,1.5))); b.set_ylim(0,1.08); b.set_yticks([]); b.set_xticks([]); b.spines['left'].set_visible(False)
    for i in range(4):
        for j in range(4): a.add_patch(Rectangle((xs[1]+.225*j,yt+.49-.155*i),.205,.12,fc=VA if i==j else TR,ec='none'))
    b=ax(xs[2],yt,.9,.62); b.plot(q,1/(1+np.exp(-5*q)),color=ON,lw=1.4); b.axvline(.1,color=INK,lw=.7,ls=(0,(2,1.5))); b.set_ylim(0,1.05); b.set_xlim(-1,1); b.set_xticks([]); b.set_yticks([0,1]); b.tick_params(labelsize=6.6)
    for k,(h,t) in enumerate((('Preparation',('median fill, limits,','scaling, PCA and','age-sex weights')),('Four networks',('each trained on three','inner folds, scored','on the fourth')),('Calibration',('Platt scaling and','decision limit from','the left-out scores')))):
        xm=xs[k]+.45; a.text(xm,yt-.17,h,ha='center',va='center',fontsize=7.5,weight='bold'); [a.text(xm,yt-.32-.125*m,l,ha='center',va='center',fontsize=6.8) for m,l in enumerate(t)]
        if k<2: path(a,[(xs[k]+.98,yt+.3),(xs[k+1]-.08 if k==0 else xs[k+1]-.13,yt+.3)],lw=1)
    a.text(xs[0],yt-.86,'The mean of the four networks is frozen and scores the test part once.',ha='left',va='center',fontsize=7)
    k=2.6/1618; yb=.3; head_(a,0,.72,'c','External test, no tuning and no refitting'); a.add_patch(Rectangle((0,yb),2.6,.19,fc=TR,ec='none')); txt(a,.07,yb+.09,'all of SVD: 1,618 German speakers'); path(a,[(2.68,yb+.095),(4.95,yb+.095)],lw=1); txt(a,3.8,yb+.19,'five final models, same steps, then frozen',ha='center',fontsize=6.8); a.add_patch(Rectangle((5.03,yb),208*k,.19,fc=TE,ec='none')); txt(a,5.03+208*k+.07,yb+.1,'VOICED: 208'); txt(a,5.03+208*k+.07,yb-.03,'Italian speakers')
    a.set_ylim(.15,H); f.set_size_inches(W,H-.15)
    save(f,'Figure_5')
if __name__=='__main__':
    F=dict(overview=overview,flow=flow_fig,model=model,protocol=protocol)
    for q in sys.argv[1:] or F: F[q]()
