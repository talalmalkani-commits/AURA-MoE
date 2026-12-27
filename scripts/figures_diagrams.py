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
    """one method figure on a grid of five equal columns: method (top), balancing (middle), audit (bottom)"""
    W,H=6.5,4.9; f,a=canvas(W,H); cw,gap=.98,.4; X=[(cw+gap)*i for i in range(5)]; C=[x+cw/2 for x in X]
    ax=lambda x,y,w,h: f.add_axes([(x+.01)/W,y/H,w/W,h/H]); S=lambda x,y,s,**k: a.text(x,y,s,**{'fontsize':7,'va':'center',**k}); T=lambda x,y,s: S(x,y,s,fontsize=8.2,weight='bold')
    def arrow(pts,c=INK,ls='-',lw=1.1):
        (x0,y0),(x1,y1)=pts[-2:]; L=np.hypot(x1-x0,y1-y0); u,v=(x1-x0)/L,(y1-y0)/L; b=(x1-.1*u,y1-.1*v); a.add_patch(Polygon([(x1,y1),(b[0]-.042*v,b[1]+.042*u),(b[0]+.042*v,b[1]-.042*u)],fc=c,ec='none',zorder=3)); q=list(pts[:-1])+[b]; a.plot(*zip(*q),color=c,lw=lw,ls=ls,solid_capstyle='butt',solid_joinstyle='miter',zorder=2)
    R4=[4.28-.54*i for i in range(4)]; ym=np.mean(R4); yt=H-.1
    for i,t in enumerate(('Recordings','Voice features','Experts','Final score','Decision')): T(X[i],yt,f'{i+1}  {t}')
    # 1 recordings: two databases, one healthy and one disordered voice each
    for k,(n,l,sd) in enumerate((('SVD','1,618 speakers',1),('VOICED','208 speakers',7))):
        S(X[0],R4[2*k]+.2,f'{n}: {l}')
        for j,(c,q) in enumerate(((HEALTHY,(.004,.02,.0)),(DISORDER,(.05,.2,.3)))): v=voice(150,5,*q,sd+j); a.plot(np.linspace(X[0],X[0]+cw,len(v)),R4[2*k]-.05-.36*j+.13*v,color=c,lw=.8)
    arrow([(X[0]+cw+.06,ym),(X[1]-.06,ym)])
    # 2 features: one square for each feature; 3 experts; 4 final score
    xf,rf=C[3],.2; G=(('perturbation',PERT,9,9),('noise',NOISE,5,5),('spectral',SPEC,21,7))
    for i,(n,c,k,m) in enumerate(G):
        y=R4[i]-.03; nr=-(-k//m); p=.1
        S(X[1],y+nr*p/2+.085,f'{k} {n}')
        for j in range(k): a.add_patch(Rectangle((X[1]+p*(j%m),y+nr*p/2-p*(j//m+1)+.008),p-.016,p-.016,fc=c,ec='none'))
        arrow([(X[1]+cw+.06,y),(C[2]-.22,y)],c); node(a,C[2],y,.16,c,f'$l_{i+1}$',tc=INK if c==NOISE else 'white',fs=9)
    y=R4[3]-.03; S(X[1],y+.135,'4 principal components')
    for j in range(4): a.add_patch(Circle((X[1]+.045+.13*j,y),.042,fc=INK,ec='none'))
    arrow([(X[1]+cw+.06,y),(C[2]-.22,y)],INK,(0,(3.5,2))); node(a,C[2],y,.16,INK,'$q$',hollow=True,fs=9)
    for i,c in enumerate((PERT,NOISE,SPEC,INK)):
        y=R4[i]-.03; L=np.hypot(xf-C[2],ym-.03-y); u,v=(xf-C[2])/L,(ym-.03-y)/L; arrow([(C[2]+.22*u,y+.22*v),(xf-(rf+.05)*u,ym-.03-(rf+.05)*v)],c,'-' if i<3 else (0,(3.5,2)))
    node(a,xf,ym-.03,rf,ON,'$f$',fs=11); S(C[3],R4[0]-.03,'weights set\nby the gate',ha='center',linespacing=1.2); S(C[3],R4[3]-.03,'uncertain\nvoices only',ha='center',linespacing=1.2)
    # 5 decision
    arrow([(xf+rf+.06,ym-.03),(X[4]+.0,ym-.03)]); xb=X[4]+.08; h=1.56; y0=ym-.03-h/2
    for lo,hi,c,l in((0,.36,HEALTHY,'healthy'),(.36,.64,OFF,'refer'),(.64,1,DISORDER,'disorder')): a.add_patch(Rectangle((xb,y0+h*lo+.012),.16,h*(hi-lo)-.024,fc=c,ec='none')); S(xb+.26,y0+h*(lo+hi)/2,l,fontsize=7.5)
    S(xb+.08,y0+h+.09,'1',ha='center'); S(xb+.08,y0-.09,'0',ha='center'); S(xb+.26,y0+h+.09,'probability')
    # balancing (real data)
    yb=1.5; bins=np.arange(15,96,5); T(X[0],2.29,'Age-sex balancing'); S(X[0]+1.2,2.29,'(training speakers only)')
    for k,(q,l) in enumerate(((np.ones(len(yd)),'before'),(W_,'after'))): b=ax(X[k],yb,cw,.62); pyramid(b,aged,yd,q,bins); b.set_ylim(-22,46); b.set_xlim(14,96); bare(b); b.spines[:].set_visible(False); b.patch.set_alpha(0); b.text(94,36,l,ha='right',va='center',fontsize=7)
    yz=yb+.62*22/68; arrow([(X[0]+cw+.06,yz),(X[1]-.06,yz)]); arrow([(X[1]+cw+.06,yz),(C[2],yz),(C[2],R4[3]-.03-.22)]); S(C[2]+.1,yz+.2,'weights for training\nall experts',linespacing=1.2)
    # audit
    yl=1.2; arrow([(xb+.08,y0-.2),(xb+.08,yl+.02)]); a.plot([0,W-.02],[yl,yl],color=INK,lw=1.1); T(X[0],yl-.15,'Shortcut audit'); w,h,ya=cw,.56,.24
    for x,l in zip(C,('age and sex alone','matched pairs','errors by age','external test','explanations')): S(x,.11,l,ha='center')
    n0=len(f.axes); b=ax(X[0],ya,w,h); q=np.linspace(15,95,200)
    for c,col in((0,HEALTHY),(1,DISORDER)): v=stats.gaussian_kde(aged[yd==c],.35)(q); b.fill_between(q,0,v,color=tint(col,.25),lw=0,zorder=1); b.plot(q,v,color=col,lw=1.2)
    b.set_ylim(0,.07); b.set_xlim(15,95)
    b=ax(X[1],ya,w,h)
    for i,v in enumerate((.42,.56,.36,.5,.62)): b.plot([i,i],[v-.15,v+.15],color=RULE,lw=1.4,zorder=1); b.plot(i,v-.15,'o',color=HEALTHY,ms=4); b.plot(i,v+.15,'o',color=DISORDER,ms=4)
    b.set_xlim(-.6,4.6); b.set_ylim(0,1)
    b=ax(X[2],ya,w,h); b.plot([0,1,2],[.25,.5,.75],color=OFF,marker='o',ms=4,mfc='white',lw=1.3); b.plot([0,1,2],[.24,.31,.38],color=ON,marker='o',ms=4,lw=1.3); b.set_xlim(-.3,2.3); b.set_ylim(0,1)
    b=ax(X[3],ya,w,h)
    for y_,p_,c in((yd,PI.p_full.values,ON),(ye,PE.p_full.values,PERT)): q1,q2,_=roc_curve(y_,p_); b.plot(q1,q2,color=c,lw=1.2)
    b.plot([0,1],[0,1],color=RULE,lw=.7); b.set_xlim(0,1); b.set_ylim(0,1.02)
    b=ax(X[4],ya,w,h); V=pd.read_csv(R+'table_shap.csv').sort_values('mean_abs_shap',ascending=False).head(6); b.barh(range(6),V.mean_abs_shap,.62,color=[GC[q] for q in V.group]); b.set_ylim(5.7,-.6)
    for b in f.axes[n0:]: bare(b)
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
    """four rows of equal height (three groups and the fourth expert) and fixed columns"""
    W,H=6.5,5.2; f,a=canvas(W,H); a.text(0,H-.14,'(a)',fontsize=9.5,weight='bold'); T=dict(ha='center',va='center',fontsize=7)
    xl,xi,xh,xo,xc,xf,xp=.05,1.2,2.0,2.8,3.85,5.3,6.17; Y=[H-.79-.76*i for i in range(4)]; hh=.5; R=.13
    G=[('Perturbation',PERT,9),('Noise',NOISE,5),('Spectral',SPEC,21)]; col=lambda y,n: [y+hh*(.5-k/(n-1)) for k in range(n)]
    def net(y,I,CI,Hd,CH,out,cl,co,r):
        for u in I:
            for q in Hd: a.plot([xi,xh],[u,q],color=cl,lw=.18,zorder=1)
        for q in Hd: a.plot([xh,xo],[q,y],color=co,lw=.5,zorder=1); node(a,xh,q,.023,CH)
        for u,c in zip(I,CI): node(a,xi,u,r,c)
    for x,s in ((xi,'features $z$'),(xh,'8 units'),(xo,'experts')): a.text(x,Y[0]+.4,s,**T)
    for i,(n,c,k) in enumerate(G):
        y=Y[i]; net(y,col(y,k),[c]*k,col(y,8),c,None,tint(c,.3),tint(c,.6),.017 if k<20 else .0125)
        a.plot([xo+R,xc-R] if i==1 else [xo+R*.8,xc-R*.75],[y,Y[1]] if i==1 else [y-(1-i)*R*.6,Y[1]+(1-i)*R*.65],color=c,lw=1.5,zorder=1,solid_capstyle='butt')
        node(a,xo,y,R,c,f'$l_{i+1}$',tc=INK if c==NOISE else 'white',fs=8); txt(a,xl,y+.07,n,weight='bold'); txt(a,xl,y-.07,f'{k} features',color=MUTE)
    for i,(x,y) in enumerate(((3.44,Y[1]+.45),(3.27,Y[1]+.1),(3.44,Y[1]-.45))): a.text(x,y,f'$g_{i+1}$',ha='center',va='center',fontsize=7.5)
    # gate: one line above the network, from the features to the weights
    yg=Y[0]+.56; path(a,[(xi,Y[0]+.49),(xi,yg),(3.44,yg),(3.44,Y[1]+.56)],c=MUTE,lw=.7); a.text((xi+3.44)/2,yg+.09,'gate: weights $g$ from all 35 features',**T)
    # fourth expert, same columns
    y=Y[3]; I=col(y,35); net(y,I,[PERT]*9+[NOISE]*5+[SPEC]*21,col(y,4),INK,None,'#D5D9DD','#9AA2AB',.0075); node(a,xo,y,R,MUTE,'$q$',hollow=True,fs=8)
    txt(a,xl,y+.07,'All groups',weight='bold'); txt(a,xl,y-.07,'35 features',color=MUTE); a.text(xh,y-.38,'4 principal components',**T); a.text(xo+.2,y-.2,'fourth expert: quantum circuit',ha='left',va='center',fontsize=7); a.text(xo+.2,y-.33,'or classical twin',ha='left',va='center',fontsize=7)
    # scores: straight lines only
    yc=Y[1]; node(a,xc,yc,R,ON,'$c$',fs=8.5); node(a,xf,yc,R,ON,'$f$',fs=8.5); [a.text(x,yc+d,s,**T) for x,w in((xc,'classical'),(xf,'final')) for d,s in((.34,w),(.22,'score'))]
    path(a,[(xc+R,yc),(xf-R-.01,yc)],lw=1); a.text((xc+xf)/2,yc+.1,'1 − $r$',ha='center',va='center',fontsize=7.5)
    a.plot([xo+R,xf],[y,y],color=INK,lw=1,ls=(0,(4,2)),zorder=1); path(a,[(xf,y),(xf,yc-R-.01)],lw=1,ls=(0,(4,2))); a.text(xf+.1,(y+yc)/2+.08,'$r$',ha='left',va='center',fontsize=7.5); a.text(xf+.1,(y+yc)/2-.08,'only if $U$ > $τ$',ha='left',va='center',fontsize=7)
    path(a,[(xf+R,yc),(xp-.1,yc)],lw=1); a.text((xf+R+xp-.1)/2,yc+.1,'Platt',ha='center',va='center',fontsize=7); a.text(xp,yc,'$p$',ha='center',va='center',fontsize=10); a.text(xp,yc-.2,'calibrated',**T); a.text(xp,yc-.32,'probability',**T)
    # weight of the fourth expert (Eq. 6), inside the loop that it controls
    b=f.add_axes([4.3/W,(Y[2]-.2)/H,.72/W,.46/H]); u=np.linspace(0,.5,60); b.plot([-.5,0],[0,0],color=ON,lw=1.4); b.plot([0,0],[0,.5],color=ON,lw=.8,ls=(0,(2,1.5))); b.plot(u,1/(1+np.exp(-8*u)),color=ON,lw=1.4); b.set_ylim(-.04,1.05); b.set_xlim(-.5,.5); b.set_yticks([0,.5,1],['0','0.5','1']); b.set_xticks([0],['$τ$']); b.set_xlabel('uncertainty $U$',labelpad=0,fontsize=7); b.set_ylabel('weight $r$',labelpad=2,fontsize=7); b.tick_params(labelsize=6.6)
    # circuit
    a.text(0,1.36,'(b)',fontsize=9.5,weight='bold'); ys=[1.08-.29*i for i in range(4)]; x0=.68
    for i,y in enumerate(ys): a.plot([x0,6.1],[y,y],color=INK,lw=.6,zorder=1); txt(a,x0-.05,y,'|0⟩',ha='right',fontfamily='DejaVu Sans',fontsize=6.5); txt(a,x0-.27,y,f'$v_{i+1}$',ha='right',fontsize=7.5)
    for m in range(2):
        xb=.74+2.66*m; a.plot([xb+.05,xb+2.5],[1.27,1.27],color=INK,lw=.6); [a.plot([q,q],[1.23,1.27],color=INK,lw=.6) for q in(xb+.05,xb+2.5)]; txt(a,xb+1.27,1.36,f'layer {m+1}',ha='center',fontsize=7.2)
        for i,y in enumerate(ys):
            for k,(l,c) in enumerate((('$R_Y$($sθ$)',ON),('$R_Y$($α$)',None),('$R_Z$($β$)',None))): a.add_patch(Rectangle((xb+.05+.5*k,y-.1),.45,.2,fc=SOFT if c else 'white',ec=INK,lw=.5,zorder=2)); a.text(xb+.275+.5*k,y-.005,l,ha='center',va='center',fontsize=6.3,zorder=3)
            xc_=xb+1.72+.23*i; j=(i+1)%4; a.plot([xc_]*2,[y,ys[j]-(.055 if j>i else -.055)],color=INK,lw=.7,zorder=2); a.add_patch(Circle((xc_,y),.026,fc=INK,ec='none',zorder=3)); a.add_patch(Circle((xc_,ys[j]),.055,fc='white',ec=INK,lw=.7,zorder=3)); a.plot([xc_-.055,xc_+.055],[ys[j]]*2,color=INK,lw=.7,zorder=4); a.plot([xc_]*2,[ys[j]-.055,ys[j]+.055],color=INK,lw=.7,zorder=4)
    for i,y in enumerate(ys): txt(a,6.14,y,f'$Z_{i+1}$',fontsize=7.5)
    txt(a,6.22,1.36,'measured',ha='center',fontsize=7.2); save(f,'Figure_4')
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
    for k,(h,t) in enumerate((('Preparation',('median fill, limits,','scaling, PCA and','age-sex weights')),('Cross-fitting',('four networks trained','on three parts score','the left-out part')),('Calibration',('Platt scaling and','decision limit from','the ensemble scores')))):
        xm=xs[k]+.45; a.text(xm,yt-.17,h,ha='center',va='center',fontsize=7.5,weight='bold'); [a.text(xm,yt-.32-.125*m,l,ha='center',va='center',fontsize=6.8) for m,l in enumerate(t)]
        if k<2: path(a,[(xs[k]+.98,yt+.3),(xs[k+1]-.08 if k==0 else xs[k+1]-.13,yt+.3)],lw=1)
    a.text(xs[0],yt-.86,'A final ensemble of four networks, trained on the whole training part,\nis frozen, calibrated with these values, and scores the test part once.',ha='left',va='center',fontsize=7)
    k=2.6/1618; yb=.3; head_(a,0,.72,'c','External test, no tuning and no refitting'); a.add_patch(Rectangle((0,yb),2.6,.19,fc=TR,ec='none')); txt(a,.07,yb+.09,'all of SVD: 1,618 German speakers'); path(a,[(2.68,yb+.095),(4.95,yb+.095)],lw=1); txt(a,3.8,yb+.19,'five final models, same steps, then frozen',ha='center',fontsize=6.8); a.add_patch(Rectangle((5.03,yb),208*k,.19,fc=TE,ec='none')); txt(a,5.03+208*k+.07,yb+.1,'VOICED: 208'); txt(a,5.03+208*k+.07,yb-.03,'Italian speakers')
    a.set_ylim(.15,H); f.set_size_inches(W,H-.15)
    save(f,'Figure_5')
if __name__=='__main__':
    F=dict(overview=overview,flow=flow_fig,model=model,protocol=protocol)
    for q in sys.argv[1:] or F: F[q]()
