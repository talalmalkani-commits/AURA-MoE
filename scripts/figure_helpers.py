import sys,pickle; sys.path.insert(0,'scripts')
from core import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Polygon
torch.set_num_threads(1)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Liberation Sans'],'mathtext.fontset':'custom','mathtext.rm':'Liberation Sans','mathtext.it':'Liberation Sans:italic','font.size':8,'axes.titlesize':8,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':2.5,'ytick.major.size':2.5,'legend.frameon':False,'lines.linewidth':1.1,'hatch.linewidth':.5})
B,O,G,K='#0072B2','#D55E00','#8c8c8c','black'
def save(f,n): f.savefig(f'work/f/{n}.png',dpi=400); plt.close(f)
def ti(a,s): a.set_title(s,loc='left')
def clean(*A):
    for a in A: a.spines[['top','right']].set_visible(False)
w=weights(yd,aged,sexd); NM={'jitter_local':'Jitter (local)','jitter_rap':'Jitter (RAP)','jitter_ppq5':'Jitter (PPQ5)','shimmer_local':'Shimmer (local)','shimmer_apq3':'Shimmer (APQ3)','shimmer_apq5':'Shimmer (APQ5)','hnr_mean':'HNR (mean)','hnr_sd':'HNR (SD)','cpps':'CPPS','amp_cv':'Amplitude variation','f0_sd_st':'F0 variation','spec_flatness':'Spectral flatness','hf_ratio':'High/low energy','tilt':'Spectral tilt','centroid':'Spectral centroid','rolloff':'Spectral roll-off','voiced_frac':'Voiced share'}
def nm(x):
    if x in NM: return NM[x]
    x=x.replace('mfcc','MFCC '); return x.replace('_sd',' (SD)')
grp={r.feature:r.group for r in pd.read_csv(R+'table_shap.csv').itertuples()}
# ---- diagrams
def box(a,x,y,wd,h,t,head=None,ls='-',fs=7.5):
    a.add_patch(Rectangle((x,y),wd,h,fc='white',ec=K,lw=.7,ls=ls))
    if head:
        a.text(x+.06,y+h-.07,head,ha='left',va='top',fontsize=fs,weight='bold'); a.text(x+.06,y+h-.26,t,ha='left',va='top',fontsize=fs,linespacing=1.3)
    else: a.text(x+wd/2,y+h/2,t,ha='center',va='center',fontsize=fs,linespacing=1.3)
def arr(a,p,q,ls='-'): a.annotate('',q,p,arrowprops=dict(arrowstyle='-|>,head_length=.35,head_width=.15',lw=.7,color=K,ls=ls,shrinkA=0,shrinkB=0))
def line(a,*p): a.plot(*zip(*p),color=K,lw=.7,solid_capstyle='butt')
def canvas(W,H): f=plt.figure(figsize=(W,H)); a=f.add_axes([0,0,1,1]); a.set_xlim(0,W); a.set_ylim(0,H); a.axis('off'); return f,a
