"""One style for all figures of the paper. Every figure is saved as PDF, EPS and SVG (vector) and as a 600 dpi PNG preview."""
import os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle, FancyBboxPatch
from matplotlib.lines import Line2D
OUT=os.environ.get('FIG_OUT','figures')
INK,MUTE,RULE,PANEL='#1A1A1A','#5F6770','#C9CED4','#F3F5F7'
HEALTHY,DISORDER='#2F6FB0','#C8553D'          # speaker groups
OFF,ON='#9AA2AB','#1F3F66'                     # not balanced, balanced (also AURA-MoE)
PERT,NOISE,SPEC='#0B8F76','#C28A1A','#7A5BA8'  # feature groups
GC={'perturbation':PERT,'noise':NOISE,'spectral':SPEC}
def tint(c,k):
    r=[int(c[i:i+2],16) for i in (1,3,5)]; return '#%02X%02X%02X'%tuple(round(255-(255-v)*k) for v in r)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','Helvetica'],'mathtext.fontset':'custom','mathtext.cal':'Liberation Sans','mathtext.rm':'Liberation Sans','mathtext.it':'Liberation Sans:italic','mathtext.bf':'Liberation Sans:bold',
 'font.size':7.5,'axes.labelsize':7.5,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':INK,'xtick.color':INK,'ytick.color':INK,
 'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.major.pad':2.5,'ytick.major.pad':2.5,'axes.labelpad':3,'axes.spines.top':False,'axes.spines.right':False,
 'legend.frameon':False,'legend.handletextpad':.5,'legend.borderaxespad':0,'legend.labelspacing':.35,'lines.linewidth':1.2,'lines.solid_capstyle':'round','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'path','svg.hashsalt':'aura','savefig.facecolor':'white'})
def save(f,name):
    for e in ('pdf','eps','svg'): f.savefig(f'{OUT}/{name}.{e}',metadata={'Date':None} if e=='svg' else None)
    import re   # plain SVG for Word: no style sheet, no external DTD, no metadata
    s=open(f'{OUT}/{name}.svg').read(); s=re.sub(r'<!DOCTYPE.*?>\s*|<metadata>.*?</metadata>\s*|<defs>\s*<style.*?</style>\s*</defs>\s*','',s,flags=re.S); s=s.replace('<g id="figure_1">','<g id="figure_1" stroke-linejoin="round" stroke-linecap="butt">',1); open(f'{OUT}/{name}.svg','w').write(s)
    f.savefig(f'{OUT}/{name}.png',dpi=600); plt.close(f); print('saved',name)
def letter(f,a,s,title='',dx=None,shift=0):
    """bold panel letter at the left edge of the panel, title above the axes"""
    from matplotlib.transforms import blended_transform_factory as bt, ScaledTranslation as ST
    up=a.transAxes+ST(0,7/72,f.dpi_scale_trans); up_t=up+ST(shift/72,0,f.dpi_scale_trans)
    if title: a.text(0,1,title,transform=up_t,ha='left',va='baseline',fontsize=7.5)
    f.canvas.draw(); bb=a.get_tightbbox(f.canvas.get_renderer()).transformed(f.transFigure.inverted()); x=bb.x0 if dx is None else dx
    a.text(x,1,s,transform=bt(f.transFigure,up),ha='left',va='baseline',fontsize=9.5,weight='bold')
def ygrid(a): a.grid(axis='y',color='#E6E9EC',lw=.5); a.set_axisbelow(True)
def xgrid(a): a.grid(axis='x',color='#E6E9EC',lw=.5); a.set_axisbelow(True)
def rows(a,n):
    """thin guide line for every row, no axis line at the side"""
    for i in range(n): a.axhline(i,color='#E3E7EA',lw=.6,zorder=0)
    a.spines['left'].set_visible(False); a.tick_params(axis='y',length=0)
# diagrams (units are inches)
def canvas(W,H):
    f=plt.figure(figsize=(W,H)); a=f.add_axes([0,0,1,1]); a.set_xlim(-.01,W-.01); a.set_ylim(0,H); a.axis('off'); return f,a
def box(a,x,y,w,h,t='',fc='white',ec=INK,fs=7,lw=.7,color=INK,r=.04,weight='normal',ls='-',z=2):
    a.add_patch(FancyBboxPatch((x+r,y+r),w-2*r,h-2*r,boxstyle=f'round,pad={r},rounding_size={r}',fc=fc,ec=ec,lw=lw,ls=ls,zorder=z))
    if t: a.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,color=color,linespacing=1.3,weight=weight,zorder=z+1)
def path(a,pts,arrow=True,c=INK,lw=.8,ls='-',z=1.5):
    """line through the points; the last piece ends in a small filled arrow head"""
    import math
    pts=[tuple(p) for p in pts]
    if arrow:
        (x0,y0),(x1,y1)=pts[-2:]; L=math.hypot(x1-x0,y1-y0); ux,uy=(x1-x0)/L,(y1-y0)/L; b=(x1-ux*.075,y1-uy*.075)
        a.add_patch(Polygon([(x1,y1),(b[0]-uy*.03,b[1]+ux*.03),(b[0]+uy*.03,b[1]-ux*.03)],fc=c,ec='none',zorder=z)); pts[-1]=b
    a.plot(*zip(*pts),color=c,lw=lw,ls=ls,solid_capstyle='butt',solid_joinstyle='round',zorder=z)
def txt(a,x,y,s,**k): k={'fontsize':7,'va':'center','ha':'left',**k}; return a.text(x,y,s,**k)
