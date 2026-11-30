"""Supplementary Fig. 2: cue-reactivity fMRI task. Drawn directly (vector), individual panels at final size (PNG 300 dpi + PDF).
    a  session: craving VAS before the scan -> 10 alternating blocks (5 methamphetamine, 5 neutral; 8 trials = 65.6 s each; jittered fixation 8-12 s) -> craving VAS after the scan
    b  one block (8 trials, 65.6 s) and one trial: image 3.0 s -> blank 0.2 s -> craving rating 5.0 s (1-4 button press); drawn in the style of panel a
Timing and design from paradigm.pptx (J. Seo, 2025-02-13), sequence.xlsx (four sequences, fixation jitter) and the E-Prime logs
(first block at 2.0 s; trial onsets every 8.2 s; inter-block fixation 7.9-11.9 s; sequences 1 and 3 start with a methamphetamine block,
2 and 4 with a neutral block; each patient saw a different sequence at each session; 40 methamphetamine and 40 neutral images per session).
"""
import sys, numpy as np, matplotlib
matplotlib.use('Agg'); from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon, Circle, FancyArrowPatch, Ellipse
from matplotlib.path import Path
import matplotlib.patches as mpatches
from helpers.fig_style import apply_base_style, FONT
apply_base_style()
MM=1/25.4; C_METH='#B2182B'; C_METH_L='#F4C7C3'; C_NEU='#7F8C8D'; C_NEU_L='#DADFE1'; INK='#222222'; SUB='#555555'
def canvas(w,h):
    fig=plt.figure(figsize=(w*MM,h*MM)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,w); ax.set_ylim(0,h); ax.set_aspect('equal'); ax.axis('off'); return fig,ax
def save(fig,name): fig.savefig(f'figs/{name}.png',dpi=300,facecolor='white'); fig.savefig(f'figs/{name}.pdf'); plt.close(fig); print('saved',name)
def brace(ax,x0,x1,y,h=1.0,up=True,lw=0.6,color=INK):
    s=1 if up else -1; ax.plot([x0,x0,x1,x1],[y,y+s*h,y+s*h,y],color=color,lw=lw,solid_capstyle='butt')
def rot(pts,ang,cx,cy):
    a=np.radians(ang); R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]); return (np.asarray(pts)@R.T)+[cx,cy]
# ---------------------------------------------------------------- icons (generic, drawn)
def icon_meth(ax,x,y,w,h,z=5):
    """picture area (x,y lower-left, w x h): syringe with crystals on a table surface"""
    ax.add_patch(Rectangle((x,y),w,h,facecolor='#3B3F45',edgecolor='none',zorder=z))
    ax.add_patch(Rectangle((x,y),w,h*0.38,facecolor='#5A5F66',edgecolor='none',zorder=z+0.1))             # table
    s=min(w,h); cx,cy=x+w*0.52,y+h*0.55
    barrel=rot([[-0.30*s,-0.055*s],[0.18*s,-0.055*s],[0.18*s,0.055*s],[-0.30*s,0.055*s]],22,cx,cy)
    liquid=rot([[-0.05*s,-0.045*s],[0.17*s,-0.045*s],[0.17*s,0.045*s],[-0.05*s,0.045*s]],22,cx,cy)
    plunger=rot([[-0.42*s,-0.012*s],[-0.30*s,-0.012*s],[-0.30*s,0.012*s],[-0.42*s,0.012*s]],22,cx,cy)
    thumb=rot([[-0.45*s,-0.06*s],[-0.42*s,-0.06*s],[-0.42*s,0.06*s],[-0.45*s,0.06*s]],22,cx,cy)
    hub=rot([[0.18*s,-0.03*s],[0.23*s,-0.018*s],[0.23*s,0.018*s],[0.18*s,0.03*s]],22,cx,cy)
    needle=rot([[0.23*s,0],[0.46*s,0]],22,cx,cy)
    for poly,fc in [(plunger,'#C9CED3'),(thumb,'#C9CED3'),(barrel,'#E9EEF2'),(liquid,'#AFC9DA'),(hub,'#9AA3AA')]:
        ax.add_patch(Polygon(poly,closed=True,facecolor=fc,edgecolor='#20242A',lw=0.25,zorder=z+1))
    ax.plot(needle[:,0],needle[:,1],color='#D7DCE0',lw=0.5,zorder=z+1,solid_capstyle='round')
    for k in range(4):                                                                                   # graduation ticks
        t=rot([[-0.20*s+k*0.08*s,0.055*s],[-0.20*s+k*0.08*s,0.025*s]],22,cx,cy); ax.plot(t[:,0],t[:,1],color='#20242A',lw=0.25,zorder=z+2)
    rng=np.random.default_rng(3)
    for k in range(7):                                                                                   # crystals
        px,py=x+w*(0.18+0.09*k+rng.uniform(-0.02,0.02)),y+h*(0.16+rng.uniform(-0.04,0.07)); r=s*rng.uniform(0.035,0.06)
        ang=rng.uniform(0,np.pi,1)[0]; n=rng.integers(4,7); th=np.sort(rng.uniform(0,2*np.pi,n))+ang
        pts=np.c_[px+r*np.cos(th)*rng.uniform(0.6,1.0,n),py+r*np.sin(th)*rng.uniform(0.6,1.0,n)]
        ax.add_patch(Polygon(pts,closed=True,facecolor='#EEF4F8',edgecolor='#9FB3C2',lw=0.2,zorder=z+1))
def icon_neutral(ax,x,y,w,h,z=5):
    ax.add_patch(Rectangle((x,y+h*0.42),w,h*0.58,facecolor='#BFD9EA',edgecolor='none',zorder=z))          # sky
    ax.add_patch(Circle((x+w*0.80,y+h*0.80),min(w,h)*0.08,facecolor='#F6E7A8',edgecolor='none',zorder=z+0.1))
    ax.add_patch(Polygon([[x,y+h*0.42],[x+w*0.30,y+h*0.82],[x+w*0.55,y+h*0.50],[x+w*0.72,y+h*0.70],[x+w,y+h*0.45],[x+w,y+h*0.42]],facecolor='#8DA3B5',edgecolor='none',zorder=z+0.2))
    ax.add_patch(Polygon([[x+w*0.22,y+h*0.72],[x+w*0.30,y+h*0.82],[x+w*0.38,y+h*0.72]],facecolor='#F2F5F7',edgecolor='none',zorder=z+0.3))   # snow cap
    ax.add_patch(Rectangle((x,y+h*0.30),w,h*0.12,facecolor='#6E9A6B',edgecolor='none',zorder=z+0.2))     # tree line
    for k in range(9):
        tx=x+w*(0.04+0.115*k); ax.add_patch(Polygon([[tx-w*0.04,y+h*0.40],[tx,y+h*0.55],[tx+w*0.04,y+h*0.40]],facecolor='#4F7A50',edgecolor='none',zorder=z+0.3))
    ax.add_patch(Rectangle((x,y),w,h*0.30,facecolor='#7FAACB',edgecolor='none',zorder=z+0.2))            # lake
    for k in range(3): ax.plot([x+w*(0.15+0.25*k),x+w*(0.30+0.25*k)],[y+h*(0.10+0.06*k)]*2,color='#D6E6F2',lw=0.4,zorder=z+0.3)
def screen(ax,x,y,w,h,z=3):
    """monitor: black screen with a thin grey bezel"""
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.6',facecolor='#0E0E0E',edgecolor='#9A9A9A',lw=0.5,zorder=z))
# ================================================================ a: session and block structure (180 x 30 mm)
W,H=180,30; fig,ax=canvas(W,H)
def vasbox(x,y,w,h,txt):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.0',facecolor='#F3F3F3',edgecolor='#9A9A9A',lw=0.5))
    ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=FONT['annotation'],color=INK,linespacing=1.2)
yb,hb=11.5,6.0; vasbox(2,yb-1.0,20,hb+2.0,'Craving VAS\n(0-10)'); vasbox(W-22,yb-1.0,20,hb+2.0,'Craving VAS\n(0-10)')
x0,x1=29,W-29; FIX=[11.3,8.3,10.8,11.2,10.2,9.1,9.0,11.3,8.9]   # sequence 1, from the log
tot=2.0+10*65.6+sum(FIX)+10.0; sc=(x1-x0)/tot; x=x0+2.0*sc
ax.add_patch(FancyArrowPatch((22.6,yb+hb/2),(x0-0.6,yb+hb/2),arrowstyle='-|>',mutation_scale=5,lw=0.6,color='#777'))
ax.add_patch(FancyArrowPatch((x1+0.6,yb+hb/2),(W-22.6,yb+hb/2),arrowstyle='-|>',mutation_scale=5,lw=0.6,color='#777'))
ax.plot([x0,x1],[yb+hb/2]*2,color='#BBBBBB',lw=0.6,zorder=0)
blocks=[]
for b in range(10):
    meth=(b%2==0); w=65.6*sc
    ax.add_patch(Rectangle((x,yb),w,hb,facecolor=C_METH_L if meth else C_NEU_L,edgecolor=C_METH if meth else C_NEU,lw=0.6,zorder=2))
    ax.text(x+w/2,yb+hb/2,'Meth' if meth else 'Neutral',ha='center',va='center',fontsize=FONT['micro'],color=C_METH if meth else '#4A5456',zorder=3)
    blocks.append((x,x+w)); x+=w
    if b<9:
        f=FIX[b]*sc; ax.text(x+f/2,yb+hb/2,'+',ha='center',va='center',fontsize=FONT['micro'],color=INK,zorder=3); x+=f
ax.text((x0+x1)/2,yb+hb+5.2,'Cue-reactivity fMRI: 10 alternating blocks (5 methamphetamine, 5 neutral)',ha='center',va='bottom',fontsize=FONT['annotation'],color=INK,fontweight='bold')
bx0,bx1=blocks[0]; brace(ax,bx0,bx1,yb+hb+0.6,h=0.9,up=True); ax.text((bx0+bx1)/2,yb+hb+1.8,'8 trials, 65.6 s',ha='center',va='bottom',fontsize=FONT['micro'],color=SUB)
fx0,fx1=blocks[0][1],blocks[1][0]; brace(ax,fx0,fx1,yb-0.6,h=0.9,up=False)
ax.text((fx0+fx1)/2,yb-1.8,'fixation 8-12 s',ha='center',va='top',fontsize=FONT['micro'],color=SUB)
ax.text(2+10,yb-2.2,'before scan',ha='center',va='top',fontsize=FONT['micro'],color=SUB); ax.text(W-12,yb-2.2,'after scan',ha='center',va='top',fontsize=FONT['micro'],color=SUB)
ax.text((x0+x1)/2,1.2,'Four block sequences (two starting with a methamphetamine block, two with a neutral block); each patient saw a different sequence at each session.',
        ha='center',va='bottom',fontsize=FONT['micro'],color=SUB)
save(fig,'SFig2a_session')
# ================================================================ b: block and trial (180 x 34 mm), same visual language as panel a
W,H=180,34; fig,ax=canvas(W,H)
x0,x1=29,W-29; L=x1-x0
yk,hk=21.5,5.5          # block row
yt,ht=8.0,6.0           # trial row
fi,fb,fr=3.0/8.2,0.2/8.2,5.0/8.2
# one methamphetamine block = 8 trials; each cell drawn as a miniature trial
cw=L/8
for k in range(8):
    cx=x0+k*cw
    ax.add_patch(Rectangle((cx,yk),cw*fi,hk,facecolor=C_METH_L,edgecolor='none',zorder=2))
    ax.add_patch(Rectangle((cx+cw*(fi+fb),yk),cw*fr,hk,facecolor='#F3F3F3',edgecolor='none',zorder=2))
    if k: ax.plot([cx,cx],[yk,yk+hk],color=C_METH,lw=0.4,zorder=3)
ax.add_patch(Rectangle((x0,yk),L,hk,facecolor='none',edgecolor=C_METH,lw=0.6,zorder=4))
ax.add_patch(Rectangle((x0,yk),cw,hk,facecolor='none',edgecolor=INK,lw=0.9,zorder=5))     # trial 1, expanded below
brace(ax,x0,x1,yk+hk+0.6,h=0.9,up=True); ax.text((x0+x1)/2,yk+hk+1.8,'8 trials of the same cue type (methamphetamine block shown), 65.6 s',ha='center',va='bottom',fontsize=FONT['micro'],color=SUB)
# zoom from trial 1 to the full trial
ax.add_patch(Polygon([[x0,yk],[x0+cw,yk],[x1,yt+ht],[x0,yt+ht]],closed=True,facecolor='#EDEDED',edgecolor='none',zorder=0))
# one trial
xi=x0; wi=L*fi; wb=L*fb; wr=L*fr
ax.add_patch(Rectangle((xi,yt),wi,ht,facecolor=C_METH_L,edgecolor=C_METH,lw=0.6,zorder=2))
ax.text(xi+wi/2,yt+ht/2,'Cue image, 3.0 s',ha='center',va='center',fontsize=FONT['micro'],color=C_METH,zorder=3)
ax.add_patch(Rectangle((xi+wi,yt),wb,ht,facecolor='white',edgecolor='#9A9A9A',lw=0.6,zorder=2))
ax.add_patch(Rectangle((xi+wi+wb,yt),wr,ht,facecolor='#F3F3F3',edgecolor='#9A9A9A',lw=0.6,zorder=2))
ax.text(xi+wi+wb+wr/2,yt+ht/2,'Craving rating, 5.0 s (button 1-4)',ha='center',va='center',fontsize=FONT['micro'],color=INK,zorder=3)
bx=xi+wi+wb/2; ax.plot([bx,bx],[yt-0.4,yt-1.6],color='#777',lw=0.5); ax.text(bx,yt-1.9,'blank, 0.2 s',ha='center',va='top',fontsize=FONT['micro'],color=SUB)
ax.text(xi+wi+wb+wr/2,yt-1.9,'1 none · 2 slight · 3 fairly strong · 4 very strong',ha='center',va='top',fontsize=FONT['micro'],color=SUB)
# row labels
ax.text(x0-2.5,yk+hk/2,'Block',ha='right',va='center',fontsize=FONT['annotation'],color=INK,fontweight='bold')
ax.text(x0-2.5,yt+ht/2,'Trial\n(8.2 s)',ha='right',va='center',fontsize=FONT['annotation'],color=INK,fontweight='bold',linespacing=1.15)
save(fig,'SFig2b_trial')
