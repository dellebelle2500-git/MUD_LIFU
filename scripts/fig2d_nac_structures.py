"""Fig. 2d (2026-12-05): NAc coupling with the other 23 structures, left and right ROIs merged (net44.Bn/Bp).
Lines join the NAc to the structures whose coupling differs between patients and controls (Mann-Whitney U, Benjamini-Hochberg across
23 structures, q < 0.05). The test and the Hedges' g (patients - controls) are those of Supplementary Table 2 and of Supplementary Fig. 3d
(results/NAc_coupling_23_structures.csv, written by sfig3_panels.py). Line width and opacity follow |g|.
This panel replaces the ROI-pair version (fig2d_nac_pairs.py, 16 NAc pairs at q < 0.05 across 946 pairs; in the git history);
the ROI pairs are drawn in Supplementary Fig. 3e.
Output: figs/Fig2d_circos_nac_v4, 110 x 99 mm, the size of the panel slot in Fig. 2 (no crop afterwards)."""
import numpy as np, pandas as pd
from net44 import *
import matplotlib.pyplot as plt, matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from helpers.fig_style import apply_base_style, net_color, NETWORK_ORDER, short
apply_base_style(); MM=1/25.4
F_LAB,F_NET,F_LEG=6.5,6.2,6.0
kN=keys.index('NAc'); rows=[]
for j,k in enumerate(keys):
    if j==kN: continue
    c,p=Bn[:,kN,j],Bp[:,kN,j]; rows.append(dict(key=k,g=hedges(p,c),p=mannwhitneyu(p,c,alternative='two-sided').pvalue))
T=pd.DataFrame(rows).set_index('key'); T['q']=multipletests(T.p,method='fdr_bh')[1]; sig=T[T.q<0.05].sort_values('g')
print(sig.round(3).to_string())
LAB={'NAc':'NAc','FOrb':'FOrb','IFG oper':'IFGop','IFG tri':'IFGtri','Brain-Stem':'BStem','aPaHC':'aPaHC','pPaHC':'pPaHC','Hippocampus':'Hipp','Amygdala':'Amyg','Thalamus':'Thal','Caudate':'Caud','Putamen':'Put','Pallidum':'Pall'}
lab=lambda k:LAB.get(k,k.split('.')[-1].replace('AInsula','AIns'))
CATS=NETWORK_ORDER; order=sorted(keys,key=lambda k:(CATS.index(kcat[k]),k)); N=len(order); pos={k:i for i,k in enumerate(order)}; R0=10.0
ang=np.array([np.pi/2-i*2*np.pi/N for i in range(N)]); X,Y=R0*np.cos(ang),R0*np.sin(ang)
W,H=110.0,99.0; LEG=6.0; S=3.02; CY=(H-LEG)/2+0.4      # S = mm per data unit (node circle radius 30.2 mm); legend strip of 6 mm at the bottom
fig=plt.figure(figsize=(W*MM,H*MM)); ax=fig.add_axes([0,LEG/H,1,(H-LEG)/H]); ax.axis('off'); i=pos['NAc']
for k,r in sig.iterrows():
    j=pos[k]; col='#C0504D' if r.g>0 else '#4A7EBB'; lw=0.35+min(abs(r.g),2.0)*0.75; al=0.30+min(abs(r.g),2.0)*0.25
    v=np.array([[X[i],Y[i]],[0,0],[X[j],Y[j]]]); tt=np.linspace(0,1,40)[:,None]; cv=(1-tt)**2*v[0]+2*(1-tt)*tt*v[1]*0.35+tt**2*v[2]
    ax.plot(cv[:,0],cv[:,1],color=col,lw=lw,alpha=al,zorder=2,solid_capstyle='round')
for k in order:
    j=pos[k]; on=(k in sig.index) or k=='NAc'; isn=k=='NAc'; c=net_color(kcat[k]) if on else '#C4C4C4'
    relay=on and kcat[k]=='Relay'     # the thalamus colour is a grey: darker node and label so that it does not read as a structure without a line
    ax.scatter(X[j],Y[j],s=30 if isn else (15 if on else 5),color='#A39A95' if relay else c,zorder=10,edgecolors='white',linewidths=0.5)
    a=np.degrees(ang[j])%360; ha,rot=('right',a-180) if 90<a<270 else ('left',a)
    ax.text(X[j]*1.07,Y[j]*1.07,lab(k),fontsize=F_LAB,ha=ha,va='center',rotation=rot,rotation_mode='anchor',color=('#8F8681' if relay else c) if on else '#C2C2C2',zorder=11,fontweight='bold' if isn else 'normal')
start=0; RING=1.40
for cat in CATS:
    n=sum(kcat[k]==cat for k in order)
    if n==0: continue
    th1=np.degrees(ang[start])+(360/N)/2; th2=np.degrees(ang[start+n-1])-(360/N)/2
    if th2>th1: th1,th2=th2,th1
    ax.add_patch(mpatches.Wedge((0,0),R0*RING,th2+0.6,th1-0.6,width=0.32,color=net_color(cat),alpha=0.6,zorder=1,lw=0))
    mid=np.radians((th1+th2)/2); rr=R0*(RING+0.06); cx_=np.cos(mid); ha_='left' if cx_>0.25 else ('right' if cx_<-0.25 else 'center')
    ax.text(rr*np.cos(mid),rr*np.sin(mid),short(cat),ha=ha_,va='center',fontsize=F_NET,fontweight='bold',color=net_color(cat)); start+=n
CX=W/2+2.0      # centre 2 mm right of the middle: the long network names (Accumbens, Lentiform) sit on the left
ax.set_xlim(-CX/S,(W-CX)/S); ax.set_ylim(-CY/S,(H-LEG-CY)/S)
fig.legend(handles=[Line2D([0],[0],color='#4A7EBB',lw=1.4,label=f'patients < controls ({len(sig)} structures)')],loc='lower center',bbox_to_anchor=(0.5,0.2/H),ncol=1,fontsize=F_LEG,frameon=False,handlelength=1.6,borderaxespad=0.0)
fig.savefig('figs/Fig2d_circos_nac_v4.png',dpi=300,facecolor='white'); fig.savefig('figs/Fig2d_circos_nac_v4.pdf',dpi=600); print('saved Fig2d_circos_nac_v4; lines to',[lab(k) for k in sig.index])
