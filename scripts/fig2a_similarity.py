"""Fig 2 v5 (SL 2026-11-23), panels a and d, rendered at print size.
  Fig2a_heatmaps_v5   50 x 105 mm  profile-similarity matrices of the 44 ROIs (Pearson r between rows of the group-mean matrix), controls above patients,
                                   each ordered by its own Ward tree; k = 3 clusters outlined (solid = the NAc's cluster); NAc and putamen rows marked.
  Fig2d_strength_v5   68 x 105 mm  connection strength (mean positive connectivity with the other 23 structures; left and right merged for every
                                   bilateral structure): Hedges' g, patients - controls, all 24 structures ranked. Filled: q < 0.05 (BH across 24)."""
import numpy as np, pandas as pd
from net44 import *
import matplotlib.pyplot as plt, matplotlib.patches as mpatches
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from helpers.fig_style import apply_base_style, FONT, net_color
apply_base_style(); MM=1/25.4
def save(fig,name): fig.savefig(f'figs/{name}.png',dpi=300,facecolor='white'); fig.savefig(f'figs/{name}.pdf',dpi=600); plt.close(fig); print('saved',name)
# ------------------------------------------------------------------ a
W,H=50.0,105.0; SIDE=37.0; X0=11.5; fig=plt.figure(figsize=(W*MM,H*MM))
for row,(M,title) in enumerate([(Mn,'Healthy controls (n = 15)'),(Mp,'Patients at baseline (n = 15)')]):
    S,Z=tree(M); order=dendrogram(Z,no_plot=True)['leaves'][::-1]; lab=fcluster(Z,3,'maxclust'); pos={ri:k for k,ri in enumerate(order)}
    y0=H-6.5-SIDE-row*(SIDE+9.5); ax=fig.add_axes([X0/W,y0/H,SIDE/W,SIDE/H])
    im=ax.imshow(S[np.ix_(order,order)],cmap='RdBu_r',vmin=-1,vmax=1,aspect='equal',interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_linewidth(0.4); sp.set_color('#999')
    for k,ri in enumerate(order):
        c=net_color(cat[rois[ri]]); ax.add_patch(mpatches.Rectangle((-2.0,k-0.5),1.4,1.0,color=c,clip_on=False,lw=0)); ax.add_patch(mpatches.Rectangle((k-0.5,-2.0),1.0,1.4,color=c,clip_on=False,lw=0))
    nacc=lab[idx['CerebraA_NAc_L']]
    for c in sorted(set(lab)):
        ks=[pos[i] for i in range(n) if lab[i]==c]; k0,k1=min(ks),max(ks)
        ax.add_patch(mpatches.Rectangle((k0-0.5,k0-0.5),k1-k0+1,k1-k0+1,fill=False,ec='#111',lw=0.9 if c==nacc else 0.5,ls='-' if c==nacc else (0,(3,1.5)),zorder=5))
    NETLAB={'Reward':'NAc','Compulsion':'Caudate','Automaticity':'Lentiform','Relay':'Thalamus','Default':'DMN','Memory-Emotion':'Limbic'}
    ks=sorted(pos[i] for i in range(n) if lab[i]==nacc); runs=[]                # v6: networks of the NAc's cluster named at the left in their own colour
    for k in ks:
        c=cat[rois[order[k]]]
        if runs and runs[-1][0]==c and runs[-1][2]==k-1: runs[-1][2]=k
        else: runs.append([c,k,k])
    for c,k0,k1 in runs: ax.text(-2.9,(k0+k1)/2,NETLAB[c],ha='right',va='center',fontsize=FONT['micro'],fontweight='bold',color=net_color(c),clip_on=False)
    print(title,[(NETLAB[c],k1-k0+1) for c,k0,k1 in runs])
    ax.set_xlim(-0.5,n-0.5); ax.set_ylim(n-0.5,-0.5)
    fig.text(1.0/W,(y0+SIDE+2.6)/H,title,fontsize=FONT['panel_title'],fontweight='bold',va='bottom',ha='left')
cax=fig.add_axes([(X0+6)/W,5.2/H,(SIDE-12)/W,1.3/H]); cb=fig.colorbar(im,cax=cax,orientation='horizontal'); cb.set_ticks([-1,0,1]); cb.ax.tick_params(labelsize=FONT['micro'],width=0.5,length=1.5,pad=1); cb.outline.set_linewidth(0.4)
cb.set_label('profile similarity ($r$)',fontsize=FONT['micro'],labelpad=1)
save(fig,'Fig2a_heatmaps_v6')
