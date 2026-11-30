"""Supplementary Fig. (Ward clustering of the 45 ROIs in controls and patients) -- SL 2026-11-21.
a  healthy controls (n = 15), b  patients at baseline (n = 15): profile-similarity matrix (Pearson r between rows of the group-mean
   ROI-to-ROI matrix, Fisher z), ordered by the Ward tree of that group; tree on the left with the k = 3 cut; black squares = the
   three k = 3 clusters; ROI names in bold = the NAc's cluster (the black-ringed nodes of Fig. 2d).
c  per-participant similarity between the connectivity profile of the bilateral NAc and that of each subcortical partner of the
   NAc in the control tree (left/right averaged); Mann-Whitney U test, p printed only when < 0.05.
Rendered at print size: a 180 x 96 mm, b 128 x 96 mm, c 50 x 80 mm."""
import sys, re, numpy as np, pandas as pd, matplotlib, warnings; warnings.filterwarnings('ignore')
matplotlib.use('Agg'); from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt, matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform
from scipy.stats import mannwhitneyu
import fig2a_glass as G
from helpers.fig_style import NETWORK_ORDER, net_color, short, apply_base_style, FONT, fs
apply_base_style(); MM=1/25.4; K=3
roi_list=[r for r in G.rois if not r.endswith('NAc_both')]; idx={r:i for i,r in enumerate(roi_list)}; NAC='CerebraA_NAc_L'   # v2: 44 ROIs
def label(roi):
    if roi.startswith('CerebraA_NAc'): return {'L':'NAc l','R':'NAc r'}[roi.split('_')[-1]]
    r=roi.replace('atlas.','')
    if r.startswith('networks.'):
        net,name=r.split('.')[1],r.split('.')[2]; hemi=re.search(r'\((L|R)\)',name); base=name.split(' (')[0].strip()
        pre={'DefaultMode':'DMN','Salience':'Sal','DorsalAttention':'DAN','FrontoParietal':'FPN'}[net]
        return f'{pre} {base} {hemi.group(1).lower()}' if hemi else f'{pre} {base}'
    r=r.split(' (')[0]
    for a,b in [('Brain-Stem','Brainstem'),('FOrb','Orbitofrontal'),('aPaHC','Parahipp. ant.'),('pPaHC','Parahipp. post.')]: r=r.replace(a,b)
    return r.strip()
def mat(row):
    M=np.zeros((len(roi_list),len(roi_list)))
    for col in G.common:
        a,b=col.split('_vs_')
        if a in idx and b in idx: M[idx[a],idx[b]]=M[idx[b],idx[a]]=row[col]
    np.fill_diagonal(M,1.0); return M
def group_tree(d):
    S=np.corrcoef(mat(d.mean())); D=1-S; np.fill_diagonal(D,0.0); Z=linkage(squareform(D,checks=False),method='ward')
    return S,Z,fcluster(Z,K,'maxclust')
def save(fig,name): fig.savefig(f'figs/{name}.png',dpi=300,facecolor='white'); fig.savefig(f'figs/{name}.pdf',dpi=300); plt.close(fig); print('saved',name)
cmap='RdBu_r'
def heat(d,title,name,W):
    S,Z,lab=group_tree(d); H=96.0; n=len(roi_list)
    fig=plt.figure(figsize=(W*MM,H*MM))
    HX,HY,SIDE=29.0,4.0,84.0                                   # heatmap origin (mm from left / bottom) and side
    # tree
    axd=fig.add_axes([2.0/W,HY/H,(HX-5.2)/W,SIDE/H])
    dn=dendrogram(Z,orientation='left',no_labels=True,link_color_func=lambda k:'#555',ax=axd); order=dn['leaves'][::-1]   # top-to-bottom
    for c in axd.collections: c.set_linewidth(0.55)
    cut=(Z[-K,2]+Z[-K+1,2])/2; axd.axvline(cut,color='#999',lw=0.6,ls=(0,(2,1.5)))
    axd.text(cut,n*10+3,f'k = {K}',ha='center',va='bottom',fontsize=FONT['micro'],color='#666',clip_on=False)
    axd.set_ylim(0,n*10); axd.invert_xaxis(); axd.set_axis_off()
    # matrix
    ax=fig.add_axes([HX/W,HY/H,SIDE/W,SIDE/H])
    im=ax.imshow(S[np.ix_(order,order)],cmap=cmap,vmin=-1,vmax=1,aspect='equal',interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_linewidth(0.5); sp.set_color('#999')
    nac_c=lab[idx[NAC]]
    for k,ri in enumerate(order):                                # network strips (left, top)
        col=net_color(G.getcat(roi_list[ri]))
        ax.add_patch(mpatches.Rectangle((-1.75,k-0.5),1.25,1.0,color=col,clip_on=False,lw=0))
        ax.add_patch(mpatches.Rectangle((k-0.5,-1.75),1.0,1.25,color=col,clip_on=False,lw=0))
        bold=lab[ri]==nac_c
        ax.text(n-0.5+0.6,k,label(roi_list[ri]),ha='left',va='center',fontsize=FONT['micro'],fontweight='bold' if bold else 'normal',color='#111' if bold else '#666',clip_on=False)
    # k = 3 clusters as squares on the diagonal
    pos={ri:k for k,ri in enumerate(order)}
    for c in sorted(set(lab)):
        ks=[pos[i] for i in range(n) if lab[i]==c]; k0,k1=min(ks),max(ks)
        ax.add_patch(mpatches.Rectangle((k0-0.5,k0-0.5),k1-k0+1,k1-k0+1,fill=False,ec='#111',lw=1.0 if c==nac_c else 0.6,ls='-' if c==nac_c else (0,(3,1.5)),zorder=5))
    ax.set_xlim(-0.5,n-0.5); ax.set_ylim(n-0.5,-0.5)
    fig.text(2.0/W,(H-1.2)/H,title,fontsize=FONT['annotation'],va='top',ha='left')
    if W>150:                                                    # colour bar and network key on panel a only
        cax=fig.add_axes([150/W,(HY+SIDE-34)/H,1.6/W,30/H]); cb=fig.colorbar(im,cax=cax); cb.set_label('profile similarity ($r$)',fontsize=FONT['micro'])
        cb.ax.tick_params(labelsize=FONT['micro'],width=0.5,length=2); cb.outline.set_linewidth(0.5); cb.set_ticks([-1,-0.5,0,0.5,1])
        hs=[Line2D([0],[0],marker='s',ls='none',ms=4,mfc=net_color(c),mec='none',label=short(c)) for c in NETWORK_ORDER]
        fig.legend(handles=hs,loc='upper left',bbox_to_anchor=(147/W,(HY+SIDE-38)/H),ncol=2,fontsize=FONT['micro'],frameon=False,handletextpad=0.2,columnspacing=0.8,borderaxespad=0,labelspacing=0.5)
        fig.text(147/W,(HY+14)/H,'solid square, bold names:\nthe NAc\'s cluster\ndashed squares:\nthe other two clusters',fontsize=FONT['micro'],va='top',ha='left',color='#333',linespacing=1.35)
    save(fig,name); return lab
lab_n=heat(G.dn,'Healthy controls (n = 15)','SFig_ward_a',180.0)
lab_p=heat(G.dp,'Patients at baseline (n = 15)','SFig_ward_b',128.0)
# ---------------------------------------------------------------- c: NAc coupling with the four subcortical partners (left and right merged), baseline
import net44 as N
PART=[('Caudate','Compulsion'),('Putamen','Automaticity'),('Pallidum','Automaticity'),('Thalamus','Relay')]; a_=N.keys.index('NAc')
W,H=50.0,80.0; fig=plt.figure(figsize=(W*MM,H*MM)); ax=fig.add_axes([11.5/W,12/H,36/W,58/H]); rng=np.random.default_rng(3); rows=[]
for i,(p,cat) in enumerate(PART):
    b_=N.keys.index(p); a,b=N.Bn[:,a_,b_],N.Bp[:,a_,b_]; pv=mannwhitneyu(a,b).pvalue; rows.append((p,a.mean(),a.std(ddof=1),b.mean(),b.std(ddof=1),pv))
    ax.scatter(i-0.19+rng.uniform(-0.07,0.07,len(a)),a,s=7,facecolors='none',edgecolors='#8A8A8A',lw=0.6,zorder=2)
    ax.scatter(i+0.19+rng.uniform(-0.07,0.07,len(b)),b,s=8,color=net_color(cat),edgecolors='#444',lw=0.25,zorder=2)
    for x0,v in [(i-0.19,a),(i+0.19,b)]: ax.plot([x0-0.13,x0+0.13],[v.mean()]*2,color='black',lw=1.4,zorder=3,solid_capstyle='butt')
    if pv<0.05:
        y=max(a.max(),b.max())+0.05; ax.plot([i-0.19,i-0.19,i+0.19,i+0.19],[y-0.02,y,y,y-0.02],color='#222',lw=0.6)
        ax.text(i,y+0.012,'p < 0.001' if pv<0.001 else f'p = {pv:.3f}',ha='center',va='bottom',fontsize=FONT['micro'])
ax.axhline(0,color='k',lw=0.4,zorder=1)
ax.set_xticks(range(len(PART))); ax.set_xticklabels([p for p,_ in PART],rotation=35,ha='right',rotation_mode='anchor',fontsize=FONT['tick'])
ax.set_xlim(-0.6,len(PART)-0.4); ax.set_ylim(-0.42,0.92); ax.set_ylabel('NAc coupling (Fisher $z$)',fontsize=FONT['axis_label'])
ax.tick_params(labelsize=FONT['tick'],width=0.6,length=2); [ax.spines[s_].set_visible(False) for s_ in ('top','right')]
h=[Line2D([],[],ls='none',marker='o',ms=3,mfc='none',mec='#8A8A8A',mew=0.6,label='controls'),Line2D([],[],ls='none',marker='o',ms=3,color='#777',mec='#444',mew=0.25,label='patients')]
ax.legend(handles=h,loc='lower left',bbox_to_anchor=(0.0,1.0),ncol=2,fontsize=FONT['micro'],frameon=False,handletextpad=0.1,columnspacing=0.8,borderaxespad=0.2)
save(fig,'SFig_ward_c')
print(pd.DataFrame(rows,columns=['partner','HC_mean','HC_sd','PT_mean','PT_sd','MWU_p']).round(4))
