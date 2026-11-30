"""Fig 5 bottom row for layout v1.2 (2026-11-19): c, d and e rendered natively at the sizes SL set in MUD_MainFigs_layout_v1.1
(one 178-mm row), so nothing is scaled down in the layout and the lettering stays at 5-7 pt.
    Fig5c_change_maps_v12      92 x 36 mm  day 7 < baseline and month 3 > day 7, R posterior MTG (paired t, voxel p<0.001, cluster FWE p<0.05)
    Fig5d_mtg_trajectory_v12   43 x 36 mm  union MTG cluster per patient; in-panel text: paired t with p < 0.05 only
    Fig5e_mtg_by_outcome_v12   43 x 36 mm  same cluster by 6-month outcome; in-panel text: p < 0.05 only
d and e share the same axes box so their x-axes line up. Statistics and inputs as in sfig6d_roi_cue_reactivity.py."""
import sys, numpy as np, pandas as pd, nibabel as nib, matplotlib, warnings; warnings.filterwarnings('ignore')
matplotlib.use('Agg'); from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt, matplotlib as mpl
from matplotlib.lines import Line2D
from nilearn import plotting, datasets
from scipy import stats
import statsmodels.formula.api as smf
from helpers.fig_style import apply_base_style, FONT
apply_base_style(); plt.rcParams['mathtext.default']='regular'
MM=1/25.4; REL={4,7,9,14,17}; TP=['baseline','7d','3m']; TPL=['Baseline','Day 7','Month 3']; C_R,C_N='#D55E00','#0072B2'
fmt=lambda p:'< 0.001' if p<0.001 else f'= {p:.3f}'
def save(fig,name): fig.savefig(f'figs/{name}.png',dpi=600,facecolor='white'); fig.savefig(f'figs/{name}.pdf'); plt.close(fig); print('saved',name)
# ------------------------------------------------------------ c
bg=datasets.load_mni152_template(resolution=1)
d7=nib.load('maps/fdcr_pre_vs_d7_signed_fwe.nii.gz'); d73=nib.load('maps/fdcr_d7_vs_m3_signed_fwe.nii.gz')
W,H=92,36; fig=plt.figure(figsize=(W*MM,H*MM))
MAPW,MAPH,X0,GAP,YB=40.5,23.0,0.0,1.5,6.5          # mm; brains centred on the d/e plot area (18 mm)
for j,(img,title,sub) in enumerate([(d7,'Day 7 vs baseline','decrease; 116 voxels, p$_{FWE}$ = 0.024'),
                                    (d73,'Month 3 vs day 7','increase; 291 voxels, p$_{FWE}$ < 0.001')]):
    x0=X0+j*(MAPW+GAP); ax=fig.add_axes([x0/W,YB/H,MAPW/W,MAPH/H]); ax.axis('off')
    d=plotting.plot_stat_map(img,bg_img=bg,display_mode='yz',cut_coords=(-22,-16),threshold=1e-6,vmax=7,cmap='cold_hot',axes=ax,
                             colorbar=False,annotate=True,draw_cross=False,black_bg=False,symmetric_cbar=True)
    for cut in d.axes.values():
        for t in cut.ax.texts: t.set_fontsize(FONT['micro_small'])
        cut.ax.plot(56,-16 if cut.direction=='y' else -22,marker='o',ms=7,mfc='none',mec='#111',mew=0.6)
    xc=(x0+MAPW/2)/W
    fig.text(xc,1-1.0/H,title,ha='center',va='top',fontsize=FONT['annotation'],fontweight='bold')
    fig.text(xc,1-4.6/H,sub,ha='center',va='top',fontsize=FONT['micro_small'],color='#333')
cax=fig.add_axes([(2*MAPW+GAP+2.2)/W,11.0/H,1.4/W,14.0/H])
cb=fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-7,7),cmap='cold_hot'),cax=cax)
cb.set_label('t (paired)',fontsize=FONT['micro'],labelpad=1.5); cb.set_ticks([-7,0,7]); cb.ax.tick_params(labelsize=FONT['micro_small'],width=0.5,length=1.5,pad=1); cb.outline.set_linewidth(0.4)
save(fig,'Fig5c_change_maps_v12')
# ------------------------------------------------------------ d, e (same axes box)
traj=pd.read_csv('maps/fdcr_pMTG_union_cluster_means.csv'); w=traj.pivot(index='subject',columns='tp',values='beta')[TP]; x=np.arange(3); tcrit=stats.t.ppf(0.975,14)
W,H=43,36; BOX=[9.0/W,6.0/H,32.5/W,24.0/H]          # left 9 mm, bottom 6 mm, 32.5 x 24 mm
def frame(ax,title):
    ax.spines[['top','right']].set_visible(False); ax.axhline(0,color='k',lw=0.4)
    ax.set_xticks(x); ax.set_xticklabels(TPL,fontsize=FONT['tick']); ax.set_xlim(-0.3,2.3); ax.set_ylim(-1.05,1.35); ax.set_yticks([-0.5,0,0.5,1.0])
    ax.tick_params(axis='y',labelsize=FONT['tick']); ax.set_ylabel('Cue reactivity (β)',fontsize=FONT['axis_label'],labelpad=1.5)
    ax.set_title(title,fontsize=FONT['annotation'],loc='left',pad=3)
fig=plt.figure(figsize=(W*MM,H*MM)); ax=fig.add_axes(BOX); frame(ax,'R MTG')
for _,r in w.iterrows(): ax.plot(x,r.values,color='#CDD1D5',lw=0.6,zorder=2)
m=w.mean().values; ax.errorbar(x,m,yerr=w.sem().values*tcrit,color='#B2182B',lw=1.5,marker='o',ms=3.2,capsize=1.8,zorder=3)
p7=stats.ttest_rel(w['7d'],w['baseline']).pvalue; p3=stats.ttest_rel(w['3m'],w['baseline']).pvalue; p73=stats.ttest_rel(w['3m'],w['7d']).pvalue
shown=[t for t,p in [(f'day 7 vs baseline p {fmt(p7)}',p7),(f'month 3 vs baseline p {fmt(p3)}',p3),(f'month 3 vs day 7 p {fmt(p73)}',p73)] if p<0.05]   # p < 0.05 only
ax.text(0.98,0.03,'\n'.join(shown),transform=ax.transAxes,fontsize=FONT['micro_small'],va='bottom',ha='right',color='#333',linespacing=1.25)
print(f'  d: means {m.round(3)}; p7={p7:.4f} p3={p3:.4f} p73={p73:.4f}; shown {shown}')
save(fig,'Fig5b_mtg_trajectory_v13')
fig=plt.figure(figsize=(W*MM,H*MM)); ax=fig.add_axes(BOX); frame(ax,'R MTG by outcome'); isR=w.index.isin(REL)
for grp,col in [(~isR,C_N),(isR,C_R)]:
    Wg=w[grp]
    for _,r in Wg.iterrows(): ax.plot(x,r.values,color=col,alpha=0.28,lw=0.6)
    ax.errorbar(x+(0.04 if col==C_R else -0.04),Wg.mean().values,yerr=Wg.sem().values,color=col,lw=1.5,marker='o',ms=3.2,capsize=1.8,zorder=3)
dd=w['7d']-w['baseline']; p_d7=stats.mannwhitneyu(dd[isR],dd[~isR]).pvalue; p_m3=stats.mannwhitneyu(w['3m'][isR],w['3m'][~isR]).pvalue
lg=traj.copy(); lg['rel']=lg.subject.isin(REL).astype(int); lg['tp']=pd.Categorical(lg.tp,TP)
m1=smf.mixedlm('beta ~ C(tp)*rel',lg,groups=lg['subject']).fit(reml=False); m0=smf.mixedlm('beta ~ C(tp)+rel',lg,groups=lg['subject']).fit(reml=False); p_int=stats.chi2.sf(2*(m1.llf-m0.llf),2)
shown=[t for t,p in [(f'day-7 change, Mann-Whitney p {fmt(p_d7)}',p_d7),(f'group × time p {fmt(p_int)}',p_int),(f'month 3, Mann-Whitney p {fmt(p_m3)}',p_m3)] if p<0.05]
if shown: ax.text(0.98,0.03,'\n'.join(shown),transform=ax.transAxes,fontsize=FONT['micro_small'],va='bottom',ha='right',color='#333',linespacing=1.25)
h=[Line2D([],[],color=C_N,lw=1.5,marker='o',ms=3,label='no relapse (n = 10)'),Line2D([],[],color=C_R,lw=1.5,marker='o',ms=3,label='relapse (n = 5)')]
ax.legend(handles=h,loc='upper left',frameon=False,fontsize=FONT['micro_small'],handlelength=1.3,borderaxespad=0.1,labelspacing=0.25)
print(f'  e: relapse {w[isR].mean().round(3).tolist()} non {w[~isR].mean().round(3).tolist()}; p_d7={p_d7:.3f} p_int={p_int:.3f} p_m3={p_m3:.3f}')
save(fig,'Fig5c_mtg_by_outcome_v13')
