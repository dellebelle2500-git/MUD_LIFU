"""MP Figure 5 — cue reactivity (FDCR) after LIFU. Individual panels at final physical size (PNG 300 dpi + PDF).
    a  methamphetamine > neutral cues, one-sample t per session (n = 15; CDT p<0.001, cluster FWE p<0.05)
    b  44-ROI cue reactivity (mean beta, meth − neutral) per session; dot = differs from zero (one-sample t, FDR q<0.05 over 44 ROIs);
       no ROI changed between sessions (paired t, FDR over 132 tests)
    c  whole-brain change, paired t (same thresholds): day 7 < baseline (116 voxels) and month 3 > day 7 (291 voxels), both right posterior MTG
    d  trajectory of the union MTG cluster per patient; paired t-tests
    e  the same cluster by 6-month outcome (relapse n = 5 vs no relapse n = 10): Mann–Whitney on the day-7 change and on levels; group x time LRT
Inputs were produced earlier (fig4_v2.py / relapse_roi.py): maps/fdcr_*.nii.gz, maps/fdcr_roi_stats_param.csv, maps/fdcr_pMTG_union_cluster_means.csv."""
import sys, numpy as np, pandas as pd, nibabel as nib, matplotlib, warnings; warnings.filterwarnings('ignore')
matplotlib.use('Agg'); from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt, matplotlib as mpl
from nilearn import plotting, datasets
from scipy import stats
import statsmodels.formula.api as smf
from helpers.fig_style import apply_base_style, FONT, fs, NETWORK_ORDER, net_color, short
apply_base_style(); plt.rcParams['mathtext.default']='regular'
bg=datasets.load_mni152_template(resolution=1)
REL={4,7,9,14,17}; TP=['baseline','7d','3m']; TPL=['Baseline','Day 7','Month 3']; C_R,C_N='#D55E00','#0072B2'
def save(fig,name): fig.savefig(f'figs/{name}.png',dpi=300,facecolor='white'); fig.savefig(f'figs/{name}.pdf'); plt.close(fig); print('saved',name)
def shrink_annot(disp):
    for cut in disp.axes.values():
        for t in cut.ax.texts: t.set_fontsize(FONT['micro_small'])
fmt=lambda p:'< 0.001' if p<0.001 else f'= {p:.3f}'
# ============================================================ a
fig=plt.figure(figsize=(180/25.4,52/25.4))
for r,(tag,lab) in enumerate([('pre','Baseline'),('d7','Day 7'),('m3','Month 3')]):
    img=nib.load(f'maps/fdcr_{tag}_methgtneu_fwe.nii.gz'); y0=0.66-r*0.31; x=0.085
    for (mode,cc),w in zip([('x',[6]),('z',[-16,-4,8,24,44])],[0.115,0.60]):
        ax=fig.add_axes([x,y0,w,0.28]); ax.axis('off')
        d=plotting.plot_stat_map(img,bg_img=bg,display_mode=mode,cut_coords=cc,threshold=1e-6,vmax=10,cmap='hot',axes=ax,colorbar=False,annotate=True,draw_cross=False,black_bg=False,symmetric_cbar=False); shrink_annot(d); x+=w+0.01
    fig.text(0.075,y0+0.14,lab,rotation=90,ha='right',va='center',fontsize=FONT['annotation'],fontweight='bold')
cax=fig.add_axes([0.83,0.70,0.012,0.22]); cb=fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0,10),cmap='hot'),cax=cax); cb.set_label('t (one-sample)',fontsize=FONT['micro']); cb.ax.tick_params(labelsize=FONT['micro_small'],width=0.5,length=2); cb.outline.set_linewidth(0.4)
fig.text(0.085,0.995,'Methamphetamine > neutral cues, voxel p < 0.001, cluster FWE p < 0.05 (n = 15 at each session)',fontsize=FONT['micro'],color='#333',va='top')
save(fig,'Fig5a_cue_maps')
# ============================================================ b
res=pd.read_csv('maps/fdcr_roi_stats_param.csv')
order=['Default','Salience','Attention','Regulation','Execution','Memory','Reward','Compulsion','Automaticity','Relay']
res['netkey']=res.net.map(lambda n:order.index(n) if n in order else 99); res=res.sort_values(['netkey','roi']).reset_index(drop=True)
sh=res.roi.str.replace(r'^Cat\d+_','',regex=True)
for pre in ['Memory_Emotion_','Default_DefaultMode_','Attention_DorsalAttention_','Salience_Salience_','Execution_FrontoParietal_','Regulation_','Automaticity_','Compulsion_','Relay_','Reward_']: sh=sh.str.replace(pre,'',regex=False)
sh=sh.str.replace('__','_').str.strip('_').str.replace('_',' ')
M=res[['mean_base','mean_7d','mean_3m']].values.T
fig=plt.figure(figsize=(180/25.4,38/25.4)); ax=fig.add_axes([0.07,0.42,0.845,0.30])
im=ax.imshow(M,aspect='equal',cmap='RdBu_r',vmin=-0.6,vmax=0.6,interpolation='nearest')
ax.set_yticks([0,1,2]); ax.set_yticklabels(TPL,fontsize=FONT['tick']); ax.set_xticks(range(len(sh))); ax.set_xticklabels(sh,rotation=90,fontsize=FONT['micro_small']-0.5); ax.tick_params(length=0,pad=1.5)
for s_ in ax.spines.values(): s_.set_visible(False)
for i,col in enumerate(['q_base','q_7d','q_3m']):
    for j,q in enumerate(res[col].values):
        if q<0.05: ax.plot(j,i,marker='o',ms=1.6,color='#111',mec='none')
nets=res.net.values; starts=[0]+[j for j in range(1,len(nets)) if nets[j]!=nets[j-1]]+[len(nets)]
for j in starts[1:-1]: ax.axvline(j-0.5,color='white',lw=1.2)
NAMEMAP={'Memory':'Memory-Emotion'}
for a_,b_ in zip(starts[:-1],starts[1:]):
    n=NAMEMAP.get(nets[a_],nets[a_]); ax.text((a_+b_-1)/2,-0.9-(0.75 if n=='Reward' else 0),short(n) if n in NETWORK_ORDER else n,ha='center',va='bottom',fontsize=FONT['micro'],color=net_color(n) if n in NETWORK_ORDER else '#333',fontweight='bold')
    ax.add_patch(mpl.patches.Rectangle((a_-0.5,-0.75),b_-a_,0.22,color=net_color(n) if n in NETWORK_ORDER else '#999',clip_on=False,lw=0))
cax=fig.add_axes([0.925,0.45,0.009,0.24]); cb=fig.colorbar(im,cax=cax); cb.set_label('mean β\n(meth − neutral)',fontsize=FONT['micro_small'],labelpad=2); cb.ax.tick_params(labelsize=FONT['micro_small'],width=0.5,length=2); cb.outline.set_linewidth(0.4)
fig.text(0.07,0.985,'44 ROIs: dot = reactivity differs from zero (one-sample t, FDR q < 0.05 over 44 ROIs); no ROI changed between sessions (paired t, FDR over 132 tests)',fontsize=FONT['micro'],color='#333',va='top')
print('  b: ROIs != 0 per session',(res.q_base<.05).sum(),(res.q_7d<.05).sum(),(res.q_3m<.05).sum(),'; whole-ROI means',res[['mean_base','mean_7d','mean_3m']].mean().round(3).tolist())
save(fig,'Fig5b_roi_heatmap')
# ============================================================ c
d7=nib.load('maps/fdcr_pre_vs_d7_signed_fwe.nii.gz'); d73=nib.load('maps/fdcr_d7_vs_m3_signed_fwe.nii.gz')
fig=plt.figure(figsize=(120/25.4,34/25.4))
for j,(img,title,sub) in enumerate([(d7,'Day 7 vs baseline','decrease; 116 voxels, p$_{FWE}$ = 0.024'),(d73,'Month 3 vs day 7','increase; 291 voxels, p$_{FWE}$ < 0.001')]):
    ax=fig.add_axes([0.02+j*0.47,0.02,0.42,0.76]); ax.axis('off')
    d=plotting.plot_stat_map(img,bg_img=bg,display_mode='yz',cut_coords=(-22,-16),threshold=1e-6,vmax=7,cmap='cold_hot',axes=ax,colorbar=False,annotate=True,draw_cross=False,black_bg=False,symmetric_cbar=True); shrink_annot(d)
    for cut in d.axes.values(): cut.ax.plot(56,-16 if cut.direction=='y' else -22,marker='o',ms=10,mfc='none',mec='#111',mew=0.6)
    fig.text(0.02+j*0.47+0.21,0.985,title,ha='center',va='top',fontsize=FONT['annotation'],fontweight='bold'); fig.text(0.02+j*0.47+0.21,0.885,sub,ha='center',va='top',fontsize=FONT['micro_small'],color='#333')
cax=fig.add_axes([0.93,0.22,0.015,0.5]); cb=fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-7,7),cmap='cold_hot'),cax=cax); cb.set_label('t (paired)',fontsize=FONT['micro']); cb.ax.tick_params(labelsize=FONT['micro_small'],width=0.5,length=2); cb.outline.set_linewidth(0.4)
save(fig,'Fig5c_change_maps')
# ============================================================ d, e
traj=pd.read_csv('maps/fdcr_pMTG_union_cluster_means.csv'); w=traj.pivot(index='subject',columns='tp',values='beta')[TP]; x=np.arange(3); tcrit=stats.t.ppf(0.975,14)
fig=plt.figure(figsize=(58/25.4,42/25.4)); ax=fig.add_axes([0.22,0.17,0.75,0.70]); ax.spines[['top','right']].set_visible(False)
for s,r in w.iterrows(): ax.plot(x,r.values,color='#CDD1D5',lw=0.6,zorder=2)
m=w.mean().values; se=w.sem().values; ax.errorbar(x,m,yerr=se*tcrit,color='#B2182B',lw=1.5,marker='o',ms=3.2,capsize=1.8,zorder=3); ax.axhline(0,color='k',lw=0.4)
p7=stats.ttest_rel(w['7d'],w['baseline']).pvalue; p3=stats.ttest_rel(w['3m'],w['baseline']).pvalue; p73=stats.ttest_rel(w['3m'],w['7d']).pvalue
ax.text(0.02,0.03,f'day 7 vs baseline p {fmt(p7)}\nmonth 3 vs baseline p {fmt(p3)}\nmonth 3 vs day 7 p {fmt(p73)}',transform=ax.transAxes,fontsize=FONT['micro_small'],va='bottom',ha='left',color='#333',linespacing=1.25); ax.set_ylim(-0.75,1.25)
ax.set_xticks(x); ax.set_xticklabels(TPL,fontsize=FONT['tick']); ax.set_xlim(-0.3,2.3); ax.tick_params(axis='y',labelsize=FONT['tick']); ax.set_ylabel('Cue reactivity (β, meth − neutral)',fontsize=FONT['axis_label'])
ax.set_title('R posterior MTG cluster (335 voxels)',fontsize=FONT['annotation'],loc='left',pad=3)
print(f'  d: MTG means {m.round(3)}; p7={p7:.4f} p3={p3:.4f} p73={p73:.4f}')
save(fig,'Fig5d_mtg_trajectory')
fig=plt.figure(figsize=(58/25.4,42/25.4)); ax=fig.add_axes([0.22,0.17,0.75,0.70]); ax.spines[['top','right']].set_visible(False); isR=w.index.isin(REL); ax.axhline(0,color='k',lw=0.4)
for grp,col,name in [(~isR,C_N,'no relapse (n = 10)'),(isR,C_R,'relapse (n = 5)')]:
    W=w[grp]
    for _,r in W.iterrows(): ax.plot(x,r.values,color=col,alpha=0.28,lw=0.6)
    ax.errorbar(x,W.mean().values,yerr=W.sem().values,color=col,lw=1.5,marker='o',ms=3.2,capsize=1.8,label=name,zorder=3)
dd=w['7d']-w['baseline']; p_d7=stats.mannwhitneyu(dd[isR],dd[~isR]).pvalue; p_m3=stats.mannwhitneyu(w['3m'][isR],w['3m'][~isR]).pvalue
lg=traj.copy(); lg['rel']=lg.subject.isin(REL).astype(int); lg['tp']=pd.Categorical(lg.tp,TP)
m1=smf.mixedlm('beta ~ C(tp)*rel',lg,groups=lg['subject']).fit(reml=False); m0=smf.mixedlm('beta ~ C(tp)+rel',lg,groups=lg['subject']).fit(reml=False); p_int=stats.chi2.sf(2*(m1.llf-m0.llf),2)
shown=[t for t,p in [(f'day-7 change, Mann–Whitney p {fmt(p_d7)}',p_d7),(f'group × time p {fmt(p_int)}',p_int),(f'month 3, Mann–Whitney p {fmt(p_m3)}',p_m3)] if p<0.05]   # in-panel text: p < 0.05 only (rest in text and legend)
if shown: ax.text(0.02,0.03,'\n'.join(shown),transform=ax.transAxes,fontsize=FONT['micro_small'],va='bottom',ha='left',color='#333',linespacing=1.25)
ax.set_ylim(-0.75,1.25)
ax.set_xticks(x); ax.set_xticklabels(TPL,fontsize=FONT['tick']); ax.set_xlim(-0.3,2.3); ax.tick_params(axis='y',labelsize=FONT['tick']); ax.set_ylabel('Cue reactivity (β, meth − neutral)',fontsize=FONT['axis_label'])
ax.set_title('R posterior MTG by outcome',fontsize=FONT['annotation'],loc='left',pad=3); ax.legend(loc='upper left',frameon=False,fontsize=FONT['micro'],handlelength=1.4,borderaxespad=0.2)
print(f'  e: relapse {w[isR].mean().round(3).tolist()} non {w[~isR].mean().round(3).tolist()}; p_d7={p_d7:.3f} p_int={p_int:.3f} p_m3={p_m3:.3f}')
save(fig,'Fig5e_mtg_by_outcome')
