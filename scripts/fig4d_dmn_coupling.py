"""Fig 4, DMN row (SL 2026-11-24, layout proposed by the user): NAc coupling with the DMN across sessions and the voxelwise day-7 change inside the DMN regions.
  Fig4f_dmn_roi   112 x 42 mm  ROI-to-ROI coupling (24-structure matrices, net44): NAc-DMN (mean of MPFC, PCC, lateral parietal), NAc-PCC, NAc-lateral parietal;
                             grey, patients; blue, mean +/- s.e.m.; dashed, control mean. DMN: Friedman test, BH across the nine networks; brackets: Wilcoxon signed-rank vs baseline.
  Fig4g_dmn_map   66 x 42 mm  axial glass brains: mean change in NAc seed connectivity (day 7 - baseline and month 3 - baseline, Fisher z; CONN seed maps, n = 15) at every voxel of the four CONN DMN regions
                             (MPFC, PCC, left and right lateral parietal cortex), unthresholded; black outlines, the regions."""
import numpy as np, pandas as pd, nibabel as nib, glob, matplotlib, warnings; warnings.filterwarnings('ignore')
import net44 as N
import matplotlib.pyplot as plt, matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from scipy.stats import friedmanchisquare, wilcoxon
from statsmodels.stats.multitest import multipletests
from nilearn import plotting
from helpers.fig_style import apply_base_style, FONT, net_color, NETWORK_ORDER
apply_base_style(); MM=1/25.4; G=N.G; from _paths import ROOT; P=f'{ROOT}/data'
def load(f):
    d=pd.read_csv(f'{P}/{f}',index_col=0); d.columns=d.columns.str.replace('CerebrA_NAc','CerebraA_NAc',regex=False); return d.loc[G.dp.index]
B=[N.Bp,N.merge(N.mats(load('post_7d_subject_feature_matrix_new.csv'))),N.merge(N.mats(load('post_3M_subject_feature_matrix_new.csv')))]; Bc=N.Bn; a=N.keys.index('NAc')
def save(fig,name): fig.savefig(f'figs/{name}.png',dpi=300,facecolor='white'); fig.savefig(f'figs/{name}.pdf',dpi=600); plt.close(fig); print('saved',name)
sig=lambda p:'***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else ''))
nets=[c for c in NETWORK_ORDER if c!='Reward']; ix=lambda c:[i for i,k in enumerate(N.keys) if N.kcat[k]==c]
pf=[friedmanchisquare(*[b[:,a][:,ix(c)].mean(1) for b in B]).pvalue for c in nets]; q=dict(zip(nets,multipletests(pf,method='fdr_bh')[1]))
dm=ix('Default'); PAN=[('DMN',dm),('PCC',[N.keys.index('DefaultMode.PCC')]),('Lateral parietal',[N.keys.index('DefaultMode.LP')])]
W,H=112.0,42.0; fig=plt.figure(figsize=(W*MM,H*MM)); L,Rm,Bm,Tm=13.0,2.0,6.5,5.5; cw=(W-L-Rm)/3; col=net_color('Default'); XS=np.arange(3)
for j,(lab,idx) in enumerate(PAN):
    x=[b[:,a][:,idx].mean(1) for b in B]; xc=Bc[:,a][:,idx].mean(1); ax=fig.add_axes([(L+j*cw)/W,Bm/H,(cw-4.0)/W,(H-Bm-Tm)/H])
    for r in np.array(x).T: ax.plot(XS,r,color='#D3D6DA',lw=0.5,zorder=1)
    mu=np.array([v.mean() for v in x]); se=np.array([v.std(ddof=1)/np.sqrt(len(v)) for v in x])
    ax.axhline(0,color='#BBB',lw=0.4,zorder=1); ax.plot([-0.35,2.35],[xc.mean()]*2,color='#555',lw=0.7,ls=(0,(3,2)),zorder=2); ax.text(2.35,xc.mean()+0.01,'controls',fontsize=FONT['micro_small'],color='#555',va='bottom',ha='right'); ax.errorbar(XS,mu,yerr=se,color=col,lw=1.5,marker='o',ms=3.2,capsize=1.6,zorder=4)
    ax.set_xlim(-0.5,2.5); ax.set_ylim(-0.42,0.62); ax.set_xticks(XS); ax.set_xticklabels(['Baseline','Day 7','Month 3'],fontsize=FONT['tick']); ax.tick_params(axis='x',length=2,pad=1); ax.spines[['top','right']].set_visible(False)
    ax.set_title(lab,fontsize=FONT['annotation'],pad=2,color=col if j==0 else '#222',fontweight='bold' if j==0 else 'normal')
    if j: ax.set_yticklabels([]); ax.tick_params(axis='y',length=0); ax.spines['left'].set_visible(False)
    else: ax.set_ylabel('NAc coupling (Fisher $z$)',fontsize=FONT['axis_label']); ax.tick_params(axis='y',labelsize=FONT['tick'],width=0.6,length=2); ax.text(0.97,0.03,f"q = {q['Default']:.3f}",transform=ax.transAxes,ha='right',va='bottom',fontsize=FONT['micro'],color='#222')
    p7,p3=wilcoxon(x[0],x[1]).pvalue,wilcoxon(x[0],x[2]).pvalue; print(f'{lab:17s} controls {xc.mean():.3f} | {mu.round(3)} | d7 p={p7:.4f} m3 p={p3:.4f} | decreased at d7: {(x[1]<x[0]).sum()}/15')
    if p7<0.05: ax.plot([0,0,1,1],[0.48,0.50,0.50,0.48],color='#333',lw=0.6); ax.text(0.5,0.50,sig(p7),ha='center',va='bottom',fontsize=FONT['micro'])
    if p3<0.05: ax.plot([0,0,2,2],[0.54,0.56,0.56,0.54],color='#333',lw=0.6); ax.text(1,0.56,sig(p3),ha='center',va='bottom',fontsize=FONT['micro'])
save(fig,'Fig4d_dmn_roi_v2')
# ------------------------------------------------------------------ voxelwise change inside the DMN regions
R='nas/rsFC'; net=nib.load(f'{R}/networks.nii'); A=net.get_fdata()[...,:4]; names=['MPFC','LP l','LP r','PCC']
ld=lambda s:np.array([nib.load(f).get_fdata() for f in sorted(glob.glob(f'{R}/individualrs/{s}/BETA_*.nii'))]); X0,X7,X3=ld('pre'),ld('post7d'),ld('post3m'); assert len(X0)==len(X7)==len(X3)==15
union=(A>0).any(-1); VM=0.15; W,H=66.0,42.0; fig=plt.figure(figsize=(W*MM,H*MM))
for c,(Xa,lab) in enumerate([(X7,'Day 7 − baseline'),(X3,'Month 3 − baseline')]):
    D=(Xa-X0).mean(0); Dm=np.where(union,D,0.0); print(lab,'| mean change inside each region:',{n:round(float(D[A[...,k]>0].mean()),3) for k,n in enumerate(names)},'| range',round(float(Dm.min()),3),round(float(Dm.max()),3))
    ax=fig.add_axes([c*0.385,0.035,0.385,0.865])
    disp=plotting.plot_glass_brain(nib.Nifti1Image(Dm.astype(np.float32),net.affine),display_mode='z',axes=ax,annotate=True,plot_abs=False,cmap='RdBu_r',vmin=-VM,vmax=VM,symmetric_cbar=True,colorbar=False,threshold=1e-6,alpha=0.35)
    for cut in disp.axes.values():
        for t in cut.ax.texts: t.set_fontsize(FONT['micro'])
        for ch in cut.ax.get_children():
            if isinstance(ch,(PathPatch,Line2D)):
                try: ch.set_linewidth(0.55); ch.set_edgecolor('#A8A8A8') if isinstance(ch,PathPatch) else ch.set_color('#A8A8A8')
                except Exception: pass
    for k in range(4): disp.add_contours(nib.Nifti1Image((A[...,k]>0).astype(np.float32),net.affine),levels=[0.5],colors='#222',linewidths=0.45)
    fig.text(c*0.385+0.1925,0.985,lab,ha='center',va='top',fontsize=FONT['annotation'])
cax=fig.add_axes([0.785,0.22,0.025,0.48]); cb=fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-VM,VM),cmap='RdBu_r'),cax=cax); cb.set_label('change in NAc coupling\n(Fisher $z$)',fontsize=FONT['micro']); cb.ax.tick_params(labelsize=FONT['micro'],width=0.5,length=2); cb.outline.set_linewidth(0.5); cb.set_ticks([-0.15,0,0.15])
save(fig,'Fig4g_dmn_map')
