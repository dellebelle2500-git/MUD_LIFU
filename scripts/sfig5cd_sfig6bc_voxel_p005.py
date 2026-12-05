"""v5 (2026-12-05): the two clusters that the Harvard-Oxford atlas both labels right frontal pole lie in different parts of it, so their
panel titles give the gyrus at the peak (AAL atlas; Brodmann areas in the legends): Supplementary Fig. 5d, peak 14, 70, 14,
'R frontal pole' -> 'R medial superior frontal gyrus'; Supplementary Fig. 6c, peak 42, 50, 6, 'R frontal pole' -> 'R middle frontal gyrus'.
Outputs SFig_rsfc_cdt005_b_v2 and SFig_fdcr_cdt005_b_v3. The cluster table (maps/suppl_cdt005_clusters_v2.csv, Supplementary Table 5) keeps the
Harvard-Oxford labels and composition. Nothing else is changed.
"""
"""v4 (2026-11-28, SL): Supplementary Fig 6c middle title 'L occipital fusiform gyrus' -> 'L occipital pole' (named by the largest region,
Supplementary Table 5: occipital pole 48%, as the right cluster already was). Output SFig_fdcr_cdt005_b_v2.
"""
"""v3 (2026-11-27, SL): the clusters present only at this threshold are marked by smooth outlines of the clusters instead of circles,
as in Fig 4a and Fig 5a (scripts/map_outline.py). Slices, maps, thresholds and all values are unchanged.
v2 (2026-11-27): the map panels refer to their trajectory panels by the new letters after the regrouping of the supplementary figures
(NAc maps: panel d of Supplementary Fig. 5; cue-reactivity maps: panel c of Supplementary Fig. 6). Nothing else is changed.
Supplementary figures: CDT p<0.005 (threshold of Rezai et al. 2025), cluster FWE p<0.05 versions of the Fig 4 / Fig 5 contrast maps.
Individual panels at final physical size (PNG 300 dpi + PDF), same drawing conventions as fig4_panels.py / sfig6d_roi_cue_reactivity.py.
    SFig_rsfc_cdt005_a  NAc seed connectivity: patients vs controls (baseline), day 7 vs baseline, month 3 vs baseline (month 3 vs day 7: no cluster)
    SFig_rsfc_cdt005_b  cluster-mean trajectories of the clusters present only at this threshold: PCC, L putamen, dACC, R frontal pole (control mean dashed)
    SFig_fdcr_cdt005_a  cue reactivity: day 7 vs baseline, month 3 vs day 7 (baseline vs month 3: no cluster)
    SFig_fdcr_cdt005_b  trajectories of the clusters present only at this threshold: R frontal pole, L occipital fusiform, R occipital pole
Inputs: maps/*_signed_fwe_cdt005.nii.gz (twotier_demo.py + this script), maps/HC15_mean.nii.gz, maps/conn_subject_mapping.csv, nas/rsFC/individualrs, nas/FDCR/contrast_maps.
Outputs: figs/SFig_*_cdt005_*.png/pdf, maps/cdt005_extra_cluster_means_long.csv, maps/suppl_cdt005_clusters_v2.csv."""
import sys, glob, re, numpy as np, pandas as pd, nibabel as nib, matplotlib, warnings; warnings.filterwarnings('ignore')
matplotlib.use('Agg'); from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt, matplotlib as mpl
from nilearn import plotting, datasets
from scipy import stats, ndimage
from helpers.fig_style import apply_base_style, FONT
from thresh_maps import fwe_threshold_map
from clusters import Atlas
from map_outline import display_map, outline
apply_base_style(); plt.rcParams['mathtext.default']='regular'
bg=datasets.load_mni152_template(resolution=1); S18=ndimage.generate_binary_structure(3,2); A=Atlas()
TP=['baseline','7d','3m']; TPL=['Baseline','Day 7','Month 3']; x3=np.arange(3); tcrit=stats.t.ppf(0.975,14)
fmt=lambda p:'< 0.001' if p<0.001 else f'= {p:.3f}'
def save(fig,name): fig.savefig(f'figs/{name}.png',dpi=300,facecolor='white'); fig.savefig(f'figs/{name}.pdf',dpi=600); plt.close(fig); print('saved',name)
def shrink_annot(disp):
    for cut in disp.axes.values():
        for t in cut.ax.texts: t.set_fontsize(FONT['micro_small'])
# ------------------------------------------------------------ maps missing from twotier_demo.py (two-sample; the two contrasts without clusters)
R='nas/rsFC/spm_2nd_level_251215'; F='nas/FDCR/fifteen_subjects'
def signed_cdt005(tag,d,pos_con):
    """pos_con: 1-based index of the contrast whose clusters are drawn positive (patients > controls; increase)."""
    spm=glob.glob(f'{d}/**/SPM.mat',recursive=True)[0]; base=spm.rsplit('/',1)[0]; neg_con=3-pos_con
    P,_,_=fwe_threshold_map(f'{base}/spmT_000{pos_con}.nii',spm,pos_con-1,0.005); N,_,_=fwe_threshold_map(f'{base}/spmT_000{neg_con}.nii',spm,neg_con-1,0.005)
    P=np.asarray(P.dataobj); N=np.asarray(N.dataobj); out=np.where(P>0,P,np.where(N>0,-N,0)); aff=nib.load(f'{base}/spmT_0001.nii').affine
    nib.save(nib.Nifti1Image(out,aff),f'maps/{tag}_signed_fwe_cdt005.nii.gz'); return out,aff
for tag,d,pc in [('rsfc_MUDvsHC',f'{R}/05_pre_FUS_vs_normal15male_subjects_two_sample',1),('rsfc_d7_vs_m3',f'{R}/03_post_7days_vs_post_3M_paired',2),('fdcr_pre_vs_m3',f'{F}/paired_pre_vs_post3M',2)]:
    out,_=signed_cdt005(tag,d,pc); print(tag,'CDT 0.005 voxels: positive',int((out>0).sum()),'negative',int((out<0).sum()))
# ------------------------------------------------------------ cluster inventory (all contrasts) -> suppl table v2
from rft import SPMModel
def inventory(tag,d,pos_con,modality,contrast,pos_name,neg_name):
    """clusters of the signed CDT 0.005 map with cluster FWE p (RFT, from the SPM.mat) and overlap with the CDT 0.001 clusters."""
    spm=glob.glob(f'{d}/**/SPM.mat',recursive=True)[0]; M=SPMModel(spm)
    img=nib.load(f'maps/{tag}_signed_fwe_cdt005.nii.gz'); dd=np.asarray(img.dataobj); rows=[]
    f1=f'maps/{tag}_signed_fwe_cdt001.nii.gz' if tag!='rsfc_MUDvsHC' else 'maps/rsfc_MUDvsHC_signed_fwe.nii.gz'
    import os; d1=np.asarray(nib.load(f1).dataobj) if os.path.exists(f1) else np.zeros_like(dd)   # contrasts without a CDT 0.001 map have no cluster there
    for sgn,name,ci in [(1,pos_name,pos_con-1),(-1,neg_name,2-pos_con)]:
        lab,n=ndimage.label(sgn*dd>0,structure=S18)
        for c in range(1,n+1):
            m=lab==c; pk=np.unravel_index(np.argmax(np.where(m,sgn*dd,-np.inf)),dd.shape); xyz=nib.affines.apply_affine(img.affine,pk)
            rows.append(dict(modality=modality,contrast=contrast,direction=name,k=int(m.sum()),p_FWE=round(float(M.cluster_p(int(m.sum()),0.005,ci)[0]),3),peak_t=round(float(abs(dd[pk])),2),
                             x=int(round(xyz[0])),y=int(round(xyz[1])),z=int(round(xyz[2])),label=A.label_at_mni(tuple(xyz)),composition=A.composition(nib.Nifti1Image(m.astype(np.uint8),img.affine),topn=2),
                             overlaps_cdt001_cluster=bool(((sgn*d1>0)&m).any()),mask=m))
    return sorted(rows,key=lambda r:(r['direction']!=pos_name,-r['k']))
inv=[]
inv+=inventory('rsfc_MUDvsHC',f'{R}/05_pre_FUS_vs_normal15male_subjects_two_sample',1,'RSFC','patients vs controls (baseline)','higher in patients','lower in patients')
inv+=inventory('rsfc_pre_vs_d7',f'{R}/01_pre_FUS_vs_post_7days_paired',2,'RSFC','day 7 vs baseline','increase','decrease')
inv+=inventory('rsfc_pre_vs_m3',f'{R}/02_pre_FUS_vs_post_3M_paired',2,'RSFC','month 3 vs baseline','increase','decrease')
inv+=inventory('rsfc_d7_vs_m3',f'{R}/03_post_7days_vs_post_3M_paired',2,'RSFC','month 3 vs day 7','increase','decrease')
inv+=inventory('fdcr_pre_vs_d7',f'{F}/paired_pre_vs_post7days',2,'FDCR','day 7 vs baseline','increase','decrease')
inv+=inventory('fdcr_pre_vs_m3',f'{F}/paired_pre_vs_post3M',2,'FDCR','month 3 vs baseline','increase','decrease')
inv+=inventory('fdcr_d7_vs_m3',f'{F}/paired_post7d_vs_post3M',2,'FDCR','month 3 vs day 7','increase','decrease')
tab=pd.DataFrame([{k:v for k,v in r.items() if k!='mask'} for r in inv])
wm=tab.composition.isna()|tab.composition.str.endswith(' 0%',na=False); tab.loc[wm,'label']='white matter (outside the grey-matter atlas)'; tab.loc[wm,'composition']=''   # the three 'higher in patients' clusters lie in the centrum semiovale
tab.to_csv('maps/suppl_cdt005_clusters_v2.csv',index=False); pd.set_option('display.width',250); print(tab.drop(columns=['composition']).to_string(index=False))
# ------------------------------------------------------------ helpers shared with fig4_panels.py
def stat_row(fig,img,y0,h,cuts,vmax,label,colorbar=False,cbar_label='t',masks=()):
    """one row: sagittal | coronal | 4 axials; masks = cluster masks (2-mm grid of img) outlined on every slice that crosses them."""
    x=0.085; widths=[0.115,0.115,0.46]; D=display_map(img)
    for (mode,cc),w in zip(cuts,widths):
        ax=fig.add_axes([x,y0,w,h]); ax.axis('off')
        d=plotting.plot_stat_map(D,bg_img=bg,display_mode=mode,cut_coords=cc,threshold=1e-6,vmax=vmax,cmap='cold_hot',axes=ax,colorbar=False,annotate=True,draw_cross=False,symmetric_cbar=True,black_bg=False)
        shrink_annot(d)
        for m in masks: outline(d,m,img.affine)
        x+=w+0.01
    fig.text(0.075,y0+h/2,label,rotation=90,ha='right',va='center',fontsize=FONT['annotation'],fontweight='bold')
    if colorbar:
        cax=fig.add_axes([x+0.005,y0+h*0.15,0.012,h*0.7])
        cb=fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-vmax,vmax),cmap='cold_hot'),cax=cax); cb.set_label(cbar_label,fontsize=FONT['micro']); cb.ax.tick_params(labelsize=FONT['micro_small'],width=0.5,length=2); cb.outline.set_linewidth(0.4)
def traj_panel(ax,w,title,sub,ylab,hc=None,ylim=None,stats_pos='right'):
    for _,r in w.iterrows(): ax.plot(x3,r.values,color='#CDD1D5',lw=0.6,zorder=2)
    ax.errorbar(x3,w.mean().values,yerr=w.sem().values*tcrit,color='#B2182B',lw=1.5,marker='o',ms=3.2,capsize=1.8,zorder=3); ax.axhline(0,color='k',lw=0.4)
    if hc is not None: ax.axhline(hc,color='#777',lw=1.0,ls='--',zorder=1); ax.text(-0.25,hc,'controls',fontsize=FONT['micro_small'],color='#777',va='bottom',ha='left')
    p7=stats.ttest_rel(w['7d'],w['baseline']).pvalue; p3=stats.ttest_rel(w['3m'],w['baseline']).pvalue; p73=stats.ttest_rel(w['3m'],w['7d']).pvalue
    print(f'   {title}: p7={p7:.4f} p3={p3:.4f} p73={p73:.4f}')
    ha,xx=('right',0.98) if stats_pos=='right' else ('left',0.02)
    shown=[t for t,p in [(f'day 7 vs baseline p {fmt(p7)}',p7),(f'month 3 vs baseline p {fmt(p3)}',p3),(f'month 3 vs day 7 p {fmt(p73)}',p73)] if p<0.05]   # in-panel statistics: p < 0.05 only (SL, 2026-11-19); all values are in the legend
    ax.text(xx,0.03,'\n'.join(shown),transform=ax.transAxes,fontsize=FONT['micro_small'],va='bottom',ha=ha,color='#333',linespacing=1.25)
    ax.set_xticks(x3); ax.set_xticklabels(TPL,fontsize=FONT['tick']); ax.set_xlim(-0.3,2.3); ax.tick_params(axis='y',labelsize=FONT['tick']); ax.spines[['top','right']].set_visible(False)
    if ylim: ax.set_ylim(*ylim)
    ax.set_title(title,fontsize=FONT['annotation'],loc='left',pad=15); ax.text(0,1.02,sub,transform=ax.transAxes,fontsize=FONT['micro_small'],color='#333',va='bottom',ha='left',linespacing=1.2)
    if ylab: ax.set_ylabel(ylab,fontsize=FONT['axis_label'])
    return w.mean().values,p7,p3,p73
# per-patient cluster means
mp=pd.read_csv('maps/conn_subject_mapping.csv'); tpdir={'baseline':'pre','7d':'post7d','3m':'post3m'}; hc15=np.asarray(nib.load('maps/HC15_mean.nii.gz').dataobj,float)
def traj_rsfc(mask):
    r=[(s.subject,s.timepoint,np.nanmean(np.asarray(nib.load(f"nas/rsFC/individualrs/{tpdir[s.timepoint]}/{s.beta_file}").dataobj,float)[mask])) for _,s in mp.iterrows()]
    return pd.DataFrame(r,columns=['subject','tp','v']).pivot(index='subject',columns='tp',values='v')[TP]
def traj_fdcr(mask):
    r=[]
    for f in sorted(glob.glob('nas/FDCR/contrast_maps/sub_*_con_0001.nii')):
        m=re.search(r'sub_(\d+)_(pre|post7d|post3m)_',f); r.append((int(m.group(1)),{'pre':'baseline','post7d':'7d','post3m':'3m'}[m.group(2)],np.nanmean(np.asarray(nib.load(f).dataobj,float)[mask])))
    return pd.DataFrame(r,columns=['subject','tp','v']).pivot(index='subject',columns='tp',values='v')[TP]
def find(modality,contrast,k): return next(r for r in inv if r['modality']==modality and r['contrast']==contrast and r['k']==k)
long_rows=[]
# ============================================================ RS-FC a: three rows of maps
extra_rsfc=[('PCC',find('RSFC','day 7 vs baseline',319),'Posterior cingulate','day 7 < baseline; 319 voxels, p$_{FWE}$ = 0.002\npeak −12, −38, 40'),
            ('Putamen_L',find('RSFC','month 3 vs baseline',395),'L putamen','month 3 > baseline; 395 voxels, p$_{FWE}$ = 0.001\npeak −26, 14, 8'),
            ('dACC',find('RSFC','month 3 vs baseline',297),'Dorsal anterior cingulate','month 3 > baseline; 297 voxels, p$_{FWE}$ = 0.008\npeak 14, 30, 14'),
            ('FP_R',find('RSFC','month 3 vs baseline',228),'R medial superior frontal gyrus','month 3 < baseline; 228 voxels, p$_{FWE}$ = 0.036\npeak 14, 70, 14')]
marks_d7=[c['mask'] for _,c,_,_ in extra_rsfc if c['contrast']=='day 7 vs baseline']; marks_m3=[c['mask'] for _,c,_,_ in extra_rsfc if c['contrast']=='month 3 vs baseline']
fig=plt.figure(figsize=(180/25.4,55/25.4))
rows=[('rsfc_MUDvsHC','Patients vs\ncontrols',[('x',[-4]),('y',[20]),('z',[-12,-2,12,34])],7,[]),
      ('rsfc_pre_vs_d7','Day 7 vs\nbaseline',[('x',[-12]),('y',[-50]),('z',[20,32,40,48])],8,marks_d7),
      ('rsfc_pre_vs_m3','Month 3 vs\nbaseline',[('x',[12]),('y',[12]),('z',[-8,2,14,30])],8,marks_m3)]
for r,(tag,lab,cuts,vmax,marks) in enumerate(rows):
    stat_row(fig,nib.load(f'maps/{tag}_signed_fwe_cdt005.nii.gz'),0.615-r*0.29,0.26,cuts,vmax,lab,colorbar=(r==0),cbar_label='t',masks=marks)
fig.text(0.085,0.995,'NAc seed connectivity at voxel p < 0.005, cluster FWE p < 0.05 (threshold of Rezai et al. 2025); month 3 vs day 7: no cluster',fontsize=FONT['micro'],color='#333',va='top')
fig.text(0.085,0.958,'top: two-sample t, cool = lower coupling in patients than controls; middle and bottom: paired t, warm = increase, cool = decrease; outlines: clusters absent at voxel p < 0.001 (panel d)',fontsize=FONT['micro'],color='#333',va='top')
save(fig,'SFig_rsfc_cdt005_a_v3')
# ============================================================ RS-FC b: trajectories of the four clusters present only at this threshold
fig=plt.figure(figsize=(180/25.4,42/25.4))
for j,(key,c,title,sub) in enumerate(extra_rsfc):
    ax=fig.add_axes([0.06+j*0.24,0.16,0.185,0.62]); w=traj_rsfc(c['mask']); hc=float(np.nanmean(hc15[c['mask']]))
    m,p7,p3,p73=traj_panel(ax,w,title,sub,'NAc coupling (Fisher $z$)' if j==0 else '',hc=hc,ylim=(-0.32,0.45))
    for s,r in w.iterrows():
        for t in TP: long_rows.append(dict(modality='RSFC',cluster=key,subject=s,timepoint=t,value=r[t]))
    print(f'  RSFC {key}: means {m.round(3)}, HC {hc:.3f}; p7={p7:.4f} p3={p3:.4f} p73={p73:.4f}')
save(fig,'SFig_rsfc_cdt005_b_v2')
# ============================================================ FDCR a: two rows of maps
extra_fdcr=[('FP_R',find('FDCR','month 3 vs day 7',314),'R middle frontal gyrus','month 3 > day 7; 314 voxels, p$_{FWE}$ = 0.023\npeak 42, 50, 6'),
            ('OFusG_L',find('FDCR','month 3 vs day 7',312),'L occipital pole','month 3 > day 7; 312 voxels, p$_{FWE}$ = 0.023\npeak −24, −86, −12'),
            ('OP_R',find('FDCR','month 3 vs day 7',287),'R occipital pole','month 3 > day 7; 287 voxels, p$_{FWE}$ = 0.035\npeak 26, −84, −4')]
marks=[c['mask'] for key,c,_,_ in extra_fdcr]
fig=plt.figure(figsize=(180/25.4,39/25.4))
rows=[('fdcr_pre_vs_d7','Day 7 vs\nbaseline',[('x',[56]),('y',[-22]),('z',[-18,-8,0,6])],7,[]),
      ('fdcr_d7_vs_m3','Month 3 vs\nday 7',[('x',[26]),('y',[-20]),('z',[-18,-8,0,6])],7,marks)]
for r,(tag,lab,cuts,vmax,mk) in enumerate(rows):
    stat_row(fig,nib.load(f'maps/{tag}_signed_fwe_cdt005.nii.gz'),0.46-r*0.42,0.38,cuts,vmax,lab,colorbar=(r==0),cbar_label='t (paired)',masks=mk)
fig.text(0.085,0.995,'Cue reactivity (methamphetamine > neutral) at voxel p < 0.005, cluster FWE p < 0.05 (threshold of Rezai et al. 2025); baseline vs month 3: no cluster',fontsize=FONT['micro'],color='#333',va='top')
fig.text(0.085,0.945,'paired t, warm = increase, cool = decrease; outlines: clusters absent at voxel p < 0.001 (panel c)',fontsize=FONT['micro'],color='#333',va='top')
save(fig,'SFig_fdcr_cdt005_a_v3')
# ============================================================ FDCR b: trajectories
fig=plt.figure(figsize=(180/25.4,42/25.4))
for j,(key,c,title,sub) in enumerate(extra_fdcr):
    ax=fig.add_axes([0.07+j*0.32,0.16,0.25,0.62]); w=traj_fdcr(c['mask'])
    m,p7,p3,p73=traj_panel(ax,w,title,sub,'Cue reactivity (β, meth − neutral)' if j==0 else '',ylim=(-1.0,2.25),stats_pos='left')
    for s,r in w.iterrows():
        for t in TP: long_rows.append(dict(modality='FDCR',cluster=key,subject=s,timepoint=t,value=r[t]))
    print(f'  FDCR {key}: means {m.round(3)}; p7={p7:.4f} p3={p3:.4f} p73={p73:.4f}')
save(fig,'SFig_fdcr_cdt005_b_v3')
pd.DataFrame(long_rows).to_csv('maps/cdt005_extra_cluster_means_long.csv',index=False); print('wrote maps/cdt005_extra_cluster_means_long.csv')
