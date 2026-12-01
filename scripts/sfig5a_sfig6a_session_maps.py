"""v31 (2026-11-27, SL): overview maps use evenly spaced slices. SFig4b_cue_maps_v5 (Supplementary Fig. 6a): axial z = -16, -2, 12, 26, 40
(14-mm step; was -16, -4, 8, 24, 44). SFig4a_seed_maps_v5 (Supplementary Fig. 5a) keeps z = -8, 8, 24, 40 (16-mm step). Both are drawn with the
display helper of scripts/map_outline.py, like the other map panels. Run:  python scripts/sfig5a_sfig6a_session_maps.py s4a s4b
Map panels for MainFigs v3.0 / SuppFigs v13 (2026-11-25, SL): one L/R orientation mark per figure page, no text below 5 pt,
no subscripts. Same maps, thresholds and geometry as fig45_maps_v3.py, fig4_panels.py (panel c), fig5bc_mtg.py (panel c)
and fig4d_dmn_coupling.py (glass brain). Outputs (mm):
  Fig2e_mud_vs_hc_v4      178 x 24.9  baseline patients vs controls (was Fig 4b); L/R on the coronal slice
  Fig4a_change_maps_v2    178 x 33.6  change after LIFU (was Fig 4c, rendered at 180 mm and scaled to 0.99); L/R on the first coronal slice
  Fig4e_dmn_map_v2         66 x 42    voxelwise change inside the DMN masks, glass brain (was Fig 4g); unchanged except no L/R
  Fig5a_change_maps_v13    92 x 36    cue-reactivity change (was Fig 5b); L/R on the first coronal slice
  SFig4a_seed_maps_v4     178 x 82.2  one-sample seed maps per session (was Fig 4a); L/R on the first coronal slice
  SFig4b_cue_maps_v4      178 x 62.2  one-sample cue maps per session (was Fig 5a); no L/R (same page as SFig4a)"""
import sys, glob, numpy as np, nibabel as nib, matplotlib, warnings; warnings.filterwarnings('ignore')
matplotlib.use('Agg'); from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt, matplotlib as mpl
from matplotlib.patches import PathPatch
from matplotlib.lines import Line2D
from nilearn import plotting, datasets
from helpers.fig_style import apply_base_style, FONT
from map_outline import display_map
apply_base_style(); plt.rcParams['mathtext.default']='regular'; MM=1/25.4; bg=datasets.load_mni152_template(resolution=1); WF=178.0; LAB,CB=6.0,9.5
def save(fig,name): fig.savefig(f'figs/{name}.png',dpi=300,facecolor='white'); fig.savefig(f'figs/{name}.pdf',dpi=600); plt.close(fig); print('saved',name,np.round(fig.get_size_inches()*25.4,1))
class LR:                       # keeps the L/R labels of the first slice that has them, removes all later ones
    def __init__(s,keep=True): s.keep=keep
    def __call__(s,disp,size):
        for cut in disp.axes.values():
            lr=[t for t in cut.ax.texts if t.get_text() in ('L','R')]
            for t in cut.ax.texts: t.set_fontsize(size)
            if lr and s.keep: s.keep=False
            else:
                for t in lr: t.remove()
class Frame:
    def __init__(s,H0,xcb,CB=CB):
        s.Wv=(WF-LAB-CB)/(xcb-0.075); s.xL=0.075-LAB/s.Wv; s.span=WF/s.Wv; s.H=H0*s.Wv/180.0; s.fig=plt.figure(figsize=(WF*MM,s.H*MM))
    def tx(s,x): return (x-s.xL)/s.span
    def ax(s,x,y,w,h): a=s.fig.add_axes([s.tx(x),y,w/s.span,h]); a.axis('off'); return a
_cache={}
def DISP(img):
    k=img.get_filename()
    if k not in _cache: _cache[k]=display_map(img)
    return _cache[k]
def row(F,img,y0,h,cuts,widths,vmax,label,cmap,sym,lr):
    x=0.085
    for (mode,cc),w in zip(cuts,widths):
        d=plotting.plot_stat_map(DISP(img),bg_img=bg,display_mode=mode,cut_coords=cc,threshold=1e-6,vmax=vmax,cmap=cmap,axes=F.ax(x,y0,w,h),colorbar=False,annotate=True,draw_cross=False,symmetric_cbar=sym,black_bg=False)
        lr(d,FONT['micro']); x+=w+0.01
    F.fig.text(F.tx(0.075),y0+h/2,label,rotation=90,ha='right',va='center',fontsize=FONT['annotation'],fontweight='bold')
def cbar(F,x,y,h,lo,hi,cmap,label):
    cax=F.fig.add_axes([F.tx(x),y,2.4/WF,h]); cb=F.fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(lo,hi),cmap=cmap),cax=cax); cb.set_label(label,fontsize=FONT['micro']); cb.ax.tick_params(labelsize=FONT['micro'],width=0.5,length=2); cb.outline.set_linewidth(0.4)
W3=[0.115,0.115,0.46]; which=sys.argv[1:] or ['2e','s4a','s4b','4a','5a','4e']
if 's4a' in which:
    F=Frame(66,0.80,CB=11.8); lr=LR()
    for r,(tag,lab) in enumerate([('HC15','Controls\n(n = 15)'),('pre','Baseline'),('d7','Day 7'),('m3','Month 3')]):
        row(F,nib.load(f'maps/rsfc_{tag}_signed_fwe.nii.gz'),0.72-r*0.232,0.21,[('x',[-6]),('y',[12]),('z',[-8,8,24,40])],W3,12,lab,'cold_hot',True,lr)
    cbar(F,0.80,0.72+0.21*0.15,0.21*0.7,-12,12,'cold_hot','t (one-sample)')
    F.fig.text(F.tx(0.085),0.995,'NAc seed connectivity, voxel p < 0.001, cluster FWE p < 0.05 (warm, positive coupling; cool, negative)',fontsize=FONT['micro'],color='#333',va='top'); save(F.fig,'SFig4a_seed_maps_v5')
if '2e' in which:
    F=Frame(20,0.80,CB=11.8); row(F,nib.load('maps/rsfc_MUDvsHC_signed_fwe.nii.gz'),0.06,0.76,[('x',[-4]),('y',[20]),('z',[-12,-2,12,34])],W3,7,'Patients vs\ncontrols','cold_hot',True,LR())
    cbar(F,0.80,0.06+0.76*0.15,0.76*0.7,-7,7,'cold_hot','t (two-sample)')
    F.fig.text(F.tx(0.085),0.995,'NAc seed connectivity at baseline, patients vs controls (n = 15 vs 15), cool = lower coupling in patients',fontsize=FONT['micro'],color='#333',va='top'); save(F.fig,'Fig2e_mud_vs_hc_v4')
if 's4b' in which:
    F=Frame(52,0.83); lr=LR(keep=False)
    for r,(tag,lab) in enumerate([('pre','Baseline'),('d7','Day 7'),('m3','Month 3')]):
        row(F,nib.load(f'maps/fdcr_{tag}_methgtneu_fwe.nii.gz'),0.66-r*0.31,0.28,[('x',[6]),('z',[-16,-2,12,26,40])],[0.115,0.60],10,lab,'hot',False,lr)
    cbar(F,0.83,0.70,0.22,0,10,'hot','t (one-sample)')
    F.fig.text(F.tx(0.085),0.995,'Methamphetamine > neutral cues, voxel p < 0.001, cluster FWE p < 0.05 (n = 15 at each session)',fontsize=FONT['micro'],color='#333',va='top'); save(F.fig,'SFig4b_cue_maps_v5')
if '4a' in which:
    cols=[('pre_vs_d7',[54,-66,20],'R angular gyrus','day 7 < baseline, 172 voxels, FWE p < 0.001'),
          ('pre_vs_m3',[28,12,-2],'R putamen','month 3 > baseline, 98 voxels, FWE p = 0.024'),
          ('pre_vs_m3',[-26,-48,-4],'L lingual gyrus','month 3 > baseline, 87 voxels, FWE p = 0.042')]
    fig=plt.figure(figsize=(178*MM,33.6*MM)); lr=LR()
    for j,(tag,cc,title,sub) in enumerate(cols):
        ax=fig.add_axes([0.015+j*0.31,0.02,0.275,0.76]); ax.axis('off')
        d=plotting.plot_stat_map(nib.load(f'maps/rsfc_{tag}_signed_fwe_cdt001.nii.gz'),bg_img=bg,display_mode='yz',cut_coords=(cc[1],cc[2]),threshold=1e-6,vmax=8,cmap='cold_hot',axes=ax,colorbar=False,annotate=True,draw_cross=False,symmetric_cbar=True,black_bg=False)
        lr(d,FONT['micro'])
        for cut in d.axes.values(): cut.ax.plot(cc[0],cc[2] if cut.direction=='y' else cc[1],marker='o',ms=9,mfc='none',mec='#111',mew=0.6,transform=cut.ax.transData)
        fig.text(0.015+j*0.31+0.1375,0.985,title,ha='center',va='top',fontsize=FONT['annotation'],fontweight='bold'); fig.text(0.015+j*0.31+0.1375,0.885,sub,ha='center',va='top',fontsize=FONT['micro'],color='#333')
    cax=fig.add_axes([0.945,0.22,0.012,0.5]); cb=fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-8,8),cmap='cold_hot'),cax=cax); cb.set_label('t (paired)',fontsize=FONT['micro']); cb.ax.tick_params(labelsize=FONT['micro'],width=0.5,length=2); cb.outline.set_linewidth(0.4)
    save(fig,'Fig4a_change_maps_v2')
if '5a' in which:
    d7=nib.load('maps/fdcr_pre_vs_d7_signed_fwe.nii.gz'); d73=nib.load('maps/fdcr_d7_vs_m3_signed_fwe.nii.gz')
    W,H=92,36; fig=plt.figure(figsize=(W*MM,H*MM)); MAPW,MAPH,X0,GAP,YB=40.5,23.0,0.0,1.5,6.5; lr=LR()
    for j,(img,title,sub) in enumerate([(d7,'Day 7 vs baseline','decrease, 116 voxels, FWE p = 0.024'),(d73,'Month 3 vs day 7','increase, 291 voxels, FWE p < 0.001')]):
        x0=X0+j*(MAPW+GAP); ax=fig.add_axes([x0/W,YB/H,MAPW/W,MAPH/H]); ax.axis('off')
        d=plotting.plot_stat_map(img,bg_img=bg,display_mode='yz',cut_coords=(-22,-16),threshold=1e-6,vmax=7,cmap='cold_hot',axes=ax,colorbar=False,annotate=True,draw_cross=False,black_bg=False,symmetric_cbar=True)
        lr(d,FONT['micro'])
        for cut in d.axes.values(): cut.ax.plot(56,-16 if cut.direction=='y' else -22,marker='o',ms=7,mfc='none',mec='#111',mew=0.6)
        xc=(x0+MAPW/2)/W
        fig.text(xc,1-1.0/H,title,ha='center',va='top',fontsize=FONT['annotation'],fontweight='bold'); fig.text(xc,1-4.6/H,sub,ha='center',va='top',fontsize=FONT['micro'],color='#333')
    cax=fig.add_axes([(2*MAPW+GAP+2.2)/W,11.0/H,1.4/W,14.0/H]); cb=fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-7,7),cmap='cold_hot'),cax=cax)
    cb.set_label('t (paired)',fontsize=FONT['micro'],labelpad=1.5); cb.set_ticks([-7,0,7]); cb.ax.tick_params(labelsize=FONT['micro'],width=0.5,length=1.5,pad=1); cb.outline.set_linewidth(0.4)
    save(fig,'Fig5a_change_maps_v13')
if '4e' in which:
    R='nas/rsFC'; net=nib.load(f'{R}/networks.nii'); A=net.get_fdata()[...,:4]
    ld=lambda s:np.array([nib.load(f).get_fdata() for f in sorted(glob.glob(f'{R}/individualrs/{s}/BETA_*.nii'))]); X0,X7,X3=ld('pre'),ld('post7d'),ld('post3m'); assert len(X0)==len(X7)==len(X3)==15
    union=(A>0).any(-1); VM=0.15; W,H=66.0,42.0; fig=plt.figure(figsize=(W*MM,H*MM)); lr=LR(keep=False)
    for c,(Xa,lab) in enumerate([(X7,'Day 7 − baseline'),(X3,'Month 3 − baseline')]):
        D=(Xa-X0).mean(0); Dm=np.where(union,D,0.0); ax=fig.add_axes([c*0.385,0.035,0.385,0.865])
        disp=plotting.plot_glass_brain(nib.Nifti1Image(Dm.astype(np.float32),net.affine),display_mode='z',axes=ax,annotate=True,plot_abs=False,cmap='RdBu_r',vmin=-VM,vmax=VM,symmetric_cbar=True,colorbar=False,threshold=1e-6,alpha=0.35)
        lr(disp,FONT['micro'])
        for cut in disp.axes.values():
            for ch in cut.ax.get_children():
                if isinstance(ch,(PathPatch,Line2D)):
                    try: ch.set_linewidth(0.55); ch.set_edgecolor('#A8A8A8') if isinstance(ch,PathPatch) else ch.set_color('#A8A8A8')
                    except Exception: pass
        for k in range(4): disp.add_contours(nib.Nifti1Image((A[...,k]>0).astype(np.float32),net.affine),levels=[0.5],colors='#222',linewidths=0.45)
        fig.text(c*0.385+0.1925,0.985,lab,ha='center',va='top',fontsize=FONT['annotation'])
    cax=fig.add_axes([0.785,0.22,0.025,0.48]); cb=fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-VM,VM),cmap='RdBu_r'),cax=cax); cb.set_label('change in NAc coupling\n(Fisher $z$)',fontsize=FONT['micro']); cb.ax.tick_params(labelsize=FONT['micro'],width=0.5,length=2); cb.outline.set_linewidth(0.5); cb.set_ticks([-0.15,0,0.15])
    save(fig,'Fig4e_dmn_map_v2')
