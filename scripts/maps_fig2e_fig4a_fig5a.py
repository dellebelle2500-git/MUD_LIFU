"""Main-figure map panels with smooth cluster outlines (2026-11-27, SL).
  Fig2e_mud_vs_hc_v5     178 x 33.6 mm  baseline patients vs controls. Instead of the six fixed slices of v4, two groups in the format of Fig 4a:
                                        the anterior cingulate-medial prefrontal cluster on the sagittal and axial planes where it is largest, and the
                                        two orbitofrontal-putamen-temporal pole clusters on the coronal and axial planes where the pair is largest, plus the axial plane z = -2
                                        at the level of the putamen (the same slice as the R putamen group of Fig 4a).
                                        The three largest clusters are outlined.
  Fig4a_change_maps_v3   178 x 33.6 mm  as v2, the circles at the peaks replaced by outlines of the three clusters
  Fig5a_change_maps_v14   92 x 36 mm    as v13, the circles replaced by outlines of the MTG clusters
Maps, thresholds and colour scales are those of fig4e_dmn_change_map.py. For display the thresholded 2-mm map is brought to the 1-mm grid of the
background: the cluster mask is interpolated linearly and smoothed (Gaussian, sigma 1 mm), its 0.5 level is the outline, and the t values are
smoothed inside the mask only (normalised convolution), so that the coloured area ends at the outline. Cluster extents and voxel counts
in the text and tables come from the 2-mm maps and are unchanged.
    python scripts/maps_fig2e_fig4a_fig5a.py [2e] [4a] [5a]"""
import sys, numpy as np, nibabel as nib, matplotlib, warnings; warnings.filterwarnings('ignore')
matplotlib.use('Agg'); from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt, matplotlib as mpl
from scipy import ndimage as ndi
from nilearn import plotting, datasets, image
from helpers.fig_style import apply_base_style, FONT
apply_base_style(); plt.rcParams['mathtext.default']='regular'; MM=1/25.4; bg=datasets.load_mni152_template(resolution=1)
SIG=1.0; OUT=dict(colors='#111111',linewidths=0.55)
def save(fig,name): fig.savefig(f'figs/{name}.png',dpi=600,facecolor='white'); fig.savefig(f'figs/{name}.pdf',dpi=600); plt.close(fig); print('saved',name,np.round(fig.get_size_inches()*25.4,1))
def lr_once(state,disp,size):
    for cut in disp.axes.values():
        lr=[t for t in cut.ax.texts if t.get_text() in ('L','R')]
        for t in cut.ax.texts: t.set_fontsize(size)
        if lr and state['keep']: state['keep']=False
        else:
            for t in lr: t.remove()
def clusters(img):
    """signed thresholded map -> list of (size, sign, boolean mask) sorted by size, 26-connectivity as in the cluster tables"""
    d=img.get_fdata(); out=[]
    for s in (-1,1):
        lab,n=ndi.label(d*s>0,structure=np.ones((3,3,3)))
        out+=[(int((lab==i).sum()),s,lab==i) for i in range(1,n+1)]
    return sorted(out,key=lambda c:-c[0])
def to_bg(arr,ref): return image.resample_to_img(nib.Nifti1Image(arr.astype(np.float32),ref.affine),bg,interpolation='linear',force_resample=True,copy_header=True).get_fdata()
def smooth_mask(mask,ref): return ndi.gaussian_filter(to_bg(mask,ref),SIG)
def display_map(img):
    """1-mm display version of a thresholded map: t smoothed within each sign's mask, zero outside the smoothed mask"""
    d=img.get_fdata(); out=np.zeros(bg.shape,np.float32)
    for s in (-1,1):
        m=(d*s>0)
        if not m.any(): continue
        M=to_bg(m,img); T=to_bg(np.where(m,d,0.0),img); Ms=ndi.gaussian_filter(M,SIG); Ts=ndi.gaussian_filter(T,SIG)
        out=np.where(Ms>=0.5,Ts/np.maximum(Ms,1e-3),out)
    return nib.Nifti1Image(out,bg.affine)
def outline(disp,mask,ref): disp.add_contours(nib.Nifti1Image(smooth_mask(mask,ref).astype(np.float32),bg.affine),levels=[0.5],**OUT)
def cluster_at(cl,img,xyz):
    ijk=np.round(np.linalg.inv(img.affine)@np.r_[xyz,1])[:3].astype(int); hit=[c for c in cl if c[2][tuple(ijk)]]; assert len(hit)==1,(xyz,len(hit)); return hit[0]
def cb(fig,rect,lo,hi,label,ticks=None):
    cax=fig.add_axes(rect); c=fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(lo,hi),cmap='cold_hot'),cax=cax); c.set_label(label,fontsize=FONT['micro'])
    if ticks is not None: c.set_ticks(ticks)
    c.ax.tick_params(labelsize=FONT['micro'],width=0.5,length=2); c.outline.set_linewidth(0.4)
which=sys.argv[1:] or ['2e','4a','5a']
if '2e' in which:
    img=nib.load('maps/rsfc_MUDvsHC_signed_fwe.nii.gz'); cl=clusters(img); big=cl[:3]; assert [c[0] for c in big]==[4969,2311,1907] and all(c[1]==-1 for c in big)
    A=img.affine; d=img.get_fdata()
    def best(masks,ax):
        c=sum(m.sum(axis=tuple(a for a in range(3) if a!=ax)) for m in masks); i=int(np.argmax(c)); v=[0,0,0,1]; v[ax]=i; return int((A@v)[ax]),int(c[i])
    x1,nx=best([big[0][2]],0); z1,nz1=best([big[0][2]],2); y2,ny=best([big[1][2],big[2][2]],1); z2,nz2=best([big[1][2],big[2][2]],2)
    print(f'  2e planes: cluster 1 sagittal x={x1} ({nx} voxels), axial z={z1} ({nz1}); clusters 2+3 coronal y={y2} ({ny}), axial z={z2} ({nz2})')
    ZP=-2                                   # putamen level, the axial slice of the R putamen group in Fig 4a (the planes of largest extent pass below the putamen)
    D=display_map(img); W,H=178.0,33.6; fig=plt.figure(figsize=(W*MM,H*MM)); st={'keep':True}
    def show(mode,cc,x0,w):
        ax=fig.add_axes([x0/W,0.02,w/W,0.76]); ax.axis('off')
        dsp=plotting.plot_stat_map(D,bg_img=bg,display_mode=mode,cut_coords=cc,threshold=1e-6,vmax=7,cmap='cold_hot',axes=ax,colorbar=False,annotate=True,draw_cross=False,symmetric_cbar=True,black_bg=False)
        lr_once(st,dsp,FONT['micro'])
        for c in big: outline(dsp,c[2],img)      # the three largest clusters are outlined wherever a slice crosses them
    def head(xc,title,sub): fig.text(xc/W,0.985,title,ha='center',va='top',fontsize=FONT['annotation'],fontweight='bold'); fig.text(xc/W,0.885,sub,ha='center',va='top',fontsize=FONT['micro'],color='#333')
    show('xz',(x1,z1),10.0,56.0); head(38.0,'Anterior cingulate and medial prefrontal cortices','patients < controls, 4,969 voxels')
    show('y',[y2],74.0,27.0); show('z',[z2,ZP],101.5,47.0); head(111.5,'Orbitofrontal cortex, putamen and temporal pole','patients < controls, left 2,311 and right 1,907 voxels')
    cb(fig,[158.0/W,0.22,0.012,0.5],-7,7,'t (two-sample)')
    save(fig,'Fig2e_mud_vs_hc_v5')
if '4a' in which:
    cols=[('pre_vs_d7',[54,-66,20],'R angular gyrus','day 7 < baseline, 172 voxels, FWE p < 0.001'),
          ('pre_vs_m3',[28,12,-2],'R putamen','month 3 > baseline, 98 voxels, FWE p = 0.024'),
          ('pre_vs_m3',[-26,-48,-4],'L lingual gyrus','month 3 > baseline, 87 voxels, FWE p = 0.042')]
    fig=plt.figure(figsize=(178*MM,33.6*MM)); st={'keep':True}
    for j,(tag,cc,title,sub) in enumerate(cols):
        img=nib.load(f'maps/rsfc_{tag}_signed_fwe_cdt001.nii.gz'); c=cluster_at(clusters(img),img,cc); print(f'  4a {title}: outlined cluster {c[0]} voxels')
        ax=fig.add_axes([0.015+j*0.31,0.02,0.275,0.76]); ax.axis('off')
        dsp=plotting.plot_stat_map(display_map(img),bg_img=bg,display_mode='yz',cut_coords=(cc[1],cc[2]),threshold=1e-6,vmax=8,cmap='cold_hot',axes=ax,colorbar=False,annotate=True,draw_cross=False,symmetric_cbar=True,black_bg=False)
        lr_once(st,dsp,FONT['micro']); outline(dsp,c[2],img)
        fig.text(0.015+j*0.31+0.1375,0.985,title,ha='center',va='top',fontsize=FONT['annotation'],fontweight='bold'); fig.text(0.015+j*0.31+0.1375,0.885,sub,ha='center',va='top',fontsize=FONT['micro'],color='#333')
    cb(fig,[0.945,0.22,0.012,0.5],-8,8,'t (paired)')
    save(fig,'Fig4a_change_maps_v3')
if '5a' in which:
    W,H=92,36; fig=plt.figure(figsize=(W*MM,H*MM)); MAPW,MAPH,X0,GAP,YB=40.5,23.0,0.0,1.5,6.5; st={'keep':True}
    for j,(f,title,sub) in enumerate([('maps/fdcr_pre_vs_d7_signed_fwe.nii.gz','Day 7 vs baseline','decrease, 116 voxels, FWE p = 0.024'),('maps/fdcr_d7_vs_m3_signed_fwe.nii.gz','Month 3 vs day 7','increase, 291 voxels, FWE p < 0.001')]):
        img=nib.load(f); cl=clusters(img); assert len(cl)==1; print(f'  5a {title}: outlined cluster {cl[0][0]} voxels')
        x0=X0+j*(MAPW+GAP); ax=fig.add_axes([x0/W,YB/H,MAPW/W,MAPH/H]); ax.axis('off')
        dsp=plotting.plot_stat_map(display_map(img),bg_img=bg,display_mode='yz',cut_coords=(-22,-16),threshold=1e-6,vmax=7,cmap='cold_hot',axes=ax,colorbar=False,annotate=True,draw_cross=False,black_bg=False,symmetric_cbar=True)
        lr_once(st,dsp,FONT['micro']); outline(dsp,cl[0][2],img)
        xc=(x0+MAPW/2)/W
        fig.text(xc,1-1.0/H,title,ha='center',va='top',fontsize=FONT['annotation'],fontweight='bold'); fig.text(xc,1-4.6/H,sub,ha='center',va='top',fontsize=FONT['micro'],color='#333')
    cax=fig.add_axes([(2*MAPW+GAP+2.2)/W,11.0/H,1.4/W,14.0/H]); c=fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-7,7),cmap='cold_hot'),cax=cax)
    c.set_label('t (paired)',fontsize=FONT['micro'],labelpad=1.5); c.set_ticks([-7,0,7]); c.ax.tick_params(labelsize=FONT['micro'],width=0.5,length=1.5,pad=1); c.outline.set_linewidth(0.4)
    save(fig,'Fig5a_change_maps_v14')
