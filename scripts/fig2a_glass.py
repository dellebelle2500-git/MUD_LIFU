"""Fig 2a candidate: NAc-seeded connectome on a glass brain, controls vs patients (nilearn, vector).
Edges: ipsilateral NAc -> target (midline targets from both NAc), group-mean connectivity (Fisher z, as exported by CONN);
|r| >= 0.10 drawn, width binned by |r|, colour = sign/strength. Node colour = network category (fig_style)."""
import sys, re, numpy as np, pandas as pd, nibabel as nib, matplotlib
matplotlib.use('Agg')
from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt
from nilearn import plotting
from helpers.fig_style import NETWORK_ORDER, net_color, short, apply_base_style, FONT
apply_base_style()
P=f'{ROOT}/data'; ROI='nas/temp_new_RRC_with_caudate/cmr/ROIs'
dn=pd.read_csv(f'{P}/normal_subject_feature_matrix_clean.csv',index_col=0); dp=pd.read_csv(f'{P}/baseline_subject_feature_matrix_new.csv',index_col=0)
for df in (dn,dp): df.columns=df.columns.str.replace('CerebrA_NAc','CerebraA_NAc',regex=False)
common=sorted(set(dn.columns)&set(dp.columns)); dn,dp=dn[common],dp[common]
rois=sorted({r for c in common for r in c.split('_vs_')})
CMAP_KW={'Reward':['NAc'],'Default':['DefaultMode'],'Relay':['Thalamus'],'Memory-Emotion':['Hippocampus','Amygdala','Brain-Stem','PaHC'],
         'Execution':['FrontoParietal'],'Automaticity':['Pallidum','Putamen'],'Compulsion':['Caudate'],'Attention':['DorsalAttention'],
         'Regulation':['FOrb','IFG'],'Salience':['Salience']}
def getcat(n):
    for c,ks in CMAP_KW.items():
        for k in ks:
            if k.lower() in n.lower(): return c
    return 'Other'
# ---- coordinates: networks from the name string; atlas regions = label centroids; NAc = CerebrA mask centroids
atlas=nib.load(f'{ROI}/rois/atlas.nii'); A=np.asarray(atlas.dataobj).astype(int)
labels=[l.strip() for l in open(f'{ROI}/rois/atlas.txt',encoding='utf-8',errors='replace') if l.strip()]
def centroid(mask,aff): return nib.affines.apply_affine(aff,np.argwhere(mask).mean(0))
coords={}
for r in rois:
    m=re.search(r'\((-?\d+),(-?\d+),(-?\d+)\)',r)
    if r.startswith('networks.') and m: coords[r]=np.array([float(v) for v in m.groups()])
    elif r.startswith('atlas.'):
        lab=r[len('atlas.'):]; k=labels.index(lab)+1; coords[r]=centroid(A==k,atlas.affine)
    elif 'NAc_L' in r: im=nib.load(f'{ROI}/CerebrA_mask_NAc_L.nii'); coords[r]=centroid(np.asarray(im.dataobj)>0,im.affine)
    elif 'NAc_R' in r: im=nib.load(f'{ROI}/CerebrA_mask_NAc_R.nii'); coords[r]=centroid(np.asarray(im.dataobj)>0,im.affine)
nodes=[r for r in rois if 'NAc_both' not in r]      # 44 nodes: NAc L, NAc R + 42 targets
ix={r:i for i,r in enumerate(nodes)}; C=np.array([coords[r] for r in nodes])
def side(r):
    if 'NAc_L' in r: return 'L'
    if 'NAc_R' in r: return 'R'
    x=coords[r][0]; return 'M' if abs(x)<6 else ('L' if x<0 else 'R')
def seed_adjacency(d):
    """ipsilateral NAc -> target; midline targets from both NAc."""
    M=np.zeros((len(nodes),len(nodes)))
    for r in nodes:
        if 'NAc' in r: continue
        seeds=['CerebraA_NAc_L','CerebraA_NAc_R'] if side(r)=='M' else (['CerebraA_NAc_L'] if side(r)=='L' else ['CerebraA_NAc_R'])
        for s in seeds:
            col=f'{s}_vs_{r}' if f'{s}_vs_{r}' in d.columns else f'{r}_vs_{s}'
            v=d[col].mean(); M[ix[s],ix[r]]=v; M[ix[r],ix[s]]=v
    return M
Mn,Mp=seed_adjacency(dn),seed_adjacency(dp)
node_color=[net_color(getcat(r)) for r in nodes]
node_size=[34 if 'NAc' in r else 9 for r in nodes]
BINS=[(0.10,0.20,0.6),(0.20,0.30,1.3),(0.30,9.0,2.2)]
def draw(ax_dict,M,title,community=None):
    """community: set of ROI names sharing the NAc's Ward community in this group -> drawn with a black ring."""
    disp=plotting.plot_glass_brain(None,display_mode='xz',axes=ax_dict,annotate=False)
    for lo,hi,lw in BINS:                                   # edges only, binned by |r|
        Mb=np.where((np.abs(M)>=lo)&(np.abs(M)<hi),M,0.0)
        if np.abs(Mb).sum()==0: continue
        disp.add_graph(Mb,C,node_color='none',node_size=0,edge_cmap='RdBu_r',edge_vmin=-0.4,edge_vmax=0.4,
                       edge_threshold=lo-1e-6,edge_kwargs=dict(linewidth=lw,alpha=0.9))
    comm=set(community or [])
    for ring in (False,True):                               # plain nodes first, ringed nodes on top
        sel=[i for i,r in enumerate(nodes) if ((r in comm) or ('NAc' in r and comm)) == ring]
        if not sel: continue
        disp.add_markers(C[sel],marker_color=[node_color[i] for i in sel],marker_size=[node_size[i]*(1.35 if ring else 1.0) for i in sel],
                         edgecolors='#111' if ring else 'white',linewidths=0.9 if ring else 0.5,zorder=12 if ring else 11)
    return disp
if __name__=='__main__':
    fig=plt.figure(figsize=(2.65,2.7))
    for row,(M,t) in enumerate([(Mn,'Healthy controls (n = 15)'),(Mp,'Patients at baseline (n = 15)')]):
        ax=fig.add_axes([0.0,0.52-0.50*row,1.0,0.42]); disp=draw(ax,M,t)
        fig.text(0.02,0.96-0.50*row,t,fontsize=FONT['panel_title'],va='top')
    n_edges=lambda M: int((np.abs(np.triu(M))>=0.10).sum())
    print('edges drawn HC',n_edges(Mn),'PT',n_edges(Mp)); print('mean NAc edge r: HC %.3f PT %.3f'%(np.triu(Mn)[np.triu(Mn)!=0].mean(),np.triu(Mp)[np.triu(Mp)!=0].mean()))
    fig.savefig('figs/Fig2a_glass_test.png',dpi=300,facecolor='white'); fig.savefig('figs/Fig2a_glass_test.pdf'); print('saved')
