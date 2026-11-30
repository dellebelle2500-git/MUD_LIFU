"""Fig 2d, ALL-EDGES variant (SL 2026-11-20): every NAc-seeded edge is drawn, width in four |z| bins (0-0.10, 0.10-0.20, 0.20-0.30, >=0.30);
nodes in the NAc Ward community are always named. Otherwise identical to fig2e_brain3d.py.
Fig 2e stand-alone, BrainNet-Viewer-style 3D glass brain (matplotlib 3D, fsaverage5 pial mesh shipped with nilearn).
Rows: healthy controls / patients. Columns: left lateral, dorsal, anterior. NAc-seeded edges (ipsilateral NAc -> target,
midline targets from both), |z| >= 0.10 (CONN exports Fisher-z connectivity), colour = z, width binned by |r|; nodes = 44 ROIs coloured by network;
black-ringed nodes share the NAc's Ward community (k = 3) in that group. Data/styling from fig2a_glass.py."""
import sys, numpy as np, matplotlib
matplotlib.use('Agg'); from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt, matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.colors import LightSource
import matplotlib.patheffects as pe
from nilearn.datasets import load_fsaverage
import fig2a_glass as G
from helpers.fig_style import FONT, fs, NETWORK_ORDER, net_color, short
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
K=3; SC,NS,LWS=1.28,0.72,1.15      # v5: views 37 mm wide (were 48 mm): label spacing, node size and edge width rescaled
BINS4=[(0.0,0.10,0.25),(0.10,0.20,0.6),(0.20,0.30,1.3),(0.30,9.0,2.2)]
roi_list=G.rois; idx={r:i for i,r in enumerate(roi_list)}
def sim_matrix(d):
    prof=np.zeros((len(roi_list),len(roi_list)))
    for col in G.common:
        a,b=col.split('_vs_'); v=d[col].mean(); prof[idx[a],idx[b]]=v; prof[idx[b],idx[a]]=v
    np.fill_diagonal(prof,1.0); return np.corrcoef(prof)
def community(d):
    s=sim_matrix(d); dist=1-s; np.fill_diagonal(dist,0.0); Z=linkage(squareform(dist,checks=False),method='ward')
    lab=fcluster(Z,K,'maxclust'); c=lab[idx['CerebraA_NAc_both']]; return {r for r in roi_list if lab[idx[r]]==c}
comm_n,comm_p=community(G.dn),community(G.dp)
# ---- mesh -------------------------------------------------------------------------------------------------------------
MESH=sys.argv[1] if len(sys.argv)>1 else 'mni'
# 'mni': smoothed whole-brain surface from the MNI152 template (cortex + cerebellum + brainstem); 'pial': fsaverage5 pial
if MESH=='pial':
    fs5=load_fsaverage('fsaverage5'); L,R=fs5['pial'].parts['left'],fs5['pial'].parts['right']
    V=np.vstack([L.coordinates,R.coordinates]); F=np.vstack([L.faces,R.faces+len(L.coordinates)])
else:
    z=np.load('assets/mni_glass_mesh.npz'); V,F=z['V'],z['F']
INFRA=np.load('assets/mni_infratentorial_mesh.npz'); VI,FI=INFRA['V'],INFRA['F']    # cerebellum + brainstem from the MNI152 template (pial mesh is cortex only)
MESH_RGB=(0.72,0.74,0.78); MESH_ALPHA=0.15; ZOOM=1.42
def shorten(roi):
    r=roi.replace('networks.','').replace('atlas.','').replace('CerebraA_','')
    r=(r.replace('DefaultMode.','DMN.').replace('Salience.','Sal.').replace('DorsalAttention.','DAN.').replace('FrontoParietal.','CEN.'))
    r=r.split(' (')[0]
    for a,b in [('Hippocampus','Hipp'),('Amygdala','Amyg'),('Thalamus','Thal'),('Caudate','Caud'),('Putamen','Put'),('Pallidum','Pall'),('Brain-Stem','BStem'),('NAc_L','NAc l'),('NAc_R','NAc r')]: r=r.replace(a,b)
    return r.strip()
# screen-plane basis (world-space unit vectors for screen x and screen y) per view, and the R/L markers to print
SCREEN={'left lateral':(np.array([0,-1,0.]),np.array([0,0,1.]),None),
        'dorsal':(np.array([1,0,0.]),np.array([0,1,0.]),('L','R')),
        'anterior':(np.array([-1,0,0.]),np.array([0,0,1.]),('R','L'))}
VIEWS=[('left lateral',0,180),('dorsal',90,-90),('anterior',0,90)]
cmap=mpl.colormaps['RdBu_r']; norm=mpl.colors.Normalize(-0.4,0.4)
VIEW_OF_CAT={'Reward':'anterior','Compulsion':'dorsal','Automaticity':'dorsal','Relay':'dorsal','Memory-Emotion':'dorsal',
             'Default':'left lateral','Salience':'left lateral','Attention':'left lateral','Regulation':'left lateral','Execution':'left lateral'}
def assign_labels(M,comm=()):
    """each node that carries a drawn edge (and each NAc) is named once, in the view chosen by its category:
    striatum/pallidum/thalamus/limbic -> dorsal; cortical networks -> left lateral; NAc -> anterior."""
    out={v:set() for v in SCREEN}
    for k,r in enumerate(G.nodes):
        if (np.abs(M[k])>=0.10).any() or 'NAc' in r or r in comm: out[VIEW_OF_CAT.get(G.getcat(r),'dorsal')].add(k)
    return out
def draw(ax,M,comm,elev,azim,view='dorsal',labels=None):
    ax.computed_zorder=False
    ls=LightSource(azdeg=315,altdeg=45)
    ax.plot_trisurf(V[:,0],V[:,1],V[:,2],triangles=F,color=MESH_RGB,alpha=MESH_ALPHA,edgecolor='none',linewidth=0,antialiased=True,shade=True,lightsource=ls,zorder=1).set_rasterized(True)   # mesh rasterized in the PDF (600 dpi); edges, nodes and text stay vector
    if MESH=='pial': ax.plot_trisurf(VI[:,0],VI[:,1],VI[:,2],triangles=FI,color=MESH_RGB,alpha=MESH_ALPHA*0.9,edgecolor='none',linewidth=0,antialiased=True,shade=True,lightsource=ls,zorder=0.9).set_rasterized(True)
    # edges
    iu=np.triu_indices(len(G.nodes),1)
    for i,j in zip(*iu):
        v=M[i,j]
        if v==0: continue                                     # 0 = no NAc edge for this pair
        lw=next(w for lo,hi,w in BINS4 if lo<=abs(v)<hi)*LWS
        col=cmap(norm(v))                                     # colour follows the colour bar for every bin, including |z| < 0.10
        ax.plot([G.C[i,0],G.C[j,0]],[G.C[i,1],G.C[j,1]],[G.C[i,2],G.C[j,2]],color=col,lw=lw,alpha=0.95,solid_capstyle='round',zorder=2)
    # nodes: plain first, ringed on top
    for ring in (False,True):
        sel=[k for k,r in enumerate(G.nodes) if ((r in comm) or ('NAc' in r)) == ring]
        if not sel: continue
        ax.scatter(G.C[sel,0],G.C[sel,1],G.C[sel,2],s=[G.node_size[k]*(2.6 if ring else 1.9)*NS for k in sel],c=[G.node_color[k] for k in sel],
                   edgecolors='#111' if ring else 'white',linewidths=1.0 if ring else 0.5,depthshade=False,zorder=3 if ring else 2.5)
    # ROI names for every node that carries a drawn edge (|z| >= 0.10), plus the NAc; pushed outward in the screen plane
    ex,ey,rl=SCREEN[view]
    for name,text,(ox,oy) in (labels or []):                 # v6: one named node per structure, leader line to the label; offsets in screen mm
        k=G.nodes.index(name); p=G.C[k]; q=p+ox*ex+oy*ey
        ax.plot([p[0],q[0]],[p[1],q[1]],[p[2],q[2]],color='#333',lw=0.45,zorder=3.5)
        ax.text(q[0],q[1],q[2],text,fontsize=FONT['micro'],ha='left' if ox>0 else ('right' if ox<0 else 'center'),va='center' if ox!=0 else ('bottom' if oy>0 else 'top'),color='#111',zorder=4,
                path_effects=[pe.withStroke(linewidth=1.6,foreground='white',alpha=0.9)])
    if rl: ax.text2D(0.03,0.5,rl[0],transform=ax.transAxes,fontsize=FONT['axis_label'],fontweight='bold',color='#555',ha='left',va='center'); ax.text2D(0.97,0.5,rl[1],transform=ax.transAxes,fontsize=FONT['axis_label'],fontweight='bold',color='#555',ha='right',va='center')
    ax.set_proj_type('ortho'); ax.view_init(elev=elev,azim=azim)
    lim=np.array([np.minimum(V.min(0),VI.min(0)),np.maximum(V.max(0),VI.max(0))]); ctr=lim.mean(0); half=(lim[1]-lim[0]).max()/2*1.02
    ax.set_xlim(ctr[0]-half,ctr[0]+half); ax.set_ylim(ctr[1]-half,ctr[1]+half); ax.set_zlim(ctr[2]-half,ctr[2]+half); ax.set_box_aspect((1,1,1),zoom=ZOOM)
    ax.set_axis_off()
N_={'NAc l':'CerebraA_NAc_L','NAc r':'CerebraA_NAc_R','LP l':'networks.DefaultMode.LP (L) (-39,-77,33)','LP r':'networks.DefaultMode.LP (R) (47,-67,29)','MPFC':'networks.DefaultMode.MPFC (1,55,-3)','PCC':'networks.DefaultMode.PCC (1,-61,38)','BStem':'atlas.Brain-Stem'}
def nd(key):
    if key in N_: return N_[key]
    return next(r for r in G.nodes if r.startswith('atlas.'+key))
# v6 labels: only the structures of the NAc's cluster in that group, one hemisphere per bilateral structure, spread over the three views. (node, text, (dx, dy) screen mm)
LABELS={0:{'left lateral':[('Thalamus l','Thalamus',(-2,30))],
           'dorsal':[('Caudate l','Caudate',(-26,16)),('Pallidum l','Pallidum',(-30,-14)),('Putamen r','Putamen',(26,14))],
           'anterior':[('NAc r','NAc',(-22,-22))]},
        1:{'left lateral':[('MPFC','MPFC',(4,-26)),('PCC','PCC',(-16,26)),('LP l','LP',(8,-22)),('BStem','Brainstem',(-26,-12))],
           'dorsal':[('Caudate l','Caudate',(-26,16)),('Hippocampus l','Hippocampus',(-30,-10)),('Thalamus r','Thalamus',(30,12)),('pPaHC r','pPaHC',(30,-14))],
           'anterior':[('NAc r','NAc',(-8,-44)),('Amygdala l','Amygdala',(26,-22)),('aPaHC r','aPaHC',(-34,-4))]}}
if __name__=='__main__':
    import net44 as N44
    def comm44(M):
        S,Z=N44.tree(M); lab=fcluster(Z,K,'maxclust'); c=lab[N44.idx['CerebraA_NAc_L']]; return {r for r in N44.rois if lab[N44.idx[r]]==c}
    comm_n,comm_p=comm44(N44.Mn),comm44(N44.Mp); print(len(comm_n),len(comm_p))
    Wm,Hm=130.0,105.0; fig=plt.figure(figsize=(Wm/25.4,Hm/25.4)); fig.patch.set_facecolor('white'); cw=37.3; chh=46.0
    for row,(M,comm) in enumerate([(G.Mn,comm_n),(G.Mp,comm_p)]):
        for col,(name,elev,azim) in enumerate(VIEWS):
            ax=fig.add_axes([col*cw/Wm,(56.0-row*47.5)/Hm,cw/Wm,chh/Hm],projection='3d'); draw(ax,M,comm,elev,azim,view=name,labels=[(nd(a),t,o) for a,t,o in LABELS[row][name]])
            if row==0: fig.text((col+0.5)*cw/Wm,(Hm-1.2)/Hm,name,fontsize=FONT['micro'],color='#555',ha='center',va='top')
    X=114.5
    cax=fig.add_axes([X/Wm,74/Hm,1.5/Wm,24/Hm]); cb=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax)
    cb.set_label('NAc connectivity (Fisher $z$)',fontsize=FONT['micro']); cb.ax.tick_params(labelsize=FONT['micro'],width=0.5,length=1.5); cb.outline.set_linewidth(0.4); cb.set_ticks([-0.4,-0.2,0,0.2,0.4])
    fig.text(X/Wm,68.5/Hm,'|$z$|',fontsize=FONT['micro'],va='center',ha='left')
    for k,((lo,hi,w),t) in enumerate(zip(BINS4,['< 0.1','0.1-0.2','0.2-0.3','≥ 0.3'])):
        yy=(65.0-k*3.0)/Hm; fig.add_artist(Line2D([X/Wm,(X+4.5)/Wm],[yy,yy],color='#555',lw=w*LWS,solid_capstyle='round')); fig.text((X+5.8)/Wm,yy,t,fontsize=FONT['micro'],va='center',ha='left')
    fig.add_artist(Line2D([(X+1.2)/Wm],[50.5/Hm],marker='o',ms=4.2,mfc='#DDD',mec='#111',mew=1.0,ls='none')); fig.text((X+3.4)/Wm,50.5/Hm,"NAc's cluster",fontsize=FONT['micro'],va='center',ha='left')
    handles=[Line2D([0],[0],marker='o',ls='none',ms=3.4,mfc=net_color(c),mec='white',label=short(c)) for c in NETWORK_ORDER]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=((X-0.8)/Wm,45.5/Hm),ncol=1,fontsize=FONT['micro'],frameon=False,handletextpad=0.1,borderaxespad=0,labelspacing=0.42)
    fig.savefig(f'figs/Fig2b_brain3d_v6.png',dpi=300,facecolor='white'); fig.savefig(f'figs/Fig2b_brain3d_v6.pdf',dpi=600); print('saved',MESH)
