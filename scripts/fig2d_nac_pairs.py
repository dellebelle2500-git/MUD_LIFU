"""Draft (SL 2026-11-24): Fig 2c circos restricted to the pairs that include the left or right NAc (same test and layout as Fig2c_circos_v5: Mann-Whitney U, p < 0.05, uncorrected; 44 ROIs).
Partner ROIs keep their network colour and label; the other ROIs are drawn small and grey. Output: figs/Draft_Fig2c_circos_NAconly (110 x 105 mm)."""
import sys, re, numpy as np, pandas as pd, matplotlib, warnings; warnings.filterwarnings('ignore')
matplotlib.use('Agg'); from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt, matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy.stats import mannwhitneyu
import networkx as nx
from helpers.fig_style import NETWORK_ORDER, net_color, short, apply_base_style, FONT
apply_base_style(); MM=1/25.4; P=f'{ROOT}/data'; CATS=NETWORK_ORDER
dn=pd.read_csv(f'{P}/normal_subject_feature_matrix_clean.csv',index_col=0); dp=pd.read_csv(f'{P}/baseline_subject_feature_matrix_new.csv',index_col=0)
for df in (dn,dp): df.columns=df.columns.str.replace('CerebrA_NAc','CerebraA_NAc',regex=False)
common=sorted(c for c in set(dn.columns)&set(dp.columns) if 'NAc_both' not in c); dn,dp=dn[common],dp[common]   # v5: 44 ROIs, bilateral NAc ROI dropped
CMAP_KW={'Reward':['NAc'],'Default':['DefaultMode'],'Relay':['Thalamus'],'Memory-Emotion':['Hippocampus','Amygdala','Brain-Stem','PaHC'],
         'Execution':['FrontoParietal'],'Automaticity':['Pallidum','Putamen'],'Compulsion':['Caudate'],'Attention':['DorsalAttention'],
         'Regulation':['FOrb','IFG'],'Salience':['Salience']}
def getcat(n):
    for c,ks in CMAP_KW.items():
        for k in ks:
            if k.lower() in n.lower(): return c
    return 'Other'
rois=set()
for col in common:
    p=col.split('_vs_')
    if len(p)==2: rois.update(p)
roi_list=sorted(rois); roi_cat={r:getcat(r) for r in roi_list}
def label(roi):
    """short ROI label with hemisphere; network prefix dropped (shown by the ring)"""
    if roi.startswith('CerebraA_NAc'): return {'L':'NAc l','R':'NAc r','both':'NAc bilat.'}[roi.split('_')[-1]]
    r=roi.replace('atlas.','')
    if r.startswith('networks.'):
        name=r.split('.')[2]; hemi=re.search(r'\((L|R)\)',name); base=name.split(' (')[0].strip()
        base={'AInsula':'AIns'}.get(base,base); return f'{base} {hemi.group(1).lower()}' if hemi else base
    r=r.split(' (')[0]
    for a,b in [('Hippocampus','Hipp'),('Amygdala','Amyg'),('Thalamus','Thal'),('Caudate','Caud'),('Putamen','Put'),('Pallidum','Pall'),('Brain-Stem','BStem'),('IFG oper','IFGop'),('IFG tri','IFGtri')]: r=r.replace(a,b)
    return r.strip()
def hedges_g(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float); n1,n2=len(a),len(b)
    sp=np.sqrt(((n1-1)*np.var(a,ddof=1)+(n2-1)*np.var(b,ddof=1))/(n1+n2-2)); return 0.0 if sp==0 else (np.mean(a)-np.mean(b))/sp*(1-3/(4*(n1+n2)-9))
def bh(ps):
    ps=np.asarray(ps,float); n=len(ps); o=np.argsort(ps); q=np.empty(n); prev=1.0
    for rank in range(n-1,-1,-1):
        i=o[rank]; prev=min(prev,ps[i]*n/(rank+1)); q[i]=prev
    return q
def save(fig,name): fig.savefig(f'figs/{name}.png',dpi=300,facecolor='white'); fig.savefig(f'figs/{name}.pdf'); plt.close(fig); print('saved',name)
rows=[]
for col in common:
    pv,nv=dp[col].values,dn[col].values; rows.append({'edge':col,'p':mannwhitneyu(pv,nv,alternative='two-sided').pvalue,'g':hedges_g(pv,nv),'hc':nv.mean(),'pt':pv.mean()})
edges=pd.DataFrame(rows); edges['q']=bh(edges.p); allsig=edges[edges.p<0.05]; nac=edges[edges.edge.str.contains('NAc')]; sig=nac[nac.q<0.05].copy()   # SL 2026-11-26: pairs drawn at q < 0.05 (Benjamini-Hochberg across the 946 pairs), not p < 0.05
print(f'NAc pairs: {len(nac)} (2 x 42 + 1); p<0.05: {len(sig)} ({int((sig.g<0).sum())} lower, {int((sig.g>0).sum())} higher); q<0.05 (BH across 946): {int((sig.q<0.05).sum())}; all pairs p<0.05: {len(allsig)}')
t=sig.assign(a=sig.edge.str.split('_vs_').str[0].map(label),b=sig.edge.str.split('_vs_').str[1].map(label))[['a','b','hc','pt','g','p','q']].sort_values('g'); pd.set_option('display.width',200); print(t.round(3).to_string(index=False))
df_roi=pd.DataFrame({'ROI':roi_list}); df_roi['Category']=df_roi.ROI.map(roi_cat); df_roi['Order']=df_roi.Category.map(lambda x: CATS.index(x) if x in CATS else 99)
df_roi=df_roi.sort_values(['Order','ROI']).reset_index(drop=True); pos={r:i for i,r in enumerate(df_roi.ROI)}; N=len(df_roi); R0=10.0
ang=np.array([np.pi/2-i*2*np.pi/N for i in range(N)]); X,Y=R0*np.cos(ang),R0*np.sin(ang)
partner=set()
for e in sig.edge: partner.update(e.split('_vs_'))
fig=plt.figure(figsize=(110*MM,105*MM)); ax=fig.add_axes([0,0.06,1,0.94]); ax.set_aspect('equal'); ax.axis('off')
for _,r in sig.iterrows():
    a,b=r.edge.split('_vs_'); i,j=pos[a],pos[b]; col='#C0504D' if r.g>0 else '#4A7EBB'
    lw=0.35+min(abs(r.g),2.0)*0.75; al=0.30+min(abs(r.g),2.0)*0.25
    v=np.array([[X[i],Y[i]],[0,0],[X[j],Y[j]]]); tt=np.linspace(0,1,40)[:,None]; cv=(1-tt)**2*v[0]+2*(1-tt)*tt*v[1]*0.35+tt**2*v[2]
    ax.plot(cv[:,0],cv[:,1],color=col,lw=lw,alpha=al,zorder=2,solid_capstyle='round')
for i,r in df_roi.iterrows():
    on=r.ROI in partner; isn='NAc' in r.ROI; c=net_color(r.Category) if on else '#C4C4C4'
    ax.scatter(X[i],Y[i],s=30 if isn else (15 if on else 5),color=c,zorder=10,edgecolors='white',linewidths=0.5)
    a=np.degrees(ang[i])%360; ha,rot=('right',a-180) if 90<a<270 else ('left',a)
    ax.text(X[i]*1.07,Y[i]*1.07,label(r.ROI),fontsize=FONT['micro'],ha=ha,va='center',rotation=rot,rotation_mode='anchor',color=c if on else '#B5B5B5',zorder=11,fontweight='bold' if isn else 'normal')
start=0; RING=1.40
for cat in CATS:
    n=int((df_roi.Category==cat).sum())
    if n==0: continue
    th1=np.degrees(ang[start])+(360/N)/2; th2=np.degrees(ang[start+n-1])-(360/N)/2
    if th2>th1: th1,th2=th2,th1
    ax.add_patch(mpatches.Wedge((0,0),R0*RING,th2+0.6,th1-0.6,width=0.32,color=net_color(cat),alpha=0.6,zorder=1,lw=0))
    mid=np.radians((th1+th2)/2); rr=R0*(RING+0.06); cx_=np.cos(mid); ha_='left' if cx_>0.25 else ('right' if cx_<-0.25 else 'center')
    ax.text(rr*np.cos(mid),rr*np.sin(mid),short(cat),ha=ha_,va='center',fontsize=FONT['stat_inset'],fontweight='bold',color=net_color(cat)); start+=n
L=R0*1.66; ax.set_xlim(-L,L); ax.set_ylim(-L,L)
hs=[Line2D([0],[0],color='#4A7EBB',lw=1.4,label=f"patients < controls ({int((sig.g<0).sum())} pairs)")]
if (sig.g>0).any(): hs.insert(0,Line2D([0],[0],color='#C0504D',lw=1.4,label=f"patients > controls ({int((sig.g>0).sum())} pairs)"))
fig.legend(handles=hs,loc='lower center',bbox_to_anchor=(0.5,0.0),ncol=2,fontsize=FONT['micro'],frameon=False,handlelength=1.6,columnspacing=1.2)
save(fig,'Fig2d_circos_nac_v2')
