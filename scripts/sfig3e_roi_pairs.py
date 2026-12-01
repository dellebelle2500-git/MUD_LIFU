"""Fig 2 v4 panels (2026-11-19), individual files for composition by SL.
    Fig2b_circos   circular connectome of patient-control ROI-pair differences (Mann-Whitney U, p < 0.05, uncorrected).
                   Labels: network prefix dropped (the ring gives the network), hemisphere kept (l/r); ring and network names moved
                   outward so ROI labels no longer run into the ring.
    Fig2c_ec_pc    eigenvector centrality and participation coefficient in one panel (shared network axis and stars).
                   Both tested with Mann-Whitney U (unified; previously permutation for centrality), BH across ten networks.
Data and metric code as in fig2_v3.py / scripts/Figure1_final.py of the public repository."""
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
# ================================================================ b: circular connectome
rows=[]
for col in common:
    pv,nv=dp[col].values,dn[col].values; rows.append({'edge':col,'p':mannwhitneyu(pv,nv,alternative='two-sided').pvalue,'g':hedges_g(pv,nv)})
edges=pd.DataFrame(rows)
_p=edges.p.values; _o=np.argsort(_p); _q=np.empty(len(_p)); _r=_p[_o]*len(_p)/np.arange(1,len(_p)+1); _q[_o]=np.minimum.accumulate(_r[::-1])[::-1]; edges['q']=np.minimum(_q,1)
sig=edges[edges.q<0.05]   # SL 2026-11-26: pairs drawn at q < 0.05 (Benjamini-Hochberg across the 946 pairs), not p < 0.05
df_roi=pd.DataFrame({'ROI':roi_list}); df_roi['Category']=df_roi.ROI.map(roi_cat); df_roi['Order']=df_roi.Category.map(lambda x: CATS.index(x) if x in CATS else 99)
df_roi=df_roi.sort_values(['Order','ROI']).reset_index(drop=True); pos={r:i for i,r in enumerate(df_roi.ROI)}; N=len(df_roi); R0=10.0
ang=np.array([np.pi/2-i*2*np.pi/N for i in range(N)]); X,Y=R0*np.cos(ang),R0*np.sin(ang)
deg={r:0 for r in roi_list}
for e in sig.edge: a,b=e.split('_vs_'); deg[a]+=1; deg[b]+=1
fig=plt.figure(figsize=(110*MM,105*MM)); ax=fig.add_axes([0,0.06,1,0.94]); ax.set_aspect('equal'); ax.axis('off')
for _,r in sig.iterrows():
    a,b=r.edge.split('_vs_'); i,j=pos[a],pos[b]; col='#C0504D' if r.g>0 else '#4A7EBB'
    lw=0.15+min(abs(r.g),2.0)*0.42; al=0.14+min(abs(r.g),2.0)*0.16
    v=np.array([[X[i],Y[i]],[0,0],[X[j],Y[j]]]); t=np.linspace(0,1,40)[:,None]; cv=(1-t)**2*v[0]+2*(1-t)*t*v[1]*0.35+t**2*v[2]
    ax.plot(cv[:,0],cv[:,1],color=col,lw=lw,alpha=al,zorder=2,solid_capstyle='round')
for i,r in df_roi.iterrows():
    c=net_color(r.Category); ax.scatter(X[i],Y[i],s=6+deg[r.ROI]*1.2,color=c,zorder=10,edgecolors='white',linewidths=0.5)
    a=np.degrees(ang[i])%360; ha,rot=('right',a-180) if 90<a<270 else ('left',a)
    ax.text(X[i]*1.07,Y[i]*1.07,label(r.ROI),fontsize=FONT['micro'],ha=ha,va='center',rotation=rot,rotation_mode='anchor',color=c,zorder=11,
            fontweight='bold' if r.Category=='Reward' else 'normal')
start=0; RING=1.40
for cat in CATS:
    n=int((df_roi.Category==cat).sum())
    if n==0: continue
    th1=np.degrees(ang[start])+(360/N)/2; th2=np.degrees(ang[start+n-1])-(360/N)/2
    if th2>th1: th1,th2=th2,th1
    ax.add_patch(mpatches.Wedge((0,0),R0*RING,th2+0.6,th1-0.6,width=0.32,color=net_color(cat),alpha=0.6,zorder=1,lw=0))
    mid=np.radians((th1+th2)/2); rr=R0*(RING+0.06)
    cx_=np.cos(mid); ha_='left' if cx_>0.25 else ('right' if cx_<-0.25 else 'center')   # anchor away from the ring
    ax.text(rr*np.cos(mid),rr*np.sin(mid),short(cat),ha=ha_,va='center',fontsize=FONT['stat_inset'],fontweight='bold',color=net_color(cat))
    start+=n
L=R0*1.66; ax.set_xlim(-L,L); ax.set_ylim(-L,L)
fig.legend(handles=[Line2D([0],[0],color='#C0504D',lw=1.4,label=f"patients > controls ({int((sig.g>0).sum())} pair{'s' if (sig.g>0).sum()!=1 else ''})"),
                    Line2D([0],[0],color='#4A7EBB',lw=1.4,label=f"patients < controls ({int((sig.g<0).sum())} pairs)")],
           loc='lower center',bbox_to_anchor=(0.5,0.0),ncol=2,fontsize=FONT['micro'],frameon=False,handlelength=1.6,columnspacing=1.2)
print(f'  circos: {len(sig)}/{len(edges)} pairs q<0.05 ({int((sig.g<0).sum())} lower, {int((sig.g>0).sum())} higher)')
save(fig,'SFig3d_circos_q_v2'); import sys; sys.exit(0)
# ================================================================ c: eigenvector centrality and participation coefficient
agg=lambda d: pd.DataFrame({c:d[[r for r in roi_list if roi_cat[r]==c]].mean(axis=1) for c in CATS})
def ec_values(d):
    out=[]
    for _,row in d.iterrows():
        G=nx.Graph(); G.add_nodes_from(roi_list)
        for feat,w in row.items():
            if w>0:
                p=feat.split('_vs_')
                if len(p)==2: G.add_edge(p[0],p[1],weight=w)
        try: out.append(nx.eigenvector_centrality(G,weight='weight',max_iter=1000))
        except Exception: out.append(nx.degree_centrality(G))
    return agg(pd.DataFrame(out))
def pc_values(d):
    out=[]
    for _,row in d.iterrows():
        by={r:{c:0.0 for c in CATS} for r in roi_list}; tot={r:0.0 for r in roi_list}
        for feat,v in row.items():
            if v<=0: continue
            p=feat.split('_vs_')
            if len(p)!=2: continue
            u,w=p; cu,cw=roi_cat.get(u,'Other'),roi_cat.get(w,'Other')
            if 'Other' in (cu,cw): continue
            by[u][cw]+=v; tot[u]+=v; by[w][cu]+=v; tot[w]+=v
        out.append({r:(0.0 if tot[r]==0 else 1.0-sum((by[r][c]/tot[r])**2 for c in CATS)) for r in roi_list})
    return agg(pd.DataFrame(out,columns=roi_list))
def table(cn,cp):
    t=pd.DataFrame([{'net':c,'g':hedges_g(cp[c],cn[c]),'p':mannwhitneyu(cp[c],cn[c],alternative='two-sided').pvalue} for c in CATS]); t['q']=bh(t.p); return t.set_index('net')
T={'Eigenvector centrality':table(ec_values(dn),ec_values(dp)),'Participation coefficient':table(pc_values(dn),pc_values(dp))}
for k,t in T.items(): print(' ',k); print(t.round(4).to_string())
fig=plt.figure(figsize=(92*MM,50*MM)); y=np.arange(len(CATS))[::-1]
gmin=min(t.g.min() for t in T.values())-0.45; gmax=max(t.g.max() for t in T.values())+0.45
for j,(title,t) in enumerate(T.items()):
    ax=fig.add_axes([0.185+j*0.41,0.18,0.37,0.70]); t=t.loc[CATS]
    ax.barh(y,t.g,color=[net_color(c) for c in CATS],height=0.68,edgecolor='none')
    for yi,(c,r) in zip(y,t.iterrows()):
        star='**' if r.q<0.05 else ('*' if r.p<0.05 else '')
        if star: ax.text(r.g+(-0.05 if r.g<0 else 0.05),yi,star,va='center',ha='right' if r.g<0 else 'left',fontsize=FONT['annotation'],color='#333')
    ax.axvline(0,color='#333',lw=0.8); ax.set_xlim(gmin,gmax); ax.set_yticks(y)
    ax.set_yticklabels([short(c) for c in CATS] if j==0 else [],fontsize=FONT['tick']); ax.tick_params(axis='y',length=0); ax.tick_params(axis='x',labelsize=FONT['tick'])
    if j==0:
        for lab in ax.get_yticklabels():
            if lab.get_text()==short('Reward'): lab.set_fontweight('bold'); lab.set_color(net_color('Reward'))
    ax.spines[['top','right']].set_visible(False); ax.set_title(title,fontsize=FONT['annotation'],loc='left',pad=4,color='#333')
fig.text(0.185+0.41*0.5+0.185,0.025,"Hedges' $g$ (patients − controls)",ha='center',va='bottom',fontsize=FONT['axis_label'])
save(fig,'SFig_ec_pc_v5')
