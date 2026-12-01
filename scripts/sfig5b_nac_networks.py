"""Supplementary figure (SL 2026-11-24): NAc coupling with each of the nine other networks across sessions.
Data: 24-structure matrices (left/right merged; net44) at baseline, day 7 and month 3; NAc coupling with a network = mean over the structures of that network.
a  nine networks: patient mean +/- s.e.m. at the three sessions; dashed line, control mean. Friedman test across sessions, BH across the nine networks.
b  the three DMN structures (MPFC, PCC, lateral parietal cortex): individual patients and mean +/- s.e.m.; Wilcoxon signed-rank vs baseline.
c  glass brain: change in NAc coupling with the four DMN ROIs (44-ROI level: left and right NAc x MPFC, PCC, LP l, LP r), day 7 - baseline and month 3 - baseline.
Sizes: a 178 x 46 mm, b 88 x 48 mm, c 90 x 48 mm. Tables: maps/nac_network_longitudinal.csv, maps/nac_structure_longitudinal.csv (from _nac_dmn_long.py)."""
import sys, numpy as np, pandas as pd, matplotlib, warnings; warnings.filterwarnings('ignore')
import net44 as N
import matplotlib.pyplot as plt, matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from scipy.stats import friedmanchisquare, wilcoxon
from statsmodels.stats.multitest import multipletests
from helpers.fig_style import apply_base_style, FONT, net_color, NETWORK_ORDER, short
apply_base_style(); MM=1/25.4; G=N.G; from _paths import ROOT; P=f'{ROOT}/data'
def load(f):
    d=pd.read_csv(f'{P}/{f}',index_col=0); d.columns=d.columns.str.replace('CerebrA_NAc','CerebraA_NAc',regex=False); return d.loc[G.dp.index]
d7,d3=load('post_7d_subject_feature_matrix_new.csv'),load('post_3M_subject_feature_matrix_new.csv')
M7,M3=N.mats(d7),N.mats(d3); B=[N.Bp,N.merge(M7),N.merge(M3)]; Bc=N.Bn; a=N.keys.index('NAc')
def save(fig,name): fig.savefig(f'figs/{name}.png',dpi=300,facecolor='white'); fig.savefig(f'figs/{name}.pdf',dpi=600); plt.close(fig); print('saved',name)
sig=lambda p:'***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else ''))
SES=['Baseline','Day 7','Month 3']; XS=np.array([0,1,2])
# ------------------------------------------------------------------ a
nets=[c for c in NETWORK_ORDER if c!='Reward']; val={}; pf=[]
for c in nets:
    idx=[i for i,k in enumerate(N.keys) if N.kcat[k]==c]; val[c]=[b[:,a][:,idx].mean(1) for b in B]+[Bc[:,a][:,idx].mean(1)]; pf.append(friedmanchisquare(*val[c][:3]).pvalue)
qf=multipletests(pf,method='fdr_bh')[1]
W,H=178.0,46.0; fig=plt.figure(figsize=(W*MM,H*MM)); L,Rm,Bm,Tm=13.0,2.0,9.5,7.5; cw=(W-L-Rm)/len(nets)
for j,c in enumerate(nets):
    ax=fig.add_axes([(L+j*cw)/W,Bm/H,(cw-1.2)/W,(H-Bm-Tm)/H]); x0,x7,x3,xc=val[c]; col=net_color(c)
    mu=np.array([x.mean() for x in (x0,x7,x3)]); se=np.array([x.std(ddof=1)/np.sqrt(len(x)) for x in (x0,x7,x3)])
    ax.axhline(0,color='#BBB',lw=0.4,zorder=1); ax.plot([-0.35,2.35],[xc.mean()]*2,color='#555',lw=0.7,ls=(0,(3,2)),zorder=2)
    ax.errorbar(XS,mu,yerr=se,color=col,lw=1.4,marker='o',ms=3.0,capsize=1.6,zorder=4)
    ax.set_xlim(-0.5,2.5); ax.set_ylim(-0.17,0.33); ax.set_xticks(XS); ax.set_xticklabels(['BL','D7','M3'],fontsize=FONT['micro']); ax.tick_params(axis='x',length=2,pad=1)
    ax.spines[['top','right']].set_visible(False); ax.set_title(short(c),fontsize=FONT['annotation'],color=col,fontweight='bold',pad=2)
    if j: ax.set_yticklabels([]); ax.tick_params(axis='y',length=0); ax.spines['left'].set_visible(False)
    else: ax.set_ylabel('NAc coupling (Fisher $z$)',fontsize=FONT['axis_label']); ax.tick_params(axis='y',labelsize=FONT['tick'],width=0.6,length=2); ax.set_yticks([-0.1,0,0.1,0.2,0.3])
    if qf[j]<0.05:
        p7=wilcoxon(x0,x7).pvalue; y=max(max(mu[:2]+se[:2])+0.035,xc.mean()+0.035)
        if p7<0.05: ax.plot([0,0,1,1],[y-0.012,y,y,y-0.012],color='#333',lw=0.6); ax.text(0.5,y+0.002,sig(p7),ha='center',va='bottom',fontsize=FONT['micro'])
        ax.text(0.97,0.03,f'q = {qf[j]:.3f}',transform=ax.transAxes,ha='right',va='bottom',fontsize=FONT['micro'],color='#222')
    print(f'a: {short(c):10s} controls {xc.mean():.3f} | {mu.round(3)} | Friedman p={pf[j]:.4f} q={qf[j]:.3f} | d7 p={wilcoxon(x0,x7).pvalue:.3f} m3 p={wilcoxon(x0,x3).pvalue:.3f}')
fig.legend(handles=[Line2D([],[],color='#555',lw=0.7,ls=(0,(3,2)),label='control mean')],loc='upper right',bbox_to_anchor=(0.995,1.0),frameon=False,fontsize=FONT['micro'],handlelength=2.2,borderaxespad=0.1)
save(fig,'SFig7a_nac_networks')
# ------------------------------------------------------------------ b
DM=[('DefaultMode.MPFC','MPFC'),('DefaultMode.PCC','PCC'),('DefaultMode.LP','Lateral parietal')]
W,H=88.0,48.0; fig=plt.figure(figsize=(W*MM,H*MM)); L,Rm,Bm,Tm=13.0,2.0,9.5,6.5; cw=(W-L-Rm)/3; col=net_color('Default')
for j,(k,lab) in enumerate(DM):
    i=N.keys.index(k); x=[b[:,a,i] for b in B]; xc=Bc[:,a,i]; ax=fig.add_axes([(L+j*cw)/W,Bm/H,(cw-2.0)/W,(H-Bm-Tm)/H])
    for r in np.array(x).T: ax.plot(XS,r,color='#D3D6DA',lw=0.5,zorder=1)
    mu=np.array([v.mean() for v in x]); se=np.array([v.std(ddof=1)/np.sqrt(len(v)) for v in x])
    ax.axhline(0,color='#BBB',lw=0.4,zorder=1); ax.plot([-0.35,2.35],[xc.mean()]*2,color='#555',lw=0.7,ls=(0,(3,2)),zorder=2); ax.errorbar(XS,mu,yerr=se,color=col,lw=1.5,marker='o',ms=3.2,capsize=1.6,zorder=4)
    ax.set_xlim(-0.5,2.5); ax.set_ylim(-0.42,0.62); ax.set_xticks(XS); ax.set_xticklabels(['BL','D7','M3'],fontsize=FONT['micro']); ax.tick_params(axis='x',length=2,pad=1); ax.spines[['top','right']].set_visible(False)
    ax.set_title(lab,fontsize=FONT['annotation'],pad=2)
    if j: ax.set_yticklabels([]); ax.tick_params(axis='y',length=0); ax.spines['left'].set_visible(False)
    else: ax.set_ylabel('NAc coupling (Fisher $z$)',fontsize=FONT['axis_label']); ax.tick_params(axis='y',labelsize=FONT['tick'],width=0.6,length=2)
    p7,p3=wilcoxon(x[0],x[1]).pvalue,wilcoxon(x[0],x[2]).pvalue; print(f'b: {lab:17s} controls {xc.mean():.3f} | {mu.round(3)} | Friedman p={friedmanchisquare(*x).pvalue:.4f} | d7 p={p7:.4f} m3 p={p3:.4f} | n decreased d7: {(x[1]<x[0]).sum()}')
    for (xa,xb,p,yy) in [(0,1,p7,0.50),(0,2,p3,0.56)]:
        if p<0.05: ax.plot([xa,xa,xb,xb],[yy-0.02,yy,yy,yy-0.02],color='#333',lw=0.6); ax.text((xa+xb)/2,yy,sig(p),ha='center',va='bottom',fontsize=FONT['micro'])
save(fig,'SFig7b_nac_dmn_structures')
# ------------------------------------------------------------------ c
from nilearn import plotting
import fig2a_glass as GG
M0=N.Mp; rn=N.rois; dmn=[r for r in rn if N.cat[r]=='Default']; nac=[r for r in rn if 'NAc' in r]; sel=nac+dmn; ii=[N.idx[r] for r in sel]; C=np.array([GG.coords[r] for r in sel])
print('c nodes:',[r.split('.')[-1] for r in sel])
def delta(Ma,Mb):
    D=(Mb-Ma).mean(0)[np.ix_(ii,ii)]; out=np.zeros_like(D); n=len(nac); out[:n,n:]=D[:n,n:]; out[n:,:n]=D[n:,:n]; return out
W,H=90.0,48.0; fig=plt.figure(figsize=(W*MM,H*MM)); VM=0.15
for j,(ttl,D) in enumerate([('Day 7 − baseline',delta(M0,M7)),('Month 3 − baseline',delta(M0,M3))]):
    ax=fig.add_axes([0.0+0.41*j,0.02,0.41,0.80]); disp=plotting.plot_glass_brain(None,display_mode='z',axes=ax,annotate=False,alpha=0.35)
    for cut in disp.axes.values():
        for ch in cut.ax.get_children():
            if isinstance(ch,(PathPatch,Line2D)):
                try: ch.set_linewidth(0.55); ch.set_edgecolor('#A8A8A8') if isinstance(ch,PathPatch) else ch.set_color('#A8A8A8')
                except Exception: pass
    disp.add_graph(D,C,node_color='none',node_size=0,edge_cmap='RdBu_r',edge_vmin=-VM,edge_vmax=VM,edge_threshold=0.0,edge_kwargs=dict(linewidth=2.2,alpha=0.95))
    disp.add_markers(C,marker_color=[net_color(N.cat[r]) for r in sel],marker_size=[26 if 'NAc' in r else 20 for r in sel],edgecolors='white',linewidths=0.5,zorder=12)
    fig.text(0.205+0.41*j,0.97,ttl,ha='center',va='top',fontsize=FONT['annotation'])
    print('c:',ttl,pd.DataFrame(D[:len(nac),len(nac):],index=['NAc l','NAc r'],columns=[r.split('.')[-1] for r in dmn]).round(3).to_string().replace('\n',' | '))
cax=fig.add_axes([0.845,0.22,0.018,0.50]); cb=fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-VM,VM),cmap='RdBu_r'),cax=cax); cb.set_label('change in NAc coupling (Fisher $z$)',fontsize=FONT['micro']); cb.ax.tick_params(labelsize=FONT['micro'],width=0.5,length=2); cb.outline.set_linewidth(0.5); cb.set_ticks([-0.15,0,0.15])
save(fig,'SFig7c_nac_dmn_glass')
