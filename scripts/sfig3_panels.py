"""Supplementary Fig. 3, five panels (2026-12-05). One script draws the figure; it replaces the panels of fig2c_strength_centrality.py
(lollipop ranking), sfig3bc_networks.py, sfig2_ward.py (panel c) and sfig3e_roi_pairs.py that the figure used before.
top row     a  group difference in connection strength and eigenvector centrality of the 24 structures (two lollipop columns on one scale of g)
            b, c  strength and centrality averaged within each of the ten networks, every participant shown
bottom row  d  NAc coupling with each of the other 23 structures: group means with 95% CI (the picture of Supplementary Table 2)
            e  circular connectome of the 946 ROI pairs (q < 0.05)
Structure labels in a and d are the abbreviations of the circular connectome, defined in the figure legend.
a-c: 24-structure matrices (left and right merged; net44.Bn/Bp), positive weights; Mann-Whitney U, Hedges' g (patients - controls),
     Benjamini-Hochberg across the 24 structures (a) or the ten networks (b, c).
d:   Fisher z averaged over left and right ROIs; one-sample t against zero within each group and Mann-Whitney U between groups,
     Benjamini-Hochberg across 23 structures; bars are 95% CI of the mean, t(0.975, 14) x s.e.m.
e:   44 ROIs; Mann-Whitney U, Benjamini-Hochberg across the 946 pairs (results/ROI_pairs_946_patients_vs_controls.csv).
Outputs in figs/ (print size, mm): SFig3a_strength_ec_24_v9 56 x 76 | SFig3b_strength_networks_v9 65 x 76 | SFig3c_ec_networks_v9 54 x 76 |
                                   SFig3d_nac_coupling_v2 85 x 84 | SFig3e_circos_q_v3 92 x 84
Table: results/NAc_coupling_23_structures.csv (the values of panel d and of Fig. 2d)."""
import re, numpy as np, pandas as pd
from net44 import *
import matplotlib.pyplot as plt, matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy.stats import mannwhitneyu, ttest_1samp, t as tdist
from statsmodels.stats.multitest import multipletests
from helpers.fig_style import apply_base_style, FONT, net_color, NETWORK_ORDER, short
apply_base_style(); MM=1/25.4
def save(fig,name): fig.savefig(f'figs/{name}.png',dpi=300,facecolor='white'); fig.savefig(f'figs/{name}.pdf',dpi=600); plt.close(fig); print('saved',name)
mn=lambda s:str(s).replace('-','−')
ABBR={'NAc':'NAc','FOrb':'FOrb','IFG oper':'IFGop','IFG tri':'IFGtri','Brain-Stem':'BStem','aPaHC':'aPaHC','pPaHC':'pPaHC','Hippocampus':'Hipp','Amygdala':'Amyg','Thalamus':'Thal','Caudate':'Caud','Putamen':'Put','Pallidum':'Pall'}
ab=lambda k:ABBR.get(k,k.split('.')[-1].replace('AInsula','AIns'))      # the labels of the circular connectome, without hemisphere
st=lambda B:np.clip(B,0,None).sum(2)/(B.shape[1]-1)
def ec(B):
    out=[]
    for A in B:
        A=np.clip(A,0,None); w,v=np.linalg.eigh(A); x=np.abs(v[:,-1]); out.append(x/np.linalg.norm(x))
    return np.array(out)
X={'Connection strength':(st(Bn),st(Bp)),'Eigenvector centrality':(ec(Bn),ec(Bp))}
def tab(Xn,Xp,names):
    d=pd.DataFrame({'name':names,'hc':Xn.mean(0),'pt':Xp.mean(0),'g':[hedges(Xp[:,i],Xn[:,i]) for i in range(len(names))],'p':[mannwhitneyu(Xp[:,i],Xn[:,i]).pvalue for i in range(len(names))]}); d['q']=multipletests(d.p,method='fdr_bh')[1]; return d.set_index('name')
T={k:tab(a,b,keys) for k,(a,b) in X.items()}
for k,t in T.items(): print(k,'| q<0.05 lower:',int(((t.q<0.05)&(t.g<0)).sum()),'higher:',int(((t.q<0.05)&(t.g>0)).sum()),'| largest:',t.g.idxmin(),round(t.g.min(),2))
# ------------------------------------------------------------------ a: 24 structures as rows, two columns on one scale of g
order=T['Connection strength'].sort_values('g').index.tolist(); y=np.arange(m)[::-1]
W,H=56.0,76.0; LAB=11.5; R=1.5; GAP=3.0; TOP=7.5; B=10.5; XL={'Connection strength':(-2.0,0.35),'Eigenvector centrality':(-2.0,1.75)}
U=(W-LAB-R-GAP)/sum(b-a for a,b in XL.values()); fig=plt.figure(figsize=(W*MM,H*MM)); x0=LAB      # U = mm per unit of g, the same in both columns
for j,(title,t) in enumerate(T.items()):
    cw=(XL[title][1]-XL[title][0])*U; ax=fig.add_axes([x0/W,B/H,cw/W,(H-B-TOP)/H]); x0+=cw+GAP; t=t.loc[order]
    for yi,(k,r) in zip(y,t.iterrows()):
        c=net_color(kcat[k]); ax.plot([0,r.g],[yi,yi],color=c,lw=1.1,solid_capstyle='butt',zorder=2); ax.scatter([r.g],[yi],s=13,color=c if r.q<0.05 else 'white',edgecolors=c,lw=0.8,zorder=3)
    ax.axvline(0,color='k',lw=0.5); ax.set_yticks(y); ax.set_yticklabels([ab(k) for k in order] if j==0 else [],fontsize=FONT['micro'])
    if j==0:
        for tl,k in zip(ax.get_yticklabels(),order):
            if k=='NAc': tl.set_fontweight('bold'); tl.set_color(net_color('Reward'))
    ax.set_xlim(*XL[title]); ax.set_xticks([-2,-1,0,1] if j else [-2,-1,0]); ax.set_xticklabels([mn(v) for v in ax.get_xticks()]); ax.set_ylim(-0.7,m-0.3)
    ax.tick_params(axis='x',labelsize=FONT['tick'],width=0.6,length=2); ax.tick_params(axis='y',length=0,pad=2); ax.spines[['top','right','left']].set_visible(False)
    ax.set_title(title.replace(' ','\n'),fontsize=FONT['annotation'],loc='left',pad=3,linespacing=1.1)
fig.text((LAB+(W-LAB-R)/2)/W,1.2/H,"Hedges' $g$ (patients − controls)",ha='center',va='bottom',fontsize=FONT['axis_label'])
save(fig,'SFig3a_strength_ec_24_v9')
# ------------------------------------------------------------------ b, c: ten networks, every participant
CATS=NETWORK_ORDER; grp=[[i for i,k in enumerate(keys) if kcat[k]==c] for c in CATS]; avg=lambda A:np.array([A[:,g].mean(1) for g in grp]).T
def strip(cn,cp,title,name,show_y=True,legend=True):
    t=tab(cn,cp,CATS); print(title,'(ten networks)'); print(t.round(4).to_string())
    F=dict(FONT); H=76; AW=43; GC=8.5; L=13.5 if show_y else 2.5; W=L+AW+GC; AH=54; B=11
    fig=plt.figure(figsize=(W*MM,H*MM)); ax=fig.add_axes([L/W,B/H,AW/W,AH/H]); rng=np.random.default_rng(1); nn=len(CATS)
    for i,c in enumerate(CATS):
        yy=nn-1-i; mu,sd=cn[:,i].mean(),cn[:,i].std(ddof=1); zc=(cn[:,i]-mu)/sd; zp=(cp[:,i]-mu)/sd
        if i%2==0: ax.axhspan(yy-0.5,yy+0.5,color='#F4F4F4',zorder=0,lw=0)
        ax.scatter(zc,yy+0.17+rng.uniform(-0.08,0.08,len(zc)),s=7,color='#A8A8A8',lw=0,zorder=2); ax.scatter(zp,yy-0.17+rng.uniform(-0.08,0.08,len(zp)),s=8,color=net_color(c),lw=0,zorder=2)
        ax.plot([zp.mean()]*2,[yy-0.34,yy-0.02],color='black',lw=1.5,zorder=3,solid_capstyle='butt')
        r=t.loc[c]; star='**' if r.q<0.05 else ''
        ax.text(1.03,yy,mn(f'{r.g:+.2f}{star}'),transform=ax.get_yaxis_transform(),ha='left',va='center',fontsize=F['micro'],color='#222' if star else '#888',fontweight='bold' if c=='Reward' else 'normal')
    ax.axvline(0,color='#777',lw=0.7,ls=(0,(2,2)),zorder=1); ax.set_ylim(-0.5,nn-0.5); ax.set_yticks(range(nn)[::-1]); ax.set_yticklabels([short(c) for c in CATS] if show_y else [],fontsize=F['tick']); ax.tick_params(axis='y',length=0)
    for lab in ax.get_yticklabels():
        if lab.get_text()==short('Reward'): lab.set_fontweight('bold'); lab.set_color(net_color('Reward'))
    ax.set_xticklabels([mn(int(v)) for v in ax.get_xticks()])
    ax.tick_params(axis='x',labelsize=F['tick'],width=0.8,length=3); ax.spines[['top','right','left']].set_visible(False); ax.spines['bottom'].set_linewidth(0.8)
    ax.set_xlabel('z (control mean 0, SD 1)',fontsize=F['axis_label']); ax.text(1.03,1.0+10/72/(AH*MM),"$g$",transform=ax.transAxes,ha='left',va='bottom',fontsize=F['micro'],color='#222')
    ax.set_title(title,fontsize=F['annotation'],loc='left',pad=10,color='#333')
    h=[Line2D([],[],ls='none',marker='o',ms=2.8,color='#A8A8A8',label='controls'),Line2D([],[],ls='none',marker='o',ms=2.8,color='#555',label='patients'),Line2D([],[],color='black',lw=1.5,label='patient mean')]
    if legend: fig.legend(handles=h,loc='upper left',bbox_to_anchor=(0.5/W,1-0.3/H),ncol=3,frameon=False,fontsize=F['micro'],handlelength=1.0,handletextpad=0.3,columnspacing=0.7,borderaxespad=0.0)
    save(fig,name); return W
(a,b),(c_,d_)=X['Connection strength'],X['Eigenvector centrality']
print('widths',strip(avg(a),avg(b),'Connection strength','SFig3b_strength_networks_v9'),strip(avg(c_),avg(d_),'Eigenvector centrality','SFig3c_ec_networks_v9',show_y=False,legend=False))
# ------------------------------------------------------------------ d: NAc coupling with the other 23 structures (Supplementary Table 2)
kN=keys.index('NAc'); TC=tdist.ppf(0.975,14); rows=[]
for j,k in enumerate(keys):
    if j==kN: continue
    c,p=Bn[:,kN,j],Bp[:,kN,j]
    rows.append(dict(key=k,hc=c.mean(),pt=p.mean(),hc_ci=TC*c.std(ddof=1)/np.sqrt(len(c)),pt_ci=TC*p.std(ddof=1)/np.sqrt(len(p)),p0c=ttest_1samp(c,0).pvalue,p0p=ttest_1samp(p,0).pvalue,g=hedges(p,c),p=mannwhitneyu(p,c,alternative='two-sided').pvalue))
T2=pd.DataFrame(rows).set_index('key')
for a_,b_ in (('p0c','q0c'),('p0p','q0p'),('p','q')): T2[b_]=multipletests(T2[a_],method='fdr_bh')[1]
T2=T2.sort_values('g'); print(T2[['hc','q0c','pt','q0p','g','q']].round(3).to_string())
print('d | positive at q<0.05: controls',int(((T2.q0c<0.05)&(T2.hc>0)).sum()),'patients',int(((T2.q0p<0.05)&(T2.pt>0)).sum()),'| negative at q<0.05: patients',int(((T2.q0p<0.05)&(T2.pt<0)).sum()),'| lower in patients at q<0.05:',int((T2.q<0.05).sum()))
r4=lambda v:round(float(v),4); g4=lambda v:float(f'{v:.4g}')
NETNAME={'DMN':'Default mode','Sal':'Salience','Att':'Attention','Reg':'Regulation','Exec':'Execution'}      # network names as in Supplementary Table 2 and in results/ROI_pairs_946_patients_vs_controls.csv
pd.DataFrame([dict(structure=k,label=ab(k),network=NETNAME.get(short(kcat[k]),short(kcat[k])),mean_controls=r4(r.hc),sd_controls=r4(Bn[:,kN,keys.index(k)].std(ddof=1)),q_controls_vs_zero=g4(r.q0c),
                   mean_patients=r4(r.pt),sd_patients=r4(Bp[:,kN,keys.index(k)].std(ddof=1)),q_patients_vs_zero=g4(r.q0p),hedges_g=r4(r.g),mann_whitney_p=g4(r.p),bh_q_23=g4(r.q),
                   **{'q_lt_0.05_shown_in_fig2d':bool(r.q<0.05)}) for k,r in T2.iterrows()]).to_csv(f'{ROOT}/results/NAc_coupling_23_structures.csv',index=False)
GREY='#8C8C8C'; W,H=85.0,84.0; LBL=11.5; GC=10.0; B=9.5; TOP=8.0; n=len(T2); D=0.21
fig=plt.figure(figsize=(W*MM,H*MM)); ax=fig.add_axes([LBL/W,B/H,(W-LBL-GC)/W,(H-B-TOP)/H])
def mark(x,yy,ci,col,filled):
    ax.plot([x-ci,x+ci],[yy,yy],color=col,lw=0.7,zorder=2,solid_capstyle='butt'); ax.scatter([x],[yy],s=11,color=col if filled else 'white',edgecolors=col,lw=0.8,zorder=3)
for i,(k,r) in enumerate(T2.iterrows()):
    yy=n-1-i
    if i%2==0: ax.axhspan(yy-0.5,yy+0.5,color='#F4F4F4',zorder=0,lw=0)
    mark(r.hc,yy+D,r.hc_ci,GREY,r.q0c<0.05); mark(r.pt,yy-D,r.pt_ci,net_color(kcat[k]),r.q0p<0.05)
    star='**' if r.q<0.05 else ''
    ax.text(1.03,yy,mn(f'{r.g:+.2f}{star}'),transform=ax.get_yaxis_transform(),ha='left',va='center',fontsize=FONT['micro'],color='#222' if star else '#888')
ax.axvline(0,color='k',lw=0.5,zorder=1); ax.set_ylim(-0.5,n-0.5); ax.set_yticks(range(n)[::-1]); ax.set_yticklabels([ab(k) for k in T2.index],fontsize=FONT['micro']); ax.tick_params(axis='y',length=0,pad=2)
ax.set_xlim(-0.26,0.46); ax.set_xticks([-0.2,0,0.2,0.4]); ax.set_xticklabels([mn(f'{v:.1f}') if v else '0' for v in ax.get_xticks()])
ax.tick_params(axis='x',labelsize=FONT['tick'],width=0.8,length=3); ax.spines[['top','right','left']].set_visible(False); ax.spines['bottom'].set_linewidth(0.8)
ax.set_xlabel('NAc coupling (Fisher $z$)',fontsize=FONT['axis_label']); ax.text(1.03,1.0+2/72/((H-B-TOP)*MM),'$g$',transform=ax.transAxes,ha='left',va='bottom',fontsize=FONT['micro'],color='#222')
h=[Line2D([],[],ls='none',marker='o',ms=3.4,mfc=GREY,mec=GREY,mew=0.8,label='controls'),Line2D([],[],ls='none',marker='o',ms=3.4,mfc='#555',mec='#555',mew=0.8,label='patients'),
   Line2D([],[],ls='none',marker='o',ms=3.4,mfc='white',mec='#555',mew=0.8,label='not different from zero')]
fig.legend(handles=h,loc='upper left',bbox_to_anchor=(0.5/W,1-0.3/H),ncol=3,frameon=False,fontsize=FONT['micro'],handlelength=1.0,handletextpad=0.3,columnspacing=0.9,borderaxespad=0.0)
save(fig,'SFig3d_nac_coupling_v2')
# ------------------------------------------------------------------ e: circular connectome of the 946 ROI pairs (q < 0.05)
import roi_data as G
dn,dp=G.dn,G.dp; common=sorted(c for c in G.common if 'NAc_both' not in c); roi_list=sorted({r for c in common for r in c.split('_vs_')}); roi_cat={r:G.getcat(r) for r in roi_list}
def label(roi):
    if roi.startswith('CerebraA_NAc'): return {'L':'NAc l','R':'NAc r','both':'NAc bilat.'}[roi.split('_')[-1]]
    r=roi.replace('atlas.','')
    if r.startswith('networks.'):
        name=r.split('.')[2]; hemi=re.search(r'\((L|R)\)',name); base_=name.split(' (')[0].strip()
        base_={'AInsula':'AIns'}.get(base_,base_); return f'{base_} {hemi.group(1).lower()}' if hemi else base_
    r=r.split(' (')[0]
    for a_,b_ in [('Hippocampus','Hipp'),('Amygdala','Amyg'),('Thalamus','Thal'),('Caudate','Caud'),('Putamen','Put'),('Pallidum','Pall'),('Brain-Stem','BStem'),('IFG oper','IFGop'),('IFG tri','IFGtri')]: r=r.replace(a_,b_)
    return r.strip()
rows=[{'edge':col,'p':mannwhitneyu(dp[col].values,dn[col].values,alternative='two-sided').pvalue,'g':hedges(dp[col].values,dn[col].values)} for col in common]
edges=pd.DataFrame(rows); edges['q']=multipletests(edges.p,method='fdr_bh')[1]; sig=edges[edges.q<0.05]
df_roi=pd.DataFrame({'ROI':roi_list}); df_roi['Category']=df_roi.ROI.map(roi_cat); df_roi['Order']=df_roi.Category.map(lambda v: CATS.index(v) if v in CATS else 99)
df_roi=df_roi.sort_values(['Order','ROI']).reset_index(drop=True); pos={r:i for i,r in enumerate(df_roi.ROI)}; N=len(df_roi); R0=10.0
ang=np.array([np.pi/2-i*2*np.pi/N for i in range(N)]); Xc,Yc=R0*np.cos(ang),R0*np.sin(ang)
deg={r:0 for r in roi_list}
for e in sig.edge: a_,b_=e.split('_vs_'); deg[a_]+=1; deg[b_]+=1
W,H=92.0,84.0; S=2.6; LEG=5.0; CX=48.9      # S = mm per data unit (node circle radius 26 mm); CX = centre from the left edge, mm (long network names sit on the left)
fig=plt.figure(figsize=(W*MM,H*MM)); ax=fig.add_axes([0,LEG/H,1,(H-LEG)/H]); ax.axis('off')
for _,r in sig.iterrows():
    a_,b_=r.edge.split('_vs_'); i,j=pos[a_],pos[b_]; col='#C0504D' if r.g>0 else '#4A7EBB'
    lw=0.15+min(abs(r.g),2.0)*0.36; al=0.14+min(abs(r.g),2.0)*0.16
    v=np.array([[Xc[i],Yc[i]],[0,0],[Xc[j],Yc[j]]]); tt=np.linspace(0,1,40)[:,None]; cv=(1-tt)**2*v[0]+2*(1-tt)*tt*v[1]*0.35+tt**2*v[2]
    ax.plot(cv[:,0],cv[:,1],color=col,lw=lw,alpha=al,zorder=2,solid_capstyle='round')
for i,r in df_roi.iterrows():
    c=net_color(r.Category); ax.scatter(Xc[i],Yc[i],s=5+deg[r.ROI]*0.9,color=c,zorder=10,edgecolors='white',linewidths=0.5)
    a_=np.degrees(ang[i])%360; ha,rot=('right',a_-180) if 90<a_<270 else ('left',a_)
    ax.text(Xc[i]*1.075,Yc[i]*1.075,label(r.ROI),fontsize=FONT['micro'],ha=ha,va='center',rotation=rot,rotation_mode='anchor',color=c,zorder=11,fontweight='bold' if r.Category=='Reward' else 'normal')
start=0; RING=1.38
for cat in CATS:
    n=int((df_roi.Category==cat).sum())
    if n==0: continue
    th1=np.degrees(ang[start])+(360/N)/2; th2=np.degrees(ang[start+n-1])-(360/N)/2
    if th2>th1: th1,th2=th2,th1
    ax.add_patch(mpatches.Wedge((0,0),R0*RING,th2+0.6,th1-0.6,width=0.36,color=net_color(cat),alpha=0.6,zorder=1,lw=0))
    mid=np.radians((th1+th2)/2); rr=R0*(RING+0.07); cx_=np.cos(mid); ha_='left' if cx_>0.25 else ('right' if cx_<-0.25 else 'center')
    ax.text(rr*np.cos(mid),rr*np.sin(mid),short(cat),ha=ha_,va='center',fontsize=FONT['stat_inset'],fontweight='bold',color=net_color(cat))
    start+=n
hh=(H-LEG)/2/S; ax.set_xlim(-CX/S,(W-CX)/S); ax.set_ylim(-hh,hh)
fig.legend(handles=[Line2D([0],[0],color='#C0504D',lw=1.4,label=f"patients > controls ({int((sig.g>0).sum())} pair{'s' if (sig.g>0).sum()!=1 else ''})"),
                    Line2D([0],[0],color='#4A7EBB',lw=1.4,label=f"patients < controls ({int((sig.g<0).sum())} pairs)")],
           loc='lower center',bbox_to_anchor=(0.5,0.0),ncol=2,fontsize=FONT['micro'],frameon=False,handlelength=1.6,columnspacing=1.2)
print(f'  circos: {len(sig)}/{len(edges)} pairs q<0.05 ({int((sig.g<0).sum())} lower, {int((sig.g>0).sum())} higher)')
nacp=sig[sig.edge.str.contains('NAc')].sort_values('g'); print('  NAc pairs at q<0.05:',len(nacp),'| largest:',nacp.edge.iloc[0],round(nacp.g.iloc[0],2),round(nacp.q.iloc[0],3))
save(fig,'SFig3e_circos_q_v3')
