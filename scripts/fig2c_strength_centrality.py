"""Fig 2 v6 (SL 2026-11-23): connection strength and eigenvector centrality, participation coefficient dropped.
Both metrics come from one graph: the 24-structure matrix (left and right merged; net44.Bn/Bp), positive weights.
  connection strength     mean positive connectivity of a structure with the other 23
  eigenvector centrality  leading eigenvector of the positive-weight 24 x 24 matrix (unit norm)
Group comparison: Mann-Whitney U, Hedges' g (patients - controls), Benjamini-Hochberg across the 24 structures (main) or the ten networks (supplement).
Outputs (print size):
  SFig4a_strength_ec_24_v6   68 x 105 mm  two columns sharing the structure labels, ranked by connection strength
  Fig2d_strength_ec_v6    68 x 105 mm  strength g against centrality g, one point per structure
  SFig4b_strength_networks_v6 / _b     98 / 82 x 124 mm  network level: structure values averaged within each of the ten networks; every participant shown (z against controls)
Tables: maps/strength_ec_24.csv, maps/strength_ec_10networks.csv"""
import numpy as np, pandas as pd
from net44 import *
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from helpers.fig_style import apply_base_style, FONT, net_color, NETWORK_ORDER, short
apply_base_style(); MM=1/25.4
def save(fig,name): fig.savefig(f'figs/{name}.png',dpi=300,facecolor='white'); fig.savefig(f'figs/{name}.pdf',dpi=600); plt.close(fig); print('saved',name)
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
SHORTN={'NAc':'Nucleus accumbens','FOrb':'Orbitofrontal','IFG oper':'Inferior frontal, opercular','IFG tri':'Inferior frontal, triangular','Brain-Stem':'Brainstem','aPaHC':'Parahippocampal, anterior','pPaHC':'Parahippocampal, posterior',
        'DefaultMode.LP':'Lateral parietal','DefaultMode.MPFC':'Medial prefrontal','DefaultMode.PCC':'Posterior cingulate','DorsalAttention.FEF':'Frontal eye field','DorsalAttention.IPS':'Intraparietal sulcus',
        'FrontoParietal.LPFC':'Lateral prefrontal','FrontoParietal.PPC':'Posterior parietal','Salience.ACC':'Anterior cingulate','Salience.AInsula':'Anterior insula','Salience.RPFC':'Rostral prefrontal','Salience.SMG':'Supramarginal gyrus'}
sn=lambda k:SHORTN.get(k,k)
out=pd.DataFrame({'structure':keys,'network':[short(kcat[k]) for k in keys]})
for k,t in T.items():
    tag='strength' if 'strength' in k else 'centrality'
    for c in ['hc','pt','g','p','q']: out[f'{tag}_{c}']=t.loc[keys,c].values
out=out.sort_values('strength_g'); out.to_csv('maps/strength_ec_24.csv',index=False); pd.set_option('display.width',250); print(out.round(3).to_string(index=False))
for k,t in T.items(): print(k,'| q<0.05 lower:',int(((t.q<0.05)&(t.g<0)).sum()),'higher:',int(((t.q<0.05)&(t.g>0)).sum()),'| largest:',t.g.idxmin(),round(t.g.min(),2))
# ------------------------------------------------------------------ main, variant 1: two lollipop columns
order=T['Connection strength'].sort_values('g').index.tolist(); y=np.arange(m)[::-1]
W,H=68.0,105.0; fig=plt.figure(figsize=(W*MM,H*MM)); LAB=29.5; CW=(W-LAB-1.5-2.5)/2
for j,(title,t) in enumerate(T.items()):
    ax=fig.add_axes([(LAB+j*(CW+2.5))/W,9.5/H,CW/W,88/H]); t=t.loc[order]
    for yi,(k,r) in zip(y,t.iterrows()):
        c=net_color(kcat[k]); ax.plot([0,r.g],[yi,yi],color=c,lw=1.1,solid_capstyle='butt',zorder=2); ax.scatter([r.g],[yi],s=13,color=c if r.q<0.05 else 'white',edgecolors=c,lw=0.8,zorder=3)
    ax.axvline(0,color='k',lw=0.5); ax.set_yticks(y); ax.set_yticklabels([sn(k) for k in order] if j==0 else [],fontsize=FONT['micro'])
    if j==0:
        for tl,k in zip(ax.get_yticklabels(),order):
            if k=='NAc': tl.set_fontweight('bold'); tl.set_color(net_color('Reward'))
    ax.set_xlim(-2.0,1.75) if j else ax.set_xlim(-2.0,0.35); ax.set_xticks([-2,-1,0,1] if j else [-2,-1,0]); ax.set_ylim(-0.7,m-0.3)
    ax.tick_params(axis='x',labelsize=FONT['tick'],width=0.6,length=2); ax.tick_params(axis='y',length=0,pad=2); ax.spines[['top','right','left']].set_visible(False)
    ax.set_title(title.replace(' ','\n'),fontsize=FONT['annotation'],loc='left',pad=3,linespacing=1.1)
fig.text((LAB+CW+1.25)/W,1.2/H,"Hedges' $g$ (patients − controls)",ha='center',va='bottom',fontsize=FONT['axis_label'])
save(fig,'SFig4a_strength_ec_24_v6')
# ------------------------------------------------------------------ main, variant 2: scatter
W,H=68.0,105.0; fig=plt.figure(figsize=(W*MM,H*MM)); ax=fig.add_axes([11/W,10/H,54.5/W,90/H]); ts,te=T['Connection strength'],T['Eigenvector centrality']
ax.axhline(0,color='#999',lw=0.5,zorder=1); ax.axvline(0,color='#999',lw=0.5,zorder=1)
OFF={'NAc':(4,-7,'left'),'Caudate':(4,-3,'left'),'FOrb':(-4,-1,'right'),'Thalamus':(4,0,'left'),'Amygdala':(4,4,'left'),'Putamen':(-4,1,'right'),'DefaultMode.MPFC':(4,0,'left')}   # SL 2026-11-25: intraparietal sulcus and supramarginal gyrus labels removed; labels name the filled symbols and the NAc
for k in keys:
    c=net_color(kcat[k]); both=ts.q[k]<0.05 and te.q[k]<0.05; one=ts.q[k]<0.05 or te.q[k]<0.05
    ax.scatter(ts.g[k],te.g[k],s=34 if k=='NAc' else 17,color=c if both else 'white',edgecolors=c,lw=0.9,zorder=4 if k=='NAc' else 3)
    if k in OFF:
        dx,dy,ha=OFF[k]; ax.annotate(sn(k),(ts.g[k],te.g[k]),xytext=(dx,dy),textcoords='offset points',ha=ha,va='center',fontsize=FONT['micro'] if k!='NAc' else FONT['annotation'],fontweight='bold' if k=='NAc' else 'normal',color=net_color('Reward') if k=='NAc' else '#333')
ax.set_xlim(-1.95,0.2); ax.set_ylim(-1.9,1.75); ax.set_aspect('equal',adjustable='box',anchor='SW'); ax.set_xticks([-1.5,-1,-0.5,0]); ax.set_yticks([-1.5,-1,-0.5,0,0.5,1,1.5])
ax.tick_params(labelsize=FONT['tick'],width=0.6,length=2); ax.spines[['top','right']].set_visible(False)
ax.set_xlabel("Connection strength, Hedges' $g$",fontsize=FONT['axis_label']); ax.set_ylabel("Eigenvector centrality, Hedges' $g$",fontsize=FONT['axis_label'])
h=[Line2D([],[],ls='none',marker='o',ms=3.6,color='#555',label='q < 0.05, both'),Line2D([],[],ls='none',marker='o',ms=3.6,mfc='white',mec='#555',mew=0.8,label='other')]
ax.legend(handles=h,loc='upper left',bbox_to_anchor=(0.0,1.0),frameon=False,fontsize=FONT['micro'],handletextpad=0.2,borderaxespad=0.2,labelspacing=0.3)
save(fig,'Fig2c_strength_ec_v7')
# ------------------------------------------------------------------ supplement: ten networks, every participant
CATS=NETWORK_ORDER; grp=[[i for i,k in enumerate(keys) if kcat[k]==c] for c in CATS]; avg=lambda A:np.array([A[:,g].mean(1) for g in grp]).T
rowsN=[]
def strip(cn,cp,title,name,show_y=True,legend=True):
    t=tab(cn,cp,CATS); print(title,'(ten networks)'); print(t.round(4).to_string()); rowsN.append(t.assign(metric=title))
    F={k:v*1.3 for k,v in FONT.items()}; H=124; W=98 if show_y else 82; L=18 if show_y else 2; AW=67
    fig=plt.figure(figsize=(W*MM,H*MM)); ax=fig.add_axes([L/W,15/H,AW/W,95/H]); rng=np.random.default_rng(1); nn=len(CATS)
    for i,c in enumerate(CATS):
        yy=nn-1-i; mu,sd=cn[:,i].mean(),cn[:,i].std(ddof=1); zc=(cn[:,i]-mu)/sd; zp=(cp[:,i]-mu)/sd
        if i%2==0: ax.axhspan(yy-0.5,yy+0.5,color='#F4F4F4',zorder=0,lw=0)
        ax.scatter(zc,yy+0.17+rng.uniform(-0.08,0.08,len(zc)),s=12,color='#A8A8A8',lw=0,zorder=2); ax.scatter(zp,yy-0.17+rng.uniform(-0.08,0.08,len(zp)),s=14,color=net_color(c),lw=0,zorder=2)
        ax.plot([zp.mean()]*2,[yy-0.34,yy-0.02],color='black',lw=1.8,zorder=3,solid_capstyle='butt')
        r=t.loc[c]; star='**' if r.q<0.05 else ''
        ax.text(1.03,yy,f'{r.g:+.2f}{star}'.replace('-','−'),transform=ax.get_yaxis_transform(),ha='left',va='center',fontsize=F['micro'],color='#222' if star else '#888',fontweight='bold' if c=='Reward' else 'normal')
    ax.axvline(0,color='#777',lw=0.7,ls=(0,(2,2)),zorder=1); ax.set_ylim(-0.5,nn-0.5); ax.set_yticks(range(nn)[::-1]); ax.set_yticklabels([short(c) for c in CATS] if show_y else [],fontsize=F['tick']); ax.tick_params(axis='y',length=0)
    for lab in ax.get_yticklabels():
        if lab.get_text()==short('Reward'): lab.set_fontweight('bold'); lab.set_color(net_color('Reward'))
    ax.tick_params(axis='x',labelsize=F['tick'],width=0.8,length=3); ax.spines[['top','right','left']].set_visible(False); ax.spines['bottom'].set_linewidth(0.8)
    ax.set_xlabel('z (control mean 0, SD 1)',fontsize=F['axis_label']); ax.text(1.03,1.0+16/72/(H*MM*95/H),"$g$",transform=ax.transAxes,ha='left',va='bottom',fontsize=F['micro'],color='#222')
    ax.set_title(title,fontsize=F['annotation'],loc='left',pad=16,color='#333')
    h=[Line2D([],[],ls='none',marker='o',ms=3.6,color='#A8A8A8',label='controls'),Line2D([],[],ls='none',marker='o',ms=3.6,color='#555',label='patients'),Line2D([],[],color='black',lw=1.8,label='patient mean')]
    if legend: ax.legend(handles=h,loc='lower left',bbox_to_anchor=(-0.02,0.985),ncol=3,frameon=False,fontsize=F['micro'],handlelength=1.0,handletextpad=0.35,columnspacing=0.8,borderaxespad=0.1)
    save(fig,name)
(a,b),(c_,d_)=X['Connection strength'],X['Eigenvector centrality']
strip(avg(a),avg(b),'Connection strength','SFig4b_strength_networks_v6'); strip(avg(c_),avg(d_),'Eigenvector centrality','SFig4c_ec_networks_v6',show_y=False,legend=False)
pd.concat(rowsN).to_csv('maps/strength_ec_10networks.csv')
