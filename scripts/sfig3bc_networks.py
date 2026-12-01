"""Supplementary Fig. 3b, c (2026-11-26): the ten-network panels of fig2c_strength_centrality.py redrawn at 62 and 46 x 105 mm so that
the ranking (a) and the two network panels (b, c) share one row and the circular connectome (d) follows. Same data, tests and colours."""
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
# ------------------------------------------------------------------ supplement: ten networks, every participant
CATS=NETWORK_ORDER; grp=[[i for i,k in enumerate(keys) if kcat[k]==c] for c in CATS]; avg=lambda A:np.array([A[:,g].mean(1) for g in grp]).T
rowsN=[]
def strip(cn,cp,title,name,show_y=True,legend=True):
    t=tab(cn,cp,CATS); print(title,'(ten networks)'); print(t.round(4).to_string()); rowsN.append(t.assign(metric=title))
    F=dict(FONT); H=105; W=62 if show_y else 46; L=17 if show_y else 2; AW=33; AH=80
    fig=plt.figure(figsize=(W*MM,H*MM)); ax=fig.add_axes([L/W,12/H,AW/W,AH/H]); rng=np.random.default_rng(1); nn=len(CATS)
    for i,c in enumerate(CATS):
        yy=nn-1-i; mu,sd=cn[:,i].mean(),cn[:,i].std(ddof=1); zc=(cn[:,i]-mu)/sd; zp=(cp[:,i]-mu)/sd
        if i%2==0: ax.axhspan(yy-0.5,yy+0.5,color='#F4F4F4',zorder=0,lw=0)
        ax.scatter(zc,yy+0.17+rng.uniform(-0.08,0.08,len(zc)),s=7,color='#A8A8A8',lw=0,zorder=2); ax.scatter(zp,yy-0.17+rng.uniform(-0.08,0.08,len(zp)),s=8,color=net_color(c),lw=0,zorder=2)
        ax.plot([zp.mean()]*2,[yy-0.34,yy-0.02],color='black',lw=1.5,zorder=3,solid_capstyle='butt')
        r=t.loc[c]; star='**' if r.q<0.05 else ''
        ax.text(1.03,yy,f'{r.g:+.2f}{star}'.replace('-','−'),transform=ax.get_yaxis_transform(),ha='left',va='center',fontsize=F['micro'],color='#222' if star else '#888',fontweight='bold' if c=='Reward' else 'normal')
    ax.axvline(0,color='#777',lw=0.7,ls=(0,(2,2)),zorder=1); ax.set_ylim(-0.5,nn-0.5); ax.set_yticks(range(nn)[::-1]); ax.set_yticklabels([short(c) for c in CATS] if show_y else [],fontsize=F['tick']); ax.tick_params(axis='y',length=0)
    for lab in ax.get_yticklabels():
        if lab.get_text()==short('Reward'): lab.set_fontweight('bold'); lab.set_color(net_color('Reward'))
    ax.tick_params(axis='x',labelsize=F['tick'],width=0.8,length=3); ax.spines[['top','right','left']].set_visible(False); ax.spines['bottom'].set_linewidth(0.8)
    ax.set_xlabel('z (control mean 0, SD 1)',fontsize=F['axis_label']); ax.text(1.03,1.0+12/72/(AH*MM),"$g$",transform=ax.transAxes,ha='left',va='bottom',fontsize=F['micro'],color='#222')
    ax.set_title(title,fontsize=F['annotation'],loc='left',pad=12,color='#333')
    h=[Line2D([],[],ls='none',marker='o',ms=2.8,color='#A8A8A8',label='controls'),Line2D([],[],ls='none',marker='o',ms=2.8,color='#555',label='patients'),Line2D([],[],color='black',lw=1.5,label='patient mean')]
    if legend: ax.legend(handles=h,loc='lower left',bbox_to_anchor=(-0.5,1.0),ncol=3,frameon=False,fontsize=F['micro'],handlelength=1.0,handletextpad=0.35,columnspacing=0.8,borderaxespad=0.1)
    save(fig,name)
(a,b),(c_,d_)=X['Connection strength'],X['Eigenvector centrality']
strip(avg(a),avg(b),'Connection strength','SFig3b_strength_networks_v7'); strip(avg(c_),avg(d_),'Eigenvector centrality','SFig3c_ec_networks_v7',show_y=False,legend=False)


