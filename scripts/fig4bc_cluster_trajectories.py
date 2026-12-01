"""Fig 4 bottom row, v2 (2026-11-19): d trajectories (3 clusters) and e outcome split for the R putamen only, sized to share one 178-mm row.
    Fig4d_trajectories_v2          132 x 42 mm   R angular gyrus, R putamen, L lingual gyrus; patients (grey, red mean ± 95% CI), control mean dashed; paired t
    Fig4e_putamen_by_outcome       46 x 42 mm    R putamen by 6-month outcome; relapsers' month-3 points: filled = scanned before relapse, open = scanned after relapse
    SFig_rsfc_by_outcome           92 x 42 mm    R angular gyrus and L lingual gyrus by outcome (moved from the main figure)
Stats as in fig4_panels.py: Mann-Whitney on the day-7 change and the month-3 level; group x time likelihood-ratio test (LMM, random intercept).
Relapse days (from LIFU) and month-3 scan days from scan_intervals.csv: relapsers 4, 14, 17 scanned 48, 41, 23 d after relapse; 7, 9 scanned 18, 15 d before."""
import sys, json, numpy as np, pandas as pd, matplotlib, warnings; warnings.filterwarnings('ignore')
matplotlib.use('Agg'); from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats
import statsmodels.formula.api as smf
from helpers.fig_style import apply_base_style, FONT
apply_base_style(); plt.rcParams['mathtext.default']='regular'
MM=1/25.4; TP=['baseline','7d','3m']; TPL=['Baseline','Day 7','Month 3']; x=np.arange(3); tcrit=stats.t.ppf(0.975,14)
C_R,C_N='#D55E00','#0072B2'; RELDAY={4:77,7:105,9:113,14:77,17:74}; REL=set(RELDAY)
si=pd.read_csv('data/scan_intervals.csv').set_index('subject'); AFTER={s for s,d in RELDAY.items() if si.loc[s,'sonic_to_3m']>d}
fmt=lambda p:'< 0.001' if p<0.001 else f'= {p:.3f}'
long=pd.read_csv('maps/cluster_means_long.csv'); ref=json.load(open('maps/cluster_hc15_ref.json'))
CL={'AG':('AG_R_decrease_7d','R angular gyrus'),'PUT':('Putamen_R_increase_3m','R putamen'),'LING':('Lingual_L_increase_3m','L lingual gyrus')}
def save(fig,name): fig.savefig(f'figs/{name}.png',dpi=300,facecolor='white'); fig.savefig(f'figs/{name}.pdf'); plt.close(fig); print('saved',name)
def style(ax,ylab):
    ax.spines[['top','right']].set_visible(False); ax.axhline(0,color='k',lw=0.4)
    ax.set_xticks(x); ax.set_xticklabels(TPL,fontsize=FONT['tick']); ax.set_xlim(-0.3,2.3); ax.set_ylim(-0.32,0.45); ax.tick_params(axis='y',labelsize=FONT['tick'])
    if ylab: ax.set_ylabel('NAc coupling (Fisher $z$)',fontsize=FONT['axis_label'])
# ------------------------------------------------------------ d: trajectories
fig=plt.figure(figsize=(132*MM,42*MM))
for j,key in enumerate(['AG','PUT','LING']):
    cl,title=CL[key]; g=long[long.cluster==cl]; ax=fig.add_axes([0.085+j*0.31,0.17,0.25,0.70]); style(ax,j==0)
    ax.axhline(ref[cl][0],color='#777',lw=1.0,ls='--',zorder=1); ax.text(-0.25,ref[cl][0],'controls',fontsize=FONT['micro_small'],color='#777',va='bottom',ha='left')
    w=g.pivot(index='subject',columns='timepoint',values='z')[TP]
    for _,r in w.iterrows(): ax.plot(x,r.values,color='#CDD1D5',lw=0.6,zorder=2)
    ax.errorbar(x,w.mean().values,yerr=w.sem().values*tcrit,color='#B2182B',lw=1.5,marker='o',ms=3.2,capsize=1.8,zorder=3)
    p7=stats.ttest_rel(w['7d'],w['baseline']).pvalue; p3=stats.ttest_rel(w['3m'],w['baseline']).pvalue; p73=stats.ttest_rel(w['3m'],w['7d']).pvalue
    shown=[t for t,p in [(f'day 7 vs baseline p {fmt(p7)}',p7),(f'month 3 vs baseline p {fmt(p3)}',p3),(f'month 3 vs day 7 p {fmt(p73)}',p73)] if p<0.05]   # p < 0.05 only
    ax.text(0.98,0.03,'\n'.join(shown),transform=ax.transAxes,fontsize=FONT['micro_small'],va='bottom',ha='right',color='#333',linespacing=1.25)
    ax.set_title(title,fontsize=FONT['annotation'],loc='left',pad=3)
save(fig,'Fig4b_trajectories_v3')
# ------------------------------------------------------------ outcome-split panel
def outcome_panel(ax,key,ylab,legend,mark_after=False):
    cl,title=CL[key]; g=long[long.cluster==cl]; w=g.pivot(index='subject',columns='timepoint',values='z')[TP]; isR=w.index.isin(REL); style(ax,ylab)
    for grp,col,name in [(~isR,C_N,'no relapse (n = 10)'),(isR,C_R,'relapse (n = 5)')]:
        W=w[grp]
        for s,r in W.iterrows():
            ax.plot(x,r.values,color=col,alpha=0.28,lw=0.6)
            if mark_after and s in REL:
                ax.plot(2,r['3m'],marker='o',ms=2.6,mfc='white' if s in AFTER else col,mec=col,mew=0.6,alpha=0.9,zorder=4,ls='none')
        ax.errorbar(x+(0.04 if col==C_R else -0.04),W.mean().values,yerr=W.sem().values,color=col,lw=1.5,marker='o',ms=3.2,capsize=1.8,label=name,zorder=3)
    d7=w['7d']-w['baseline']; p_d7=stats.mannwhitneyu(d7[isR],d7[~isR]).pvalue; p_m3=stats.mannwhitneyu(w['3m'][isR],w['3m'][~isR]).pvalue
    lg=g.copy(); lg['rel']=lg.subject.isin(REL).astype(int); lg['tp']=pd.Categorical(lg.timepoint,TP)
    m1=smf.mixedlm('z ~ C(tp)*rel',lg,groups=lg['subject']).fit(reml=False); m0=smf.mixedlm('z ~ C(tp)+rel',lg,groups=lg['subject']).fit(reml=False); p_int=stats.chi2.sf(2*(m1.llf-m0.llf),2)
    # in-panel text: only comparisons with p < 0.05 (the others are reported in the text and legend)
    shown=[t for t,p in [(f'month 3, Mann-Whitney p {fmt(p_m3)}',p_m3),(f'day-7 change, Mann-Whitney p {fmt(p_d7)}',p_d7),(f'group × time p {fmt(p_int)}',p_int)] if p<0.05]
    if shown: ax.text(0.98,0.03,'\n'.join(shown),transform=ax.transAxes,fontsize=FONT['micro_small'],va='bottom',ha='right',color='#333',linespacing=1.25)
    ax.set_ylim(-0.32,0.58)   # head-room for the legend
    ax.set_title(title,fontsize=FONT['annotation'],loc='left',pad=3)
    if legend:
        h=[Line2D([],[],color=C_N,lw=1.5,marker='o',ms=3,label='no relapse (n = 10)'),Line2D([],[],color=C_R,lw=1.5,marker='o',ms=3,label='relapse (n = 5)')]
        if mark_after: h+=[Line2D([],[],color=C_R,ls='none',marker='o',ms=2.6,mfc='white',mew=0.6,label='scanned after relapse')]
        ax.legend(handles=h,loc='upper left',frameon=False,fontsize=FONT['micro_small'],handlelength=1.3,borderaxespad=0.1,labelspacing=0.25)
    print(f'  {title}: relapse {w[isR].mean().round(3).tolist()}, no relapse {w[~isR].mean().round(3).tolist()}; month 3 p={p_m3:.3f}, day-7 change p={p_d7:.3f}, group x time p={p_int:.3f}')
fig=plt.figure(figsize=(46*MM,42*MM)); ax=fig.add_axes([0.235,0.17,0.735,0.70]); outcome_panel(ax,'PUT',True,True,mark_after=False); save(fig,'Fig4c_putamen_by_outcome_v2')
fig=plt.figure(figsize=(92*MM,42*MM))
for j,key in enumerate(['AG','LING']):
    ax=fig.add_axes([0.125+j*0.45,0.17,0.37,0.70]); outcome_panel(ax,key,j==0,j==0)
save(fig,'SFig_rsfc_by_outcome')
print('relapsers scanned after relapse at month 3:',sorted(AFTER),'| before:',sorted(REL-AFTER))
