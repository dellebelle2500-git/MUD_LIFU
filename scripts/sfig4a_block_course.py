"""Supplementary Fig. 4a, b (v3, 2026-11-27): the two in-scanner craving panels for the regrouped supplementary figures
(nine figures to six, SL 2026-11-27). Content and statistics as in sfig_craving_panels.py (panels c and d there).
    a  rating across the five methamphetamine-cue blocks within each session (55 x 50 mm, unchanged)
    b  rating by cue category per session, redrawn 119 x 50 mm so that a and b share one row (was 178 x 52 mm on its own row)
Output: figs/SFig4a_block_course_v3, figs/SFig4b_cue_category_v3 (PNG 300 dpi + PDF)."""
import sys, numpy as np, pandas as pd, matplotlib, warnings; warnings.filterwarnings('ignore')
matplotlib.use('Agg'); from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import stats
import statsmodels.formula.api as smf, statsmodels.api as sm
from helpers.fig_style import apply_base_style, FONT
apply_base_style(); plt.rcParams['mathtext.default']='regular'
MM=1/25.4
TRIALS='data/FDCR_cue_craving_trials_long.csv'
TP=['baseline','7d','3m']; TPL={'baseline':'Baseline','7d':'Day 7','3m':'Month 3'}
C_TP={'baseline':'#9ECAE1','7d':'#4292C6','3m':'#08306B'}; C_NOREL,C_REL='#0072B2','#D55E00'; RELAPSE={4,7,9,14,17}
def pf(p): return 'p < 0.001' if p<0.001 else f'p = {p:.3f}'
def newfig(w_mm,h_mm,l,b,r,t):
    fig=plt.figure(figsize=(w_mm*MM,h_mm*MM)); ax=fig.add_axes([l,b,r-l,t-b]); ax.spines[['top','right']].set_visible(False)
    ax.tick_params(labelsize=FONT['tick'],width=0.6,length=2.5); return fig,ax
def save(fig,name): fig.savefig(f'figs/{name}.png',dpi=300,facecolor='white'); fig.savefig(f'figs/{name}.pdf'); plt.close(fig); print('saved',name)
df=pd.read_csv(TRIALS)   # the public file holds the analysed sessions only
dr=df[(df.condition=='Drug')&df.response.notna()].copy(); dr['hi']=(dr.response>=2).astype(int)
dr['drug_block']=dr.groupby(['subject','session'])['block'].rank(method='dense').astype(int)
sess=dr.groupby(['subject','timepoint']).agg(Drug=('response','mean'),hi=('hi','mean')).reset_index(); sess['relapse']=sess.subject.isin(RELAPSE)
print(f'trials analysed: {df.response.notna().sum()} of {len(df)}')
# ============================================================ c: within-session block course
b=dr.groupby(['subject','timepoint','drug_block']).response.mean().reset_index()
m0=smf.mixedlm('response ~ C(timepoint)+drug_block',b,groups=b.subject).fit(reml=False); m1=smf.mixedlm('response ~ C(timepoint)*drug_block',b,groups=b.subject).fit(reml=False)
p_slope=m0.pvalues['drug_block']; p_int=stats.chi2.sf(2*(m1.llf-m0.llf),2)
fig,ax=newfig(55,50,0.19,0.17,0.98,0.80)
for i,t in enumerate(TP):
    g=b[b.timepoint==t].groupby('drug_block').response; xx=g.mean().index+(i-1)*0.08
    ax.errorbar(xx,g.mean().values,yerr=g.sem().values,color=C_TP[t],marker='o',ms=2.8,lw=1.2,capsize=1.5,label=TPL[t])
ax.set_xticks(range(1,6)); ax.set_xlim(0.6,5.4); ax.set_ylim(1,2.6); ax.set_xlabel('Methamphetamine-cue block in session',fontsize=FONT['axis_label']); ax.set_ylabel('Craving rating (1-4)',fontsize=FONT['axis_label'])
ax.legend(frameon=False,fontsize=FONT['micro'],loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=3,handlelength=1.4,columnspacing=0.8,borderaxespad=0)
shown=[t for t,p in [(f'block (LMM): {pf(p_slope)}',p_slope),(f'block × session: {pf(p_int)}',p_int)] if p<0.05]
if shown: ax.text(0.98,0.97,'\n'.join(shown),transform=ax.transAxes,fontsize=FONT['micro'],ha='right',va='top',color='#333',linespacing=1.25)
print(f'  a: block slope {m0.params["drug_block"]:.3f} p={p_slope:.3f}; block x session p={p_int:.3f}')
save(fig,'SFig4a_block_course_v3')
# ============================================================ d: cue category
cat=dr.groupby(['timepoint','image_category_en','subject']).response.mean().reset_index()
base=cat[cat.timepoint=='baseline']; mc=smf.mixedlm('response ~ C(image_category_en)',base,groups=base.subject).fit(reml=False); m00=smf.mixedlm('response ~ 1',base,groups=base.subject).fit(reml=False)
p_cat=stats.chi2.sf(2*(mc.llf-m00.llf),cat.image_category_en.nunique()-1)
ma=smf.mixedlm('response ~ C(image_category_en)+C(timepoint)',cat,groups=cat.subject).fit(reml=False); mb=smf.mixedlm('response ~ C(image_category_en)*C(timepoint)',cat,groups=cat.subject).fit(reml=False)
p_cxt=stats.chi2.sf(2*(mb.llf-ma.llf),2*(cat.image_category_en.nunique()-1))
order=base.groupby('image_category_en').response.mean().sort_values(ascending=False).index
nimg=dr[dr.timepoint=='baseline'].groupby('image_category_en').image_id.nunique().reindex(order)
NICE={'injection scene':'Injection\nscene','syringe with drug':'Syringe\nwith drug','drug (crystal/powder)':'Crystal or\npowder','syringe/paraphernalia':'Syringe or\nparaphernalia','pipe':'Pipe\n',
      'use/dealing location':'Use or\ndealing place','packaged drug':'Packaged\ndrug','online sale advertisement':'Online sale\nadvert','tourniquet':'Tourniquet\n','injection marks/veins':'Injection\nmarks'}
fig,ax=newfig(119,50,0.075,0.29,0.995,0.86); x=np.arange(len(order)); w=0.27   # v3: 119 mm wide, beside panel a
for i,t in enumerate(TP):
    g=cat[cat.timepoint==t].groupby('image_category_en').response.agg(['mean','sem']).reindex(order)
    ax.bar(x+(i-1)*w,g['mean']-1,bottom=1,yerr=g['sem'],width=w*0.95,color=C_TP[t],label=TPL[t],capsize=1.0,error_kw={'lw':0.5,'capthick':0.5},edgecolor='none')
    for xi,v in zip(x,g['mean'].values):
        if v-1<0.02: ax.plot([xi+(i-1)*w-w*0.45,xi+(i-1)*w+w*0.45],[1.012,1.012],color=C_TP[t],lw=1.4,solid_capstyle='butt',clip_on=False)   # mean at the floor (all ratings 1)
ax.set_xticks(x); ax.set_xticklabels([f'{NICE.get(o,o)}\n(n = {n})' for o,n in zip(order,nimg)],fontsize=FONT['micro'],rotation=0)
ax.tick_params(axis='x',length=0,pad=2); ax.set_ylim(1,2.9); ax.set_xlim(-0.55,len(order)-0.45); ax.set_ylabel('Craving rating (1-4)',fontsize=FONT['axis_label'])
ax.legend(frameon=False,fontsize=FONT['micro'],loc='lower left',bbox_to_anchor=(0.0,1.0),ncol=3,handlelength=1.0,columnspacing=0.8,borderaxespad=0)
shown=[t for t,p in [(f'category at baseline (LMM): {pf(p_cat)}',p_cat),(f'category × session: {pf(p_cxt)}',p_cxt)] if p<0.05]
if shown: ax.text(0.995,1.02,';  '.join(shown),transform=ax.transAxes,fontsize=FONT['micro'],ha='right',va='bottom',color='#333')
gw=cat.pivot_table(index='image_category_en',columns='timepoint',values='response',aggfunc='mean')
print(f'  b: category p={p_cat:.4f}; category x session p={p_cxt:.3f}; lower than baseline at day 7 {int((gw["7d"]<gw["baseline"]).sum())}/10, month 3 {int((gw["3m"]<gw["baseline"]).sum())}/10')
save(fig,'SFig4b_cue_category_v3')
