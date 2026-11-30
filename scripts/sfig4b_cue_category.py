"""Supplementary Fig. 4b, v4 (2026-11-27, SL): craving rating by cue category per session as a bar plot of means with 95% confidence intervals.
Asterisks as in Fig 3e: Wilcoxon signed-rank test of each follow-up session against baseline within each category, shown only where p < 0.05,
no correction. The linear-mixed-model line of v3 is removed from the panel (SL: it does not belong on a bar plot of means).
Each patient's value is the mean of that patient's ratings for the images of the category shown in the session (40 of the 71 library images per session).
n under a label = number of images of that category in the library. Pipe (1 image) and tourniquet (3 images) were not shown to every patient in every session.
Output: figs/SFig4b_cue_category_v4 (119 x 50 mm), maps/sfig4b_category_tests.csv."""
import sys, numpy as np, pandas as pd, matplotlib, warnings; warnings.filterwarnings('ignore')
matplotlib.use('Agg'); from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt
from scipy import stats
from helpers.fig_style import apply_base_style, FONT
apply_base_style(); MM=1/25.4
TP=['baseline','7d','3m']; TPL={'baseline':'Baseline','7d':'Day 7','3m':'Month 3'}; C_TP={'baseline':'#9ECAE1','7d':'#4292C6','3m':'#08306B'}
def sig(p): return '***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else ''))
df=pd.read_csv('data/FDCR_cue_craving_trials_long.csv'); df=df[df.included_in_analysis=='yes']
dr=df[(df.condition=='Drug')&df.response.notna()]
cat=dr.groupby(['timepoint','image_category_en','subject']).response.mean().reset_index()
order=cat[cat.timepoint=='baseline'].groupby('image_category_en').response.mean().sort_values(ascending=False).index
nimg=dr.groupby('image_category_en').image_id.nunique().reindex(order)
W=cat.pivot_table(index=['image_category_en','subject'],columns='timepoint',values='response')
NICE={'injection scene':'Injection\nscene','syringe with drug':'Syringe\nwith drug','drug (crystal/powder)':'Crystal or\npowder','syringe/paraphernalia':'Syringe or\nparaphernalia','pipe':'Pipe\n',
      'use/dealing location':'Use or\ndealing place','packaged drug':'Packaged\ndrug','online sale advertisement':'Online sale\nadvert','tourniquet':'Tourniquet\n','injection marks/veins':'Injection\nmarks'}
fig=plt.figure(figsize=(119*MM,50*MM)); ax=fig.add_axes([0.075,0.29,0.92,0.57]); ax.spines[['top','right']].set_visible(False); ax.tick_params(labelsize=FONT['tick'],width=0.6,length=2.5)
x=np.arange(len(order)); w=0.27; rows=[]; top={}
for i,t in enumerate(TP):
    g=cat[cat.timepoint==t].groupby('image_category_en').response.agg(['mean','sem','count']).reindex(order); ci=1.96*g['sem'].fillna(0)
    lo=np.minimum(ci,g['mean']-1)                                        # the scale starts at 1, the lower arm stops there
    ax.bar(x+(i-1)*w,g['mean']-1,bottom=1,yerr=[lo,ci],width=w*0.95,color=C_TP[t],label=TPL[t],capsize=1.0,error_kw={'lw':0.5,'capthick':0.5},edgecolor='none')
    for xi,v in zip(x,g['mean'].values):
        if v-1<0.02: ax.plot([xi+(i-1)*w-w*0.45,xi+(i-1)*w+w*0.45],[1.012,1.012],color=C_TP[t],lw=1.4,solid_capstyle='butt',clip_on=False)   # mean at the floor
    top[t]=(g['mean']+ci).values; cnt=g['count'].values
    for c,m,s,n in zip(order,g['mean'],g['sem'],cnt): rows.append(dict(category=c,session=t,n_images=int(nimg[c]),n_patients=int(n),mean=m,ci95_low=m-1.96*(s if s==s else 0),ci95_high=m+1.96*(s if s==s else 0)))
T=pd.DataFrame(rows)
for k,c in enumerate(order):
    for i,t in enumerate(TP[1:],start=1):
        a=W.loc[c][['baseline',t]].dropna(); p=stats.wilcoxon(a['baseline'],a[t])[1]
        T.loc[(T.category==c)&(T.session==t),['n_pairs','p_vs_baseline']]=[len(a),p]
        if sig(p): ax.text(k+(i-1)*w,top[t][k]+0.03,sig(p),ha='center',va='bottom',fontsize=FONT['annotation'],color=C_TP[t],fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels([f'{NICE.get(o,o)}\n(n = {n})' for o,n in zip(order,nimg)],fontsize=FONT['micro'])
ax.tick_params(axis='x',length=0,pad=2); ax.set_ylim(1,3.05); ax.set_yticks([1,1.5,2,2.5,3]); ax.set_xlim(-0.55,len(order)-0.45); ax.set_ylabel('Craving rating (1-4)',fontsize=FONT['axis_label'])
ax.legend(frameon=False,fontsize=FONT['micro'],loc='lower left',bbox_to_anchor=(0.0,1.0),ncol=3,handlelength=1.0,columnspacing=0.8,borderaxespad=0)
for e in ('png','pdf'): fig.savefig(f'figs/SFig4b_cue_category_v4.{e}',dpi=300,facecolor='white')
T.to_csv('maps/sfig4b_category_tests.csv',index=False)
pd.set_option('display.width',220); P=T[T.session!='baseline'].pivot(index='category',columns='session',values='p_vs_baseline').reindex(order)[['7d','3m']]
print(P.round(3).to_string()); print('p < 0.05:',int((P<0.05).sum().sum()),'of 20; top of the highest interval %.2f'%max(v.max() for v in top.values()))
print(T[T.session=='baseline'][['category','n_images','n_patients']].to_string(index=False))
