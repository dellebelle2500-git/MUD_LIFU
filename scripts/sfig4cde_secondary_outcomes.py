"""v2 (2026-11-27): panel letters c, d, e (panels a and b of the regrouped Supplementary Fig. 4 are the in-scanner craving ratings). Nothing else is changed.
Supplementary figure — secondary clinical outcomes from the psychiatric CRF (all 15 patients unless stated).
Row 1: self-report affective scales across the five visits (mean ± 95% CI; Wilcoxon signed-rank vs baseline on the available
       pairs, two-sided; no omnibus test, as in Fig 3b; SL 2026-11-20).
Row 2: AARS (Adult ADHD Rating Scale) in the 12 patients with all five visits (Friedman; Wilcoxon vs baseline), BIS-11 in
       the same patients as the impulsivity contrast, and baseline -> month-6 paired changes in every cognitive measure
       with uncorrected p < 0.05 (five: CFT immediate recall, memory index, copy; WAIS-IV WMI, FSIQ) (exact Wilcoxon; q = Benjamini–Hochberg over the 26 cognitive measures tested)."""
import sys, numpy as np, pandas as pd, matplotlib, warnings; warnings.filterwarnings('ignore')
matplotlib.use('Agg'); from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from helpers.fig_style import apply_base_style, FONT, fs
apply_base_style()
VIS=['baseline','day7','day30','month3','month6']; XL=['BL','D7','D30','M3','M6']
d=pd.read_csv('data/self_report_scales.csv'); c=pd.read_csv('data/cognitive_tests.csv')
def star(p): return '***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else ''))
def pf(p): return f'p = {p:.3f}' if p>=0.001 else f'p = {p:.1e}'
fig=plt.figure(figsize=(180/25.4,108/25.4))
def traj(ax,w,name,colr):
    """All available data; each follow-up visit vs baseline by Wilcoxon signed-rank on the available pairs, as in Fig 3b (SL, 2026-11-20).
    No omnibus test; asterisks only (p < 0.05)."""
    xg=np.arange(5); n_ok=w.notna().sum().values; mm=w.mean().values; ci=1.96*w.std().values/np.sqrt(n_ok)
    ax.fill_between(xg,mm-ci,mm+ci,color=colr,alpha=0.18,lw=0); ax.plot(xg,mm,color=colr,lw=1.3,marker='o',ms=2.6,zorder=5)
    top=np.nanmax(mm+ci)
    for t in range(1,5):
        ok=w[['baseline',VIS[t]]].dropna()
        if (ok['baseline']==ok[VIS[t]]).all(): continue
        p=stats.wilcoxon(ok['baseline'],ok[VIS[t]]).pvalue
        if star(p): ax.text(t,mm[t]+ci[t]+top*0.06,star(p),ha='center',va='bottom',fontsize=FONT['annotation'],color=colr,fontweight='bold')
        print(f'  {name}: {VIS[t]} vs baseline n={len(ok)} p={p:.3f}')
    ax.set_xticks(xg); ax.set_xticklabels(XL,fontsize=FONT['micro']); ax.tick_params(axis='x',pad=1,length=2); ax.tick_params(axis='y',labelsize=FONT['tick'])
    ax.set_ylim(0,top*1.5); ax.set_title(name,fontsize=FONT['micro'],color='#333',loc='left',pad=3); ax.spines[['top','right']].set_visible(False)
def lmm_p(col,subset=None):
    long=d[['subject_id','visit',col]].copy(); long[col]=pd.to_numeric(long[col],errors='coerce'); long=long.dropna().rename(columns={col:'y'})
    if subset is not None: long=long[long.subject_id.isin(subset)]
    m1=smf.mixedlm('y ~ C(visit)',long,groups=long['subject_id']).fit(reml=False); m0=smf.mixedlm('y ~ 1',long,groups=long['subject_id']).fit(reml=False)
    return stats.chi2.sf(2*(m1.llf-m0.llf),4)
# ---- row 1: affective self-report
R1=[('PHQ','PHQ-9 (depression)','#3B6FA0'),('BDI','BDI-II (depression)','#3B6FA0'),('BAI','BAI (anxiety)','#B4544E'),('STAI_state','STAI-S (state anxiety)','#B4544E'),('STAI_trait','STAI-T (trait anxiety)','#B4544E')]
for k,(col,name,colr) in enumerate(R1):
    w=d.pivot(index='subject_id',columns='visit',values=col)[VIS].apply(pd.to_numeric,errors='coerce')
    ax=fig.add_axes([0.06+k*0.19,0.60,0.15,0.30]); traj(ax,w,name,colr)
    if k==0: ax.set_ylabel('Score (mean ± 95% CI)',fontsize=FONT['axis_label'])
fig.text(0.005,0.965,'c',fontsize=FONT['letter'],fontweight='bold',va='top'); fig.text(0.06,0.965,'Self-report affective scales (Wilcoxon signed-rank vs baseline)',fontsize=FONT['annotation'],va='top',color='#333')
# ---- row 2: K-AARS / BIS-11, all available data (complete-case Friedman dropped, SL 2026-11-20)
wa=d.pivot(index='subject_id',columns='visit',values='AARS')[VIS].apply(pd.to_numeric,errors='coerce')
ax=fig.add_axes([0.06,0.12,0.15,0.31]); traj(ax,wa,'K-AARS (adult ADHD symptoms)','#5E6B2E'); ax.set_ylabel('Score (mean ± 95% CI)',fontsize=FONT['axis_label'])
wb=d.pivot(index='subject_id',columns='visit',values='BIS')[VIS].apply(pd.to_numeric,errors='coerce')
ax=fig.add_axes([0.25,0.12,0.15,0.31]); traj(ax,wb,'BIS-11 (impulsivity)','#6A6A6A')
print('  n per visit: K-AARS',wa.notna().sum().tolist(),'BIS-11',wb.notna().sum().tolist())
fig.text(0.005,0.485,'d',fontsize=FONT['letter'],fontweight='bold',va='top'); fig.text(0.06,0.485,'ADHD symptoms and impulsivity (Wilcoxon signed-rank vs baseline)',fontsize=FONT['annotation'],va='top',color='#333')
# ---- row 2 right: cognition paired
num=[x for x in c.columns if x not in ('subject_id','fu','visit','source_row','np_date_recorded','WCST_nper_bound','WCST_nper_relation') and not x.startswith('MMPI')]
for x in num: c[x]=pd.to_numeric(c[x],errors='coerce')
b=c[c.visit=='baseline'].set_index('subject_id'); m=c[c.visit=='month6'].set_index('subject_id'); res=[]
for x in num:
    ok=pd.concat([b[x],m[x]],axis=1,keys=['b','m']).dropna()
    if len(ok)<10 or (ok.b==ok.m).all(): continue
    res.append(dict(measure=x,n=len(ok),p=stats.wilcoxon(ok.b,ok.m,method='exact').pvalue,ok=ok))
R=pd.DataFrame(res); R['q']=multipletests(R.p,method='fdr_bh')[1]; print('cognitive measures tested:',len(R)); print(R.sort_values('p')[['measure','n','p','q']].head(8).round(4).to_string(index=False))
# every measure with exact p < 0.05 is drawn (2026-11-20: CFT copy, a decrease, had been left out of the hard-coded list)
NAMES={'CFT_immediate':'Rey CFT\nimmediate recall','CFT_index':'Rey CFT\nmemory index','CFT_copy':'Rey CFT\ncopy','WAIS_WMI':'WAIS-IV\nworking memory','WAIS_FSIQ':'WAIS-IV\nfull-scale IQ'}
SIG=set(R.loc[R.p<0.05,'measure']); assert SIG==set(NAMES), f'p < 0.05 set changed: {sorted(SIG)}'
SHOW=[(x,NAMES[x]) for x in ['CFT_immediate','CFT_index','CFT_copy','WAIS_WMI','WAIS_FSIQ']]
for k,(x,name) in enumerate(SHOW):
    r=R[R.measure==x].iloc[0]; ok=r.ok; ax=fig.add_axes([0.475+k*0.106,0.12,0.078,0.29]); ax.spines[['top','right']].set_visible(False)
    for s,row in ok.iterrows(): ax.plot([0,1],[row.b,row.m],color='#CDD1D5',lw=0.6,zorder=1)
    ax.scatter([0]*len(ok),ok.b,s=7,color='#8C8C8C',lw=0,zorder=3); ax.scatter([1]*len(ok),ok.m,s=7,color='#1A1A1A',lw=0,zorder=3)
    ax.plot([0,1],[ok.b.mean(),ok.m.mean()],color='#B2182B',lw=1.6,marker='o',ms=3.2,zorder=4)
    ax.set_xticks([0,1]); ax.set_xticklabels(['BL','M6'],fontsize=FONT['micro']); ax.tick_params(axis='x',pad=1,length=2); ax.tick_params(axis='y',labelsize=FONT['tick']); ax.set_xlim(-0.35,1.35)
    ax.set_title(name,fontsize=FONT['micro'],color='#333',loc='left',pad=3)
    ax.text(0.5,1.0,f'{pf(r.p)}',   # p only (SL, 2026-11-19)
           transform=ax.transAxes,ha='center',va='top',fontsize=FONT['micro_small'],color='#555')
    lo,hi=min(ok.b.min(),ok.m.min()),max(ok.b.max(),ok.m.max()); ax.set_ylim(lo-(hi-lo)*0.08,hi+(hi-lo)*0.28)
fig.text(0.44,0.485,'e',fontsize=FONT['letter'],fontweight='bold',va='top'); fig.text(0.47,0.485,'Cognition, baseline vs month 6 (exact Wilcoxon)',fontsize=FONT['annotation'],va='top',color='#333')
fig.savefig('figs/SFig4cde_secondary_clinical_v3.png',dpi=300,facecolor='white'); fig.savefig('figs/SFig4cde_secondary_clinical_v3.pdf'); print('saved')
