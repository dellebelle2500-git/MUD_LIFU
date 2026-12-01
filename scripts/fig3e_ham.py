"""Fig 3e, v3 (2026-11-26): HAM-D and HAM-A in the style of Fig 3c, so that the individual data points are shown (journal rule for small
samples). Grey lines = the 15 patients, coloured line = mean with 95% confidence interval (error bars instead of the shaded band of v2).
Tests unchanged: Wilcoxon signed-rank against baseline, asterisk only where p < 0.05. Same footprint as v2 (116 x 44 mm).
Data: repository data/clinical_scales_deident.csv. Output: figs/Fig3e_ham_v4.png/pdf."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from helpers.fig_style import apply_base_style, FONT
apply_base_style()
def sig(p): return '***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else ''))
HAM_X=['Baseline','7d','30d','90d','180d']; HAM_L=['BL','D7','D30','M3','M6']
ham=pd.read_csv(f'{ROOT}/data/clinical_scales_deident.csv').sort_values('subject')
fig=plt.figure(figsize=(116/25.4,44/25.4)); xg=np.arange(5)
for k,(key,colr,nm,ymax,ticks) in enumerate([('HAMD','#3B6FA0','HAM-D (depression)',30,[0,10,20,30]),('HAMA','#B4544E','HAM-A (anxiety)',40,[0,10,20,30,40])]):
    M=ham[[f'{key}_{t}' for t in HAM_X]].to_numpy(float)
    axg=fig.add_axes([0.085+k*0.50,0.17,0.40,0.72]); axg.spines[['top','right']].set_visible(False)
    for row in M: axg.plot(xg,row,color='#CDD1D5',lw=0.6,zorder=1)
    n_ok=np.sum(~np.isnan(M),0); mm=np.nanmean(M,0); ci=1.96*np.nanstd(M,0,ddof=1)/np.sqrt(n_ok)
    axg.errorbar(xg,mm,yerr=ci,color=colr,lw=1.5,marker='o',ms=3.5,capsize=2,zorder=3)
    for t in range(1,5):
        a,b=M[:,0],M[:,t]; ok=~np.isnan(a)&~np.isnan(b); p=wilcoxon(a[ok],b[ok])[1]
        if sig(p): axg.text(t,ymax*1.02,sig(p),ha='center',va='center',fontsize=FONT['annotation'],color=colr,fontweight='bold')
        print(f'  e: {key} baseline {mm[0]:.1f} -> {HAM_X[t]} {mm[t]:.1f} (n={int(ok.sum())}), Wilcoxon p={p:.4g} {sig(p)}')
    print(f'     {key} range {np.nanmin(M):.0f}-{np.nanmax(M):.0f}, axis 0-{ymax}')
    axg.set_xticks(xg); axg.set_xticklabels(HAM_L,fontsize=FONT['tick']); axg.tick_params(axis='x',pad=1,length=2); axg.tick_params(axis='y',labelsize=FONT['tick'])
    axg.set_yticks(ticks); axg.set_ylim(-ymax*0.03,ymax*1.08); axg.set_xlim(-0.25,4.25)
    axg.set_title(nm,fontsize=FONT['annotation'],color='#333',loc='left',pad=3)
    if k==0: axg.set_ylabel('Score',fontsize=FONT['axis_label'])
for e in ('png','pdf'): fig.savefig(f'figs/Fig3e_ham_v4.{e}',dpi=300,facecolor='white')
print('saved Fig3e_ham_v4 116 x 44 mm')
