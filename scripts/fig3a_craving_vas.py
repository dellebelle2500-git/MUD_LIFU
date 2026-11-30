"""Fig 3a, v9 (2026-11-28, SL): v8 with the error bars changed from s.e.m. to 95% CI (1.96 x s.e.m., as in Fig 3c and 3e). Nothing else changed.
    python scripts/fig3a_craving_vas.py        -> figs/Fig3a_vas_v9.png/pdf
v8 header follows.
Fig 3a, v8 (2026-11-29, SL): craving VAS across the study, 178 x 74 mm.
Data: data/MUD_subject_VAS_final.csv (prep_mud_vas.py), which holds the rating after the sixth sonication block (two patients).
Individual lines (SL): each of the 15 patients is one grey line through that patient's ratings in order, from baseline to month 6.
Mean line (SL): black, same width and colour throughout. Solid between ratings of the same visit, dashed where the line crosses the interval
between two visits (baseline to sonication day, sonication day to day 7, day 7 to month 3, month 3 to month 6).
Mean, error bar and test are drawn at the positions where the Wilcoxon signed-rank test can be run, that is with at least six rated patients
(with fewer than six pairs the exact two-sided test cannot reach p < 0.05). The sixth block has two patients, so it carries the two ratings
only (grey dots). This criterion is for our own record; it is not stated in the manuscript or in the legend (SL).
Tests and values are those of v6 and v7."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import os; from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from helpers.fig_style import apply_base_style, FONT
apply_base_style(); plt.rcParams['mathtext.default']='regular'
def sig(p): return '***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else 'n.s.'))
GROUPS=[2,8,2,2,1]; GAP=2.4; NMIN=6               # smallest number of pairs for the Wilcoxon signed-rank test (two-sided exact p can reach 0.05)
BLK=["Pre","0th","1st","2nd","3rd","4th","5th","6th"]
CUE=["−","+","+","+","+","+","+","+","+","+","−","+","−","+","−"]     # rating made during or after cue exposure (+) or without cues (−)
NAMES=["BL pre","BL post","Pre","0th","1st","2nd","3rd","4th","5th","6th","7d pre","7d post","3M pre","3M post","6M"]
BLOCKS=["Baseline","Sonication day (LIFU)","Day 7","Month 3","Month 6"]
vas=pd.read_csv(f'{ROOT}/data/MUD_subject_VAS_final.csv'); V=vas.select_dtypes(include=[np.number]).values.astype(float)
assert V.shape==(15,15) and list(vas.columns[1:])[9]=='intra-op 6th shot'
xpos,cur=[],0.0
for n in GROUPS:
    xpos+= [cur+k for k in range(n)]; cur+=n-1+GAP
xpos=np.array(xpos)
fig=plt.figure(figsize=(178/25.4,74/25.4)); ax=fig.add_axes([0.062,0.163,0.997-0.062,0.972-0.163]); ax.spines[['top','right']].set_visible(False)
for row in V:
    ok=~np.isnan(row)
    ax.plot(xpos[ok],row[ok],color='#CDD1D5',lw=0.45,alpha=0.85,zorder=1)
n=np.sum(~np.isnan(V),0); mV=np.nanmean(V,0); sV=1.96*np.nanstd(V,0,ddof=1)/np.sqrt(n); m=n>=NMIN   # v9: sV is now the 95% CI half-width (1.96 x s.e.m., as in Fig 3c and 3e); v8 used s.e.m.
CM='#1A1A1A'; bounds=np.cumsum([0]+GROUPS); idx=[[j for j in range(a,b) if m[j]] for a,b in zip(bounds[:-1],bounds[1:])]   # positions with a mean, by visit
for g in idx: ax.plot(xpos[g],mV[g],color=CM,lw=1.3,zorder=5,solid_capstyle='round')                                        # within a visit: solid
for g1,g2 in zip(idx[:-1],idx[1:]): ax.plot(xpos[[g1[-1],g2[0]]],mV[[g1[-1],g2[0]]],color=CM,lw=1.3,ls=(0,(2.6,1.7)),zorder=5,dash_capstyle='butt')   # between visits: dashed
ax.errorbar(xpos[m],mV[m],yerr=sV[m],color=CM,lw=1.3,ls='none',marker='o',ms=2.6,capsize=1.6,zorder=6)
ax.scatter(np.full((~np.isnan(V[:,9])).sum(),xpos[9]),V[~np.isnan(V[:,9]),9],s=5,color='#9AA0A6',lw=0,zorder=3)   # the two ratings after the sixth block
ax.set_xticks(xpos); ax.set_xticklabels([""]*len(xpos)); ax.tick_params(axis='x',pad=1,length=2)
R1,R2,R3=-0.046,-0.090,-0.126; tr=ax.get_xaxis_transform(); start=0
for g,lab in zip(GROUPS,BLOCKS):
    if lab.startswith('Sonication'): ax.text(xpos[start:start+g].mean(),R3-0.014,lab,transform=tr,ha='center',va='top',fontsize=FONT['micro'],color='#222')
    else: ax.text(xpos[start:start+g].mean(),R2,lab,transform=tr,ha='center',va='center',fontsize=FONT['micro'],color='#222')
    start+=g
for xx,c in zip(xpos,CUE): ax.text(xx,R1,c,transform=tr,ha='center',va='center',fontsize=FONT['tick'],color='#222')
for xx,t in zip(xpos[2:10],BLK): ax.text(xx,R2,t,transform=tr,ha='center',va='center',fontsize=FONT['micro'],color='#222')
ax.text(-0.012,R1,'Cue',transform=ax.transAxes,ha='right',va='center',fontsize=FONT['micro'],color='#222')
ax.plot([xpos[2],xpos[2],xpos[9],xpos[9]],[R3+0.013,R3,R3,R3+0.013],transform=tr,color='#444',lw=0.7,clip_on=False)   # bracket under the sonication-day ratings
def wil(i,j):
    a,b=V[:,i],V[:,j]; ok=~np.isnan(a)&~np.isnan(b); return wilcoxon(a[ok],b[ok])[1]
PRE,D7,M3=2,11,13
ytop=np.nanmax(V)*1.16; step=np.nanmax(V)*0.115
for k,(i,j) in enumerate([(PRE,D7),(1,D7),(PRE,M3),(1,M3)]):          # post-cue ratings at day 7 and month 3 against the pre-sonication rating and against the post-cue rating at baseline
    p=wil(i,j); yy=ytop+step*k
    ax.plot([xpos[i],xpos[i],xpos[j],xpos[j]],[yy-step*0.16,yy,yy,yy-step*0.16],color='#444',lw=0.7,clip_on=False)
    ax.text((xpos[i]+xpos[j])/2,yy+step*0.04,sig(p),ha='center',va='bottom',fontsize=FONT['micro'],color='#333',clip_on=False)
    print(f'  a: {NAMES[i]} vs {NAMES[j]} Wilcoxon p={p:.4g}')
for j in range(3,9):                                                   # registration scan and blocks 1 to 5 against the pre-sonication rating
    p=wil(PRE,j); print(f'  a: Pre vs {NAMES[j]} Wilcoxon p={p:.4g} (n={n[j]}, mean {mV[j]:.2f})')
    ax.text(xpos[j],np.nanmax(V)*1.055,sig(p) if p<0.05 else 'n.s.',ha='center',va='center',fontsize=FONT['micro'],color='#333',bbox=dict(boxstyle='round,pad=0.22,rounding_size=0.35',fc='#E2E2E2',ec='none'))
print(f'  a: {NAMES[9]}: n={n[9]}, ratings {sorted(V[~np.isnan(V[:,9]),9].tolist())} (individual lines only)')
for i,j in [(0,1),(10,11),(12,13)]:                                    # within-session cue exposure, before against after
    p=wil(i,j); print(f'  a: within-session {NAMES[i]!r} vs {NAMES[j]!r} Wilcoxon p={p:.4g}')
    yy=np.nanmax(V[:,[i,j]])+0.45
    ax.plot([xpos[i],xpos[i],xpos[j],xpos[j]],[yy-step*0.16,yy,yy,yy-step*0.16],color='#444',lw=0.7,clip_on=False)
    ax.text((xpos[i]+xpos[j])/2,yy+step*(0.04 if p<0.05 else 0.10),sig(p),ha='center',va='bottom',fontsize=FONT['micro'],color='#333',clip_on=False)
ax.set_ylabel('Craving VAS (0-10)',fontsize=FONT['axis_label']); ax.set_ylim(min(-0.4,np.nanmin(V)-0.4),ytop+step*3.6); ax.set_yticks([0,5,10]); ax.tick_params(axis='y',labelsize=FONT['tick'])
ax.set_xlim(xpos[0]-0.93,xpos[-1]+0.93)
last=np.array([r[4:10][~np.isnan(r[4:10])][-1] for r in V]); print('  a: after the final block: mean %.2f, zero in %d, Wilcoxon against Pre p=%.4g'%(last.mean(),(last==0).sum(),wilcoxon(V[:,PRE],last)[1]))
print('  a: means Pre %.1f, D7 pre %.1f, D7 post %.1f, M3 pre %.1f, M3 post %.1f, M6 %.1f'%(mV[2],mV[10],mV[11],mV[12],mV[13],mV[14]))
name='Fig3a_vas_v9'
fig.savefig(f'figs/{name}.png',dpi=300,facecolor='white'); fig.savefig(f'figs/{name}.pdf'); print('saved',name)
