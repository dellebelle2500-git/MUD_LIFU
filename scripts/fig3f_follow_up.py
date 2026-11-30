"""Fig. 3f: per-patient abstinence timeline (swimmer plot) over the 180-day follow-up, with fMRI visits and relapses marked.
Relapse days are listed in REL; scan days come from data/scan_intervals.csv (sonication to the day-7 and month-3 fMRI)."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from helpers.fig_style import apply_base_style, FONT, fs
apply_base_style()
REL={4:77,7:105,9:113,14:77,17:74}; FOLLOW=180
SCAN='data/scan_intervals.csv'   # sonication-to-scan intervals per patient
iv=pd.read_csv(SCAN)
subs=sorted(iv.subject.tolist(),key=lambda s:(s not in REL, REL.get(s,999), s))   # relapsers first, by relapse day
C_REL,C_ABS,C_POST='#B71C1C','#607D8B','#E0E0E0'
fig=plt.figure(figsize=(62/25.4,44/25.4)); ax=fig.add_axes([0.15,0.18,0.82,0.70])   # v2: row 2, right third; ax.spines[['top','right']].set_visible(False)
for i,s in enumerate(subs):
    y=len(subs)-1-i; r=iv[iv.subject==s].iloc[0]
    if s in REL:
        d=REL[s]; ax.plot([0,d],[y,y],color=C_REL,lw=2.2,solid_capstyle='butt'); ax.plot([d,FOLLOW],[y,y],color=C_POST,lw=2.2,solid_capstyle='butt')
        ax.plot(d,y,marker='x',ms=3.6,mew=1.1,color=C_REL)
    else: ax.plot([0,FOLLOW],[y,y],color=C_ABS,lw=2.2,solid_capstyle='butt')
    for dd in (r.sonic_to_7d,r.sonic_to_3m): ax.plot(dd,y,marker='|',ms=4.5,mew=0.9,color='white'); ax.plot(dd,y,marker='|',ms=4.5,mew=0.5,color='#263238')
ax.set_yticks(range(len(subs))); ax.set_yticklabels([f'{s:02d}' for s in subs[::-1]],fontsize=FONT['micro']); ax.tick_params(axis='y',length=0,pad=1)
ax.set_ylabel('Patient',fontsize=FONT['axis_label'],labelpad=1)
ax.set_xlim(-2,FOLLOW+3); ax.set_xticks([0,30,90,180]); ax.set_xticklabels(['0','30','90','180'],fontsize=FONT['tick']); ax.set_xlabel('Days since LIFU',fontsize=FONT['axis_label'])
ax.set_ylim(-0.8,len(subs)-0.2)
h=[Line2D([0],[0],color=C_ABS,lw=2.2,label='abstinent'),Line2D([0],[0],color=C_REL,lw=2.2,marker='x',ms=3.5,mew=1.1,label='relapse (n = 5)'),Line2D([0],[0],color='#263238',marker='|',ls='none',ms=4.5,mew=0.6,label='fMRI')]
ax.legend(handles=h,loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=3,frameon=False,fontsize=FONT['micro'],handlelength=1.6,handletextpad=0.5,borderaxespad=0,columnspacing=1.6)
fig.savefig('figs/Fig3f_swimmer_v3.png',dpi=300,facecolor='white'); fig.savefig('figs/Fig3f_swimmer_v3.pdf'); print('saved')
