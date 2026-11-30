"""Fig 3d, v9 (2026-11-29, SL): in-scanner rating (session mean) against post-cue VAS, 59 x 44 mm.
Dots are the 45 sessions, coloured by session. The text gives Spearman rho across the 45 sessions (descriptive) and the within-patient
repeated-measures correlation (Bakdash and Marusich 2017; Pearson-type on patient-centred values, residual df = 45 - 15 - 1 = 29).
v9 removes the grey lines that joined the three sessions of each patient and their legend entry (added in v8 without SL's instruction).
Statistics unchanged. Output: figs/Fig3d_rating_vs_vas_v9."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt
from scipy import stats
from helpers.fig_style import apply_base_style, FONT
apply_base_style()
C_TP={'baseline':'#9ECAE1','7d':'#4292C6','3m':'#08306B'}; TP=['baseline','7d','3m']; TPL={'baseline':'Baseline','7d':'Day 7','3m':'Month 3'}
df=pd.read_csv('data/FDCR_cue_craving_trials_long.csv'); df=df[df.included_in_analysis=='yes']
sess=df.groupby(['subject','session','timepoint','condition'])['response'].mean().unstack('condition').reset_index()
vas=pd.read_csv(f'{ROOT}/data/MUD_subject_VAS_final.csv'); vas['subject']=vas['fMRI_subject'].str.replace('sub_','').astype(int)   # 2026-11-29: corrected file; the post-cue ratings used here are unchanged
vmap={'baseline':'baseline post-cue','7d':'post-7d post-cue','3m':'post-3M post-cue'}
sess=sess.merge(pd.DataFrame([dict(subject=r.subject,timepoint=tp,vas_post=float(r[c])) for _,r in vas.iterrows() for tp,c in vmap.items()]),on=['subject','timepoint'])
assert len(sess)==45 and sess.subject.nunique()==15
fig=plt.figure(figsize=(59/25.4,44/25.4)); ax=fig.add_axes([0.165,0.18,0.81,0.77]); ax.spines[['top','right']].set_visible(False)
for t in TP:
    g=sess[sess.timepoint==t]; ax.scatter(g.Drug,g.vas_post,color=C_TP[t],s=16,label=TPL[t],edgecolor='white',lw=0.4,zorder=3)
rho=stats.spearmanr(sess.Drug,sess.vas_post)[0]
c=sess.copy(); c['d']=c.Drug-c.groupby('subject').Drug.transform('mean'); c['v']=c.vas_post-c.groupby('subject').vas_post.transform('mean'); r_w=stats.pearsonr(c.d,c.v)[0]
df_w=len(c)-c.subject.nunique()-1; t_w=r_w*np.sqrt(df_w/(1-r_w**2)); p_w=2*stats.t.sf(abs(t_w),df_w)
pf='p < 0.001' if p_w<0.001 else f'p = {p_w:.3f}'
ax.text(0.03,0.97,f'across sessions, Spearman ρ = {rho:.2f}\nwithin patients, r = {r_w:.2f}, {pf}',transform=ax.transAxes,va='top',fontsize=FONT['micro'],color='#333',linespacing=1.3)
ax.set_xlabel('In-scanner rating (session mean)',fontsize=FONT['axis_label']); ax.set_ylabel('Post-cue VAS (0-10)',fontsize=FONT['axis_label'])
ax.legend(frameon=False,loc='lower right',fontsize=FONT['micro'],handletextpad=0.3,borderaxespad=0.2,labelspacing=0.25)
ax.tick_params(labelsize=FONT['tick']); ax.set_xlim(0.9,4.1); ax.set_ylim(-0.6,13.2); ax.set_yticks([0,2,4,6,8,10])
same=int(((c.d*c.v)>0).sum()); moved=int(((c.d!=0)&(c.v!=0)).sum())
for e in ('png','pdf'): fig.savefig(f'figs/Fig3d_rating_vs_vas_v9.{e}',dpi=300,facecolor='white')
print(f'Spearman rho={rho:.3f}; within-patient r={r_w:.3f}, df={df_w}, p={p_w:.2e}')
