"""Fig 3 panels v2 (2026-11-19): three-row layout, 178 mm wide. Row 1: a (178 x 62 mm since 2026-11-19, output Fig3a_vas_v3; was 178 x 40). Row 2: b HAM-D/HAM-A (116 x 44) + c swimmer (62 x 44, fig3f_follow_up.py). Row 3: d (56 x 44), e (66 x 44), f (56 x 44). Content and statistics unchanged from fig3bc_in_scanner_ratings.py; Fig3c_km_v2 is not used (KM is in the supplement)."""
"""MP Figure 3 — clinical course and cue-induced craving. Individual panels, each saved at its final physical size
(PNG 300 dpi + PDF), to be assembled later.
    a  craving VAS across the study (BP Fig 1F; code from scripts/Figure1_final.py)
    b  HAM-D / HAM-A trajectories (BP Fig 1G)
    c  Kaplan-Meier relapse-free survival with Greenwood 95% band (BP Fig 1H)
    d  in-scanner drug-cue rating, session mean per time point (craving-explore panel A)
    e  craving VAS before vs after cue exposure within the same fMRI session (explore D)
    f  in-scanner rating vs post-cue clinical VAS (explore E)
Data: repository data/ (de-identified) + FDCR_cue_craving_trials_long.csv (E-Prime logs, built earlier)."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import wilcoxon
import statsmodels.formula.api as smf, warnings; warnings.filterwarnings('ignore')
from helpers.fig_style import apply_base_style, FONT, fs
apply_base_style(); plt.rcParams['mathtext.default']='regular'
P=f'{ROOT}/data'; TRIALS='data/FDCR_cue_craving_trials_long.csv'
C_DRUG,C_NEU='#B2182B','#8C8C8C'; C_TP={'baseline':'#9ECAE1','7d':'#4292C6','3m':'#08306B'}
TP=['baseline','7d','3m']; TPL={'baseline':'Baseline','7d':'Day 7','3m':'Month 3'}
def newfig(w_in,h_in,left,bottom,right,top):
    fig=plt.figure(figsize=(w_in,h_in)); ax=fig.add_axes([left,bottom,right-left,top-bottom]); ax.spines[['top','right']].set_visible(False); return fig,ax
def save(fig,name): fig.savefig(f'figs/{name}.png',dpi=300,facecolor='white'); fig.savefig(f'figs/{name}.pdf'); plt.close(fig); print('saved',name)
def sig(p): return '***' if p<0.001 else ('**' if p<0.01 else ('*' if p<0.05 else 'n.s.'))
# ============================================================ a: craving VAS (BP 1F)
GROUPS=[2,7,2,2,1]; GAP=2.4
SHORT=[""]*14; BLK=["Pre","0th","1st","2nd","3rd","4th","5th"]   # v11 (SL 2026-11-25): one-line tick labels on the sonication day only; the Cue row and the session names carry the rest
CUE=["−","+","+","+","+","+","+","+","+","−","+","−","+","−"]     # rating made during or after cue exposure (+) or without cues (−)
NAMES=["BL pre","BL post","Pre","0th","1st","2nd","3rd","4th","5th","7d pre","7d post","3M pre","3M post","6M"]
BLOCKS=["Baseline","Sonication day (LIFU)","Day 7","Month 3","Month 6"]
vas=pd.read_csv(f'{P}/MUD_subject_VAS_final.csv',encoding='utf-8-sig'); V=vas.drop(columns=['intra-op 6th shot']).select_dtypes(include=[np.number]).iloc[:,:14].values.astype(float)
xpos,cur=[],0.0
for n in GROUPS:
    xpos+= [cur+k for k in range(n)]; cur+=n-1+GAP
xpos=np.array(xpos)
fig,ax=newfig(178/25.4,74/25.4,0.062,0.163,0.997,0.972)   # v6 (2026-11-24): 74 mm high   # v3: row 1, full width, taller so the drop after sonication reads at full height
for row in V: ax.plot(xpos,row,color='#CDD1D5',lw=0.45,alpha=0.85,zorder=1)
mV=np.nanmean(V,0); sV=np.nanstd(V,0,ddof=1)/np.sqrt(np.sum(~np.isnan(V),0))
ax.errorbar(xpos,mV,yerr=sV,color='#1A1A1A',lw=1.3,marker='o',ms=2.6,capsize=1.6,zorder=5)
ax.set_xticks(xpos); ax.set_xticklabels(SHORT,fontsize=FONT['micro_small']); ax.tick_params(axis='x',pad=1,length=2)
R1,R2,R3=-0.046,-0.090,-0.126
start=0
for n,lab in zip(GROUPS,BLOCKS):
    # v12 (SL mock 2026-11-25): three rows under the axis. Row 1, Cue (+/-); row 2, time labels (session names; block labels on the sonication day); row 3, bracket and 'Sonication day (LIFU)'
    if lab.startswith('Sonication'): ax.text(xpos[start:start+n].mean(),R3-0.014,lab,transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=FONT['micro'],color='#222')
    else: ax.text(xpos[start:start+n].mean(),R2,lab,transform=ax.get_xaxis_transform(),ha='center',va='center',fontsize=FONT['micro'],color='#222')
    start+=n
for xx,c in zip(xpos,CUE): ax.text(xx,R1,c,transform=ax.get_xaxis_transform(),ha='center',va='center',fontsize=FONT['tick'],color='#222')
for xx,t in zip(xpos[2:9],BLK): ax.text(xx,R2,t,transform=ax.get_xaxis_transform(),ha='center',va='center',fontsize=FONT['micro'],color='#222')
ax.text(-0.012,R1,'Cue',transform=ax.transAxes,ha='right',va='center',fontsize=FONT['micro'],color='#222')
IDX={'PREREG':2,'D7':10,'M3':12,'M6':13}   # v10 (SL 2026-11-24): pre-sonication is cue-exposed, so the long brackets end at the post-cue ratings of day 7 and month 3 (month 6 has no post-cue rating)
ax.plot([xpos[2],xpos[2],xpos[8],xpos[8]],[R3+0.013,R3,R3,R3+0.013],transform=ax.get_xaxis_transform(),color='#444',lw=0.7,clip_on=False)   # v8: bracket under the axis groups the sonication-day ratings
def wil(i,j):
    a,b=V[:,i],V[:,j]; ok=~np.isnan(a)&~np.isnan(b); return wilcoxon(a[ok],b[ok])[1]
ytop=np.nanmax(V)*1.16; step=np.nanmax(V)*0.115
for k,(i,j) in enumerate([(2,10),(1,10),(2,12),(1,12)]):          # v13 (SL 2026-11-25): day 7 and month 3 after cue exposure, each against the pre-sonication rating and against the post-cue rating at baseline; no month-6 bracket
    p=wil(i,j); yy=ytop+step*k
    ax.plot([xpos[i],xpos[i],xpos[j],xpos[j]],[yy-step*0.16,yy,yy,yy-step*0.16],color='#444',lw=0.7,clip_on=False)
    ax.text((xpos[i]+xpos[j])/2,yy+step*0.04,sig(p),ha='center',va='bottom',fontsize=FONT['micro'],color='#333',clip_on=False)
    print(f'  a: {NAMES[i]} vs {NAMES[j]} Wilcoxon p={p:.4g}')
for j in range(3,9):                                    # v9 (SL 2026-11-24): the 0th rating is tested too and marked n.s.; v6: each sonication block against the rating before the registration scan; asterisk only, no bracket
    p=wil(IDX['PREREG'],j); print(f'  a: pre-registration vs block {j-3} Wilcoxon p={p:.4g} (n={int(np.sum(~np.isnan(V[:,j])))})')
    ax.text(xpos[j],np.nanmax(V)*1.055,sig(p) if p<0.05 else 'n.s.',ha='center',va='center',fontsize=FONT['micro'],color='#333',bbox=dict(boxstyle='round,pad=0.22,rounding_size=0.35',fc='#E2E2E2',ec='none'))   # v8 (SL pptx 2026-11-24): grey box sets the block tests apart from the follow-up brackets
for i,j in [(0,1),(9,10),(11,12)]:                      # v4 (2026-11-23): within-session cue exposure, before vs after (was panel e); shown only if p < 0.05
    p=wil(i,j); print(f'  a: within-session {NAMES[i]!r} vs {NAMES[j]!r} Wilcoxon p={p:.4g}')
    yy=np.nanmax(V[:,[i,j]])+0.45                     # v5 (2026-11-23): bracket at every session; 'n.s.' where p >= 0.05 (day 7)
    ax.plot([xpos[i],xpos[i],xpos[j],xpos[j]],[yy-step*0.16,yy,yy,yy-step*0.16],color='#444',lw=0.7,clip_on=False)
    ax.text((xpos[i]+xpos[j])/2,yy+step*(0.04 if p<0.05 else 0.10),sig(p),ha='center',va='bottom',fontsize=FONT['micro'],color='#333',clip_on=False)
ax.set_ylabel('Craving VAS (0-10)',fontsize=FONT['axis_label']); ax.set_ylim(min(-0.4,np.nanmin(V)-0.4),ytop+step*3.6); ax.set_yticks([0,5,10]); ax.tick_params(axis='y',labelsize=FONT['tick'])
print('  a: means pre-reg %.1f, D7 pre %.1f, M3 pre %.1f, M6 %.1f'%(mV[2],mV[9],mV[11],mV[13]))
save(fig,'Fig3a_vas_v6')
# ============================================================ b: HAM-D / HAM-A (BP 1G)
HAM_X=['Baseline','7d','30d','90d','180d']; HAM_L=['BL','7d','30d','90d','180d']
ham=pd.read_csv(f'{P}/clinical_scales_deident.csv').sort_values('subject')
hamd=ham[[f'HAMD_{t}' for t in HAM_X]].to_numpy(float); hama=ham[[f'HAMA_{t}' for t in HAM_X]].to_numpy(float)
fig=plt.figure(figsize=(116/25.4,44/25.4)); xg=np.arange(5)   # v2: row 2, left two thirds
for k,(M,colr,nm) in enumerate([(hamd,'#3B6FA0','HAM-D (depression)'),(hama,'#B4544E','HAM-A (anxiety)')]):
    axg=fig.add_axes([0.085+k*0.50,0.17,0.40,0.72]); axg.spines[['top','right']].set_visible(False)
    n_ok=np.sum(~np.isnan(M),0); mm=np.nanmean(M,0); ci=1.96*np.nanstd(M,0,ddof=1)/np.sqrt(n_ok)
    axg.fill_between(xg,mm-ci,mm+ci,color=colr,alpha=0.20,lw=0); axg.plot(xg,mm,color=colr,lw=1.4,marker='o',ms=2.8,zorder=5)
    top=np.nanmax(mm+ci)
    for t in range(1,5):
        a,b=M[:,0],M[:,t]; ok=~np.isnan(a)&~np.isnan(b)
        if ok.sum()<3: continue
        p=wilcoxon(a[ok],b[ok])[1]; st=sig(p).replace('n.s.','')
        if st: axg.text(t,mm[t]+ci[t]+top*0.06,st,ha='center',va='bottom',fontsize=FONT['annotation'],color=colr,fontweight='bold')
        print(f'  b: {nm[:5]} baseline {mm[0]:.1f} -> {HAM_X[t]} {mm[t]:.1f}, Wilcoxon p={p:.4g}')
    axg.set_xticks(xg); axg.set_xticklabels(HAM_L,fontsize=FONT['micro']); axg.tick_params(axis='x',pad=1,length=2); axg.tick_params(axis='y',labelsize=FONT['tick'])
    axg.set_ylim(0,top*1.42); axg.set_title(nm,fontsize=FONT['annotation'],color='#333',loc='left',pad=3)
    if k==0: axg.set_ylabel('Score (mean ± 95% CI)',fontsize=FONT['axis_label'])
save(fig,'Fig3b_ham_v2')
# ============================================================ c: Kaplan-Meier with Greenwood band (BP 1H)
rel_days=sorted([77,105,113,77,74]); n_tot,follow=15,180
t_ev=sorted(set(rel_days)); S=[1.0]; var=[0.0]; xs=[0]; ys=[1.0]; lo=[1.0]; hi=[1.0]; at_risk=n_tot; gsum=0.0
for t in t_ev:
    d=rel_days.count(t); s_prev=ys[-1]; s=s_prev*(1-d/at_risk); gsum+=d/(at_risk*(at_risk-d)); se=s*np.sqrt(gsum)
    xs+=[t,t]; ys+=[s_prev,s]; lo+=[lo[-1],max(0,s-1.96*se)]; hi+=[hi[-1],min(1,s+1.96*se)]; at_risk-=d
xs.append(follow); ys.append(ys[-1]); lo.append(lo[-1]); hi.append(hi[-1])
fig,ax=newfig(1.45,1.45,0.26,0.24,0.97,0.95)
ax.fill_between(xs,lo,hi,step='post',color='#90A4AE',alpha=0.25,lw=0); ax.step(xs,ys,where='post',color='#222',lw=1.4)
ax.plot([follow]*1,[ys[-1]],marker='|',ms=6,color='#222',mew=1.2)   # 10 censored at 180 d
ax.set_ylim(0,1.02); ax.set_xlim(0,follow+4); ax.set_xticks([0,90,180]); ax.set_xticklabels(['0','3 M','6 M'],fontsize=FONT['tick']); ax.tick_params(axis='y',labelsize=FONT['tick'])
ax.set_xlabel('Time since LIFU',fontsize=FONT['axis_label']); ax.set_ylabel('Relapse-free probability',fontsize=FONT['axis_label'])
ax.text(0.04,0.08,f'{ys[-1]*100:.0f}% at 6 months\n5 of 15 relapsed\n(days 74-113)',transform=ax.transAxes,ha='left',va='bottom',fontsize=fs('stat_inset',-0.5),color='#333')
print(f'  c: KM S(180)={ys[-1]:.3f}, Greenwood 95% CI {lo[-1]:.2f}-{hi[-1]:.2f}')
save(fig,'Fig3c_km_v2')
# ============================================================ d-f: in-scanner craving (explore A, D, E)
df=pd.read_csv(TRIALS)   # the public file holds the analysed sessions only
sess=df.groupby(['subject','session','timepoint','condition'])['response'].mean().unstack('condition').reset_index()
vas['subject']=vas['fMRI_subject'].str.replace('sub_','').astype(int)
vmap={'baseline':('baseline pre-cue','baseline post-cue'),'7d':('post-7d pre-cue','post-7d post-cue'),'3m':('post-3M pre-cue','post-3M post-cue')}
vdf=pd.DataFrame([dict(subject=r.subject,timepoint=tp,vas_pre=float(r[a]),vas_post=float(r[b])) for _,r in vas.iterrows() for tp,(a,b) in vmap.items()])
sess=sess.merge(vdf,on=['subject','timepoint'])
# ---- d
fig,ax=newfig(59/25.4,44/25.4,0.165,0.16,0.975,0.95); x=np.arange(3)   # v5 (2026-11-24): 59 mm, panel c
#   # v4: row 2, 88 mm (panel b)
for s,g in sess.groupby('subject'):
    g=g.set_index('timepoint').loc[TP]; ax.plot(x,g['Drug'],color='#CDD1D5',lw=0.6,zorder=1)
m=[sess[sess.timepoint==t]['Drug'].mean() for t in TP]; se=[sess[sess.timepoint==t]['Drug'].sem() for t in TP]
ax.errorbar(x,m,yerr=np.array(se)*1.96,color=C_DRUG,lw=1.5,marker='o',ms=3.5,capsize=2,zorder=3,label='Methamphetamine cues')
mr=[sess[sess.timepoint==t]['Neutral'].mean() for t in TP]; ax.plot(x,mr,color=C_NEU,lw=1.2,ls='--',marker='s',ms=2.8,zorder=3,label='Neutral cues')
lmm=smf.mixedlm('Drug ~ C(timepoint, Treatment("baseline"))',sess,groups=sess['subject']).fit(reml=False)
p7=lmm.pvalues['C(timepoint, Treatment("baseline"))[T.7d]']; p3=lmm.pvalues['C(timepoint, Treatment("baseline"))[T.3m]']
ax.text(0.98,0.74,f'vs baseline (LMM)\nDay 7 p = {p7:.3f}\nMonth 3 p = {p3:.4f}',transform=ax.transAxes,va='top',ha='right',fontsize=FONT['micro'],color='#333',linespacing=1.3)
ax.legend(loc='upper left',bbox_to_anchor=(0.05,1.03),frameon=False,fontsize=FONT['micro'],handlelength=1.6,borderaxespad=0,labelspacing=0.25)
ax.set_xticks(x); ax.set_xticklabels([TPL[t] for t in TP],fontsize=FONT['tick']); ax.tick_params(axis='y',labelsize=FONT['tick'])
ax.set_ylabel('In-scanner craving rating (1-4)',fontsize=FONT['axis_label']); ax.set_ylim(0.9,4.1); ax.set_xlim(-0.2,2.2)
print(f'  d: drug rating means {m[0]:.2f}, {m[1]:.2f}, {m[2]:.2f}; LMM p D7={p7:.4f}, M3={p3:.5f}; neutral {mr[0]:.2f}, {mr[1]:.2f}, {mr[2]:.2f}')
save(fig,'Fig3c_cue_rating_v5')
# ---- e
fig,ax=newfig(66/25.4,44/25.4,0.13,0.20,0.99,0.93)   # v2: row 3
for ti,t in enumerate(TP):
    g=sess[sess.timepoint==t]; x0,x1=ti*2.3,ti*2.3+1
    for _,r in g.iterrows(): ax.plot([x0,x1],[r.vas_pre,r.vas_post],color='#CDD1D5',lw=0.6,zorder=1)
    ax.scatter([x0]*len(g),g.vas_pre,color=C_NEU,s=8,zorder=3,lw=0); ax.scatter([x1]*len(g),g.vas_post,color=C_DRUG,s=8,zorder=3,lw=0)
    ax.plot([x0,x1],[g.vas_pre.mean(),g.vas_post.mean()],color='#1A1A1A',lw=1.6,marker='o',ms=3.2,zorder=4)
    w=stats.wilcoxon(g.vas_pre,g.vas_post) if (g.vas_pre!=g.vas_post).any() else None
    ax.text((x0+x1)/2,10.4,f'Δ = {np.mean(g.vas_post-g.vas_pre):+.1f}\np = {w.pvalue:.3f}' if w else 'no change',ha='center',va='bottom',fontsize=FONT['micro'],color='#333',linespacing=1.25)
    ax.text((x0+x1)/2,-0.33,TPL[t],transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=FONT['micro'],fontweight='bold',color='#444')
    print(f'  e: {t}: VAS pre {g.vas_pre.mean():.2f} -> post {g.vas_post.mean():.2f}, Wilcoxon p={w.pvalue:.4f}' if w else f'  e: {t}: no change')
ax.set_xticks([0,1,2.3,3.3,4.6,5.6]); ax.set_xticklabels(['pre','post']*3,fontsize=FONT['micro']); ax.tick_params(axis='x',pad=1,length=2); ax.tick_params(axis='y',labelsize=FONT['tick'])
ax.set_ylim(-0.3,12.8); ax.set_yticks([0,2,4,6,8,10]); ax.set_ylabel('Craving VAS (0-10)',fontsize=FONT['axis_label'])
save(fig,'Fig3e_vas_prepost_v2')
# ---- f
fig,ax=newfig(59/25.4,44/25.4,0.165,0.18,0.975,0.95)   # v5: 59 mm, panel d
#   # v4: row 2, 88 mm (panel c)
for t in TP:
    g=sess[sess.timepoint==t]; ax.scatter(g.Drug,g.vas_post,color=C_TP[t],s=16,label=TPL[t],edgecolor='white',lw=0.4)
rho,p=stats.spearmanr(sess.Drug,sess.vas_post)
c=sess.copy(); c['d']=c.Drug-c.groupby('subject').Drug.transform('mean'); c['v']=c.vas_post-c.groupby('subject').vas_post.transform('mean'); r_w=stats.pearsonr(c.d,c.v)[0]
df_w=len(c)-c.subject.nunique()-1; t_w=r_w*np.sqrt(df_w/(1-r_w**2)); p_w=2*stats.t.sf(abs(t_w),df_w)   # 2026-11-26: repeated-measures correlation (Bakdash and Marusich 2017), residual df = 45 - 15 - 1 = 29
def pfmt(p):
    return 'p < 0.001' if p<0.001 else f'p = {p:.3f}'   # SL 2026-11-25: no exponent (journal minimum text size 5 pt); exact values are in the legend
ax.text(0.03,0.97,f'Spearman ρ = {rho:.2f}\nwithin-patient r = {r_w:.2f}, {pfmt(p_w)}',transform=ax.transAxes,va='top',fontsize=FONT['micro'],color='#333',linespacing=1.3)
ax.set_xlabel('In-scanner rating (session mean)',fontsize=FONT['axis_label']); ax.set_ylabel('Post-cue VAS (0-10)',fontsize=FONT['axis_label'])
ax.legend(frameon=False,loc='lower right',fontsize=FONT['micro'],handletextpad=0.2,borderaxespad=0.2); ax.tick_params(labelsize=FONT['tick'])
ax.set_xlim(0.9,4.1); ax.set_ylim(-0.6,13.2); ax.set_yticks([0,2,4,6,8,10])   # head-room for the statistics text
print(f'  f: Spearman rho={rho:.3f} (descriptive; p over 45 sessions {p:.2e}); repeated-measures r={r_w:.3f} df={df_w} t={t_w:.2f} p={p_w:.2e}')
save(fig,'Fig3d_rating_vs_vas_v5')

# ============================================================ b (v5, 2026-11-24): distribution of in-scanner ratings, promoted from Supplementary Fig. 5a; 60 x 44 mm
from matplotlib.patches import Patch
fig,ax=newfig(60/25.4,44/25.4,0.185,0.245,0.985,0.80); SHADE={1:'#EFEFEF',2:'#FDD0A2',3:'#F16913',4:'#8C2D04'}; xs=[]
for ci,cond in enumerate(['Drug','Neutral']):
    for ti,t in enumerate(TP):
        d=df[(df.condition==cond)&(df.timepoint==t)&df.response.notna()].response; frac=d.value_counts(normalize=True).reindex([1,2,3,4],fill_value=0); x0=ti+ci*3.5; xs.append(x0); bot=0
        for k in [1,2,3,4]:
            ax.bar(x0,frac[k],bottom=bot,color=SHADE[k],width=0.78,edgecolor='white',lw=0.5)
            if frac[k]>=0.07: ax.text(x0,bot+frac[k]/2,f'{frac[k]*100:.0f}',ha='center',va='center',fontsize=FONT['micro'],color='#222' if k<3 else 'white')
            bot+=frac[k]
        print(f'  b: {cond} {t}: '+', '.join(f'{k}={frac[k]*100:.1f}%' for k in [1,2,3,4])+f' | rated 3 or 4: {(frac[3]+frac[4])*100:.1f}% (n={len(d)})')
ax.set_xticks(xs); ax.set_xticklabels(['BL','D7','M3']*2,fontsize=FONT['micro']); ax.tick_params(axis='x',length=0,pad=2); ax.tick_params(axis='y',labelsize=FONT['tick'])
for ci,lab in enumerate(['Methamphetamine cues','Neutral cues']): ax.text(1+ci*3.5,-0.17,lab,transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=FONT['micro'],fontweight='bold',color='#444')
ax.set_ylim(0,1); ax.set_yticks([0,0.5,1.0]); ax.set_yticklabels(['0','50','100']); ax.set_ylabel('Trials (%)',fontsize=FONT['axis_label']); ax.set_xlim(-0.6,6.1)
ax.legend(handles=[Patch(facecolor=SHADE[k],edgecolor='#BBB' if k==1 else SHADE[k],lw=0.4,label=l) for k,l in zip([1,2,3,4],['1 none','2 slight','3 fairly strong','4 very strong'])],
          loc='lower left',bbox_to_anchor=(-0.02,1.03),ncol=2,frameon=False,fontsize=FONT['micro'],handlelength=1.0,handleheight=0.7,handletextpad=0.35,columnspacing=1.0,labelspacing=0.3,borderaxespad=0)
save(fig,'Fig3b_rating_distribution_v1')
