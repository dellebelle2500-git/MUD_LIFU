"""Fig 1b visit schedule, v7 (2026-11-26, SL's Fig 1 format): drawn at the size it takes in the four-panel Fig 1 (117.7 mm wide, the
100-mm v6 enlarged 1.177 times) and taller (50 mm instead of 41.1 mm), because the row has room above and below. The extra height is
spread over the gaps between icon, activity labels, timeline, visit labels and the two assessment rows. Content as v6.
Text 6 pt (visit names 6.5 pt bold). Output: figs/Fig1b_timeline_v7.png/pdf (117.7 x 50 mm)."""
import sys, numpy as np, matplotlib
matplotlib.use('Agg'); from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from PIL import Image
from helpers.fig_style import apply_base_style
apply_base_style()
INK,GREY,LINE,ORANGE='#263238','#546E7A','#90A4AE','#E8862E'
IC='icons_in'; MRI=np.asarray(Image.open(f'{IC}/ic_mri_realistic.png')); LIFU=np.asarray(Image.open(f'{IC}/ic_lifu_head.png'))
W,H=117.7,50.0; F_TXT,F_VIS=6.0,6.5
fig=plt.figure(figsize=(W/25.4,H/25.4)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(0,H); ax.set_aspect('equal'); ax.axis('off')
FM=['Resting-state fMRI','Cue-reactivity fMRI']
VIS=[('Baseline','(Screening)',FM,MRI),('LIFU','(Day 0)',['Bilateral NAc LIFU','Neuromodulation'],LIFU),('Day 7','',FM,MRI),
     ('Day 30','',[],None),('Month 3','',FM,MRI),('Month 6','',[],None)]
ROWS=[('Craving VAS',   ['+','+','+','−','+','+']),
      ('Clinical scales',['+','−','+','+','+','+'])]
X0,D=18.1,18.95; X=[X0+D*i for i in range(6)]        # equal spacing (v6 values x 1.177)
yl=23.2                                               # timeline
LH=3.2; T0=yl+4.0                                     # pitch of the two activity lines, baseline of the lower one (v6 scaled: 2.77, 3.06)
Y_VIS=yl-3.6; Y_SUB=yl-7.4                            # tops of the visit name and of the line under it (v6 scaled: 2.8, 6.2)
Y_ROW=yl-14.4; ROWP=4.6                               # first assessment row and row pitch (v6 scaled: 11.3, 3.06)
GAP_IC=1.7; H_MRI,H_LIFU=10.6,13.5                    # icon above the text (v6 scaled: 0.94, 10.6, 13.5)
ax.plot([X[0]-8.2,X[-1]+2.3],[yl,yl],color=LINE,lw=1.1,solid_capstyle='butt',zorder=1)
ax.add_patch(FancyArrowPatch((X[-1]+1.9,yl),(X[-1]+4.7,yl),arrowstyle='-|>',mutation_scale=6,color=LINE,lw=1.1))
def icon(img,xc,ybot,height):
    h,w=img.shape[:2]; wd=height*w/h
    ax.imshow(img,extent=[xc-wd/2,xc+wd/2,ybot,ybot+height],interpolation='lanczos',zorder=3)
R=fig.canvas.get_renderer(); ext={}; top=0
for x,(lab,sub,lines,img) in zip(X,VIS):
    lifu=lab=='LIFU'
    ax.add_patch(Circle((x,yl),1.24,facecolor=ORANGE if lifu else 'white',edgecolor=ORANGE if lifu else GREY,lw=1.0,zorder=4))
    ax.text(x,Y_VIS,lab,ha='center',va='top',fontsize=F_VIS,fontweight='bold',color=INK)
    if sub: ax.text(x,Y_SUB,sub,ha='center',va='top',fontsize=F_TXT,color=GREY)
    for i,t in enumerate(lines[::-1]):
        tx=ax.text(x,T0+i*LH,t,ha='center',va='bottom',fontsize=F_TXT,color=INK,fontweight='bold' if lifu else 'normal')
        bb=tx.get_window_extent(R).transformed(ax.transData.inverted()); ext[(lab,i)]=(bb.x0,bb.x1,bb.y1)
    if img is not None:
        hh=H_LIFU if img is LIFU else H_MRI; yb=ext[(lab,1)][2]+GAP_IC; icon(img,x,yb,hh); top=max(top,yb+hh)
for i in (0,1): print('line',i,'gap Baseline|LIFU %.2f mm, LIFU|Day 7 %.2f mm'%(ext[('LIFU',i)][0]-ext[('Baseline',i)][1],ext[('Day 7',i)][0]-ext[('LIFU',i)][1]))
for k,(name,marks) in enumerate(ROWS):
    y=Y_ROW-k*ROWP
    ax.text(0.35,y,name,ha='left',va='center',fontsize=F_TXT,color=INK)
    for x,m in zip(X,marks):
        ax.text(x,y,m,ha='center',va='center',fontsize=F_VIS,color=INK if m=='+' else GREY)
print('top of the tallest icon %.1f mm of %.1f; lowest row at %.1f mm'%(top,H,Y_ROW-ROWP))
fig.savefig('figs/Fig1b_timeline_v7.png',dpi=600,facecolor='white'); fig.savefig('figs/Fig1b_timeline_v7.pdf',dpi=600)
print('saved Fig1b_timeline_v7',W,'x',H,'mm')
