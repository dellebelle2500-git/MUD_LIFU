"""Fig 1d (2026-11-26, SL's Fig 1 format): low-magnification ExAblate planning MRI (SL's crop, assets/planning_whole_user.png, 558 x 558 px)
as a 46.2 x 46.2 mm panel with R/L marks and a 10-mm scale bar. Scale: the two target centres are 85.1 px apart = 21.5 mm on the
workstation ruler, i.e. 3.95 px per mm, so 10 mm = 39.5 px. Radiological orientation (patient right on the image left), as on the workstation.
    python scripts/fig1d_planning.py   -> figs/Fig1d_planning_v1.png/pdf"""
import sys, matplotlib
matplotlib.use('Agg'); from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from PIL import Image
from helpers.fig_style import apply_base_style
apply_base_style(); MM=1/25.4; FS=6.0; PXMM=3.95
im=Image.open('assets/planning_whole_user.png'); w,h=im.size
fig=plt.figure(figsize=(46.2*MM,46.2*MM)); ax=fig.add_axes([0,0,1,1]); ax.imshow(im,interpolation='lanczos'); ax.set_xlim(0,w); ax.set_ylim(h,0); ax.axis('off')
ST=[pe.withStroke(linewidth=1.2,foreground='black')]
ax.text(w*0.035,h*0.03,'R',color='white',fontsize=FS,fontweight='bold',va='top',ha='left',path_effects=ST)
ax.text(w*0.965,h*0.03,'L',color='white',fontsize=FS,fontweight='bold',va='top',ha='right',path_effects=ST)
x1=w*0.74; x0=x1-10*PXMM; yb=h*0.955                      # bar over brain tissue, clear of the skull contour
ax.plot([x0,x1],[yb,yb],color='black',lw=2.2,solid_capstyle='butt'); ax.plot([x0,x1],[yb,yb],color='white',lw=1.4,solid_capstyle='butt')
ax.text((x0+x1)/2,yb-h*0.018,'10 mm',color='white',fontsize=FS,ha='center',va='bottom',path_effects=ST)
for e in ('png','pdf'): fig.savefig(f'figs/Fig1d_planning_v1.{e}',dpi=600,facecolor='white')
print('saved Fig1d_planning_v1 46.2 x 46.2 mm; 10-mm bar = %.2f mm on the page'%(10*PXMM/w*46.2))
