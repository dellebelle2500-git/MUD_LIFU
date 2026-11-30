"""Fig 1c, v3 (2026-11-28, SL's AC-PC design): the 30 target centres of the 15 patients on Harvard-Oxford outlines, 127.8 x 58.7 mm.
    python scripts/fig1c_targets.py [inputs.xlsx] [atlas_inputs.npz]      -> figs/Fig1c_acpc_v3.png/pdf
Inputs (SL's archive Fig1c_ACPC_source.zip, 2026-11-28):
  Fig1c_ACPC_inputs.xlsx  sheet Centers: one centre per patient and side, in mm from that patient's anterior commissure (AC), x right,
                          y anterior along PC to AC, z superior. Each centre is the mean of the four sub-spots of a block, averaged over
                          the completed blocks (scripts/fig1c_check_inputs.py reproduces the 30 centres from the 552 sub-spot positions).
                          sheet Figure: AC and PC of the template (MNI 0, 2, -4 and 0, -26, -2) and the two section levels.
  atlas_inputs.npz        Harvard-Oxford cortical and subcortical probability maps (2 mm, FSL) with their affines.
Sections are oblique planes of the template in its own AC-PC frame: axial 3 mm below the AC-PC plane, coronal 6 mm anterior to the AC
(the rounded mean z and y of the centres). The centres are plotted at their native millimetre offsets from the AC, without scaling to the template.
Outlines: zero level of p_k - max(p_other, 35) on a 0.15-mm grid (trilinear sampling, 0.6-mm Gaussian), as in v2. Cortical maps are split at x = 0.
Display: radiological (patient right on the image left), as the planning MRI in panel d. Text 6 pt."""
import sys, numpy as np, matplotlib, warnings; warnings.filterwarnings('ignore')
matplotlib.use('Agg'); from _paths import ROOT; sys.path.insert(0,ROOT)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import ndimage
from openpyxl import load_workbook
from helpers.fig_style import apply_base_style
apply_base_style(); MM=1/25.4; FS=6.0
XLSX=sys.argv[1] if len(sys.argv)>1 else 'data/fig1c/Fig1c_ACPC_inputs.xlsx'
NPZ=sys.argv[2] if len(sys.argv)>2 else 'data/fig1c/atlas_inputs.npz'
# ------------------------------------------------------------------ inputs
wb=load_workbook(XLSX,data_only=True,read_only=True)
def recs(name):
    rows=wb[name].values; h=next(rows)
    return [dict(zip(h,r)) for r in rows if any(v is not None for v in r)]
CEN=recs('Centers'); SET={r['key']:r['value'] for r in recs('Figure')}; wb.close()
PT=np.array([[r[f'native_ac_{a}_mm'] for a in 'xyz'] for r in CEN],float); NPAT=len({r['subject_id'] for r in CEN})
assert PT.shape==(30,3) and NPAT==15 and np.isfinite(PT).all()
AC=np.array([SET[f'template_ac_{a}_mm'] for a in 'xyz'],float); PC=np.array([SET[f'template_pc_{a}_mm'] for a in 'xyz'],float)
ZCUT=float(SET['axial_z_mm']); YCUT=float(SET['coronal_y_mm'])
ant=(AC-PC)/np.linalg.norm(AC-PC); right=np.array([1.0,0,0]); right-=right@ant*ant; right/=np.linalg.norm(right)
BASIS=np.column_stack((right,ant,np.cross(right,ant)))                 # columns: right, anterior, superior of the template AC-PC frame, in MNI
print('template AC-PC distance %.1f mm, tilt of the AC-PC line against the MNI y axis %.1f deg'%(np.linalg.norm(AC-PC),np.degrees(np.arctan2(abs(ant[2]),ant[1]))))
Z=np.load(NPZ,allow_pickle=False)
VOL=[]                                                                  # (name, array, inverse affine, is_subcortical)
A=np.linalg.inv(Z['sub_affine']); D=Z['sub_data']
for i,nm in enumerate(Z['sub_names'].tolist()):
    if 'White Matter' in nm or 'Cerebral Cortex' in nm: continue
    VOL.append((nm,D[...,i].astype(np.float32),A,True))
A=np.linalg.inv(Z['cortex_affine']); D=Z['cortex_data']; aff=Z['cortex_affine']
xs=aff[0,0]*np.arange(D.shape[0])+aff[0,3]; RMASK=(xs>0)[:,None,None]
for i,nm in enumerate(Z['cortex_names'].tolist()):
    v=D[...,i].astype(np.float32)
    VOL.append(('Right '+nm,v*RMASK,A,False)); VOL.append(('Left '+nm,v*(~RMASK),A,False))
LABELS={'Caudate':'Caud','Putamen':'Put','Pallidum':'Pall','Ventrical':'LV','Ventricle':'LV'}
BG=35.0; SIG=0.6; STEP=0.15
C_T='#E41A1C'; C_ACB='#CFE8D8'; C_SUB='#111111'; C_CTX='#8C8C8C'; C_AC='#777777'
def section(plane,ur,vr):
    u=np.arange(ur[0],ur[1]+1e-6,STEP); v=np.arange(vr[0],vr[1]+1e-6,STEP); U,V=np.meshgrid(u,v)
    cl=np.stack((U,V,np.full_like(U,ZCUT)),-1) if plane=='axial' else np.stack((U,np.full_like(U,YCUT),V),-1)
    ras=AC+cl@BASIS.T; keep=[]; S=[]
    for nm,arr,Ai,sub in VOL:
        ijk=ras@Ai[:3,:3].T+Ai[:3,3]
        r=ndimage.map_coordinates(arr,np.moveaxis(ijk,-1,0),order=1,mode='constant')
        if r.max()<BG*0.5: continue
        f=ndimage.gaussian_filter(r,SIG/STEP).astype(np.float32)
        if f.max()>BG: keep.append((nm,sub)); S.append(f)
    return u,v,keep,np.stack(S)
def plate(ax,plane,ur,vr,title,k):
    u,v,keep,S=section(plane,ur,vr); px=STEP*STEP; U,V=np.meshgrid(u,v)
    dots=PT[:,[0,1]] if plane=='axial' else PT[:,[0,2]]
    top=np.argmax(S,axis=0); srt=np.sort(S,axis=0); t1,t2=srt[-1],srt[-2]
    dd=np.min(np.hypot(U[...,None]-dots[:,0],V[...,None]-dots[:,1]),axis=2)
    for i,(nm,sub) in enumerate(keep):
        other=np.where(top==i,t2,t1); f=S[i]-np.maximum(other,BG)
        m=f>0; lbl,nl=ndimage.label(m)
        for j in range(1,nl+1):                                        # drop islands < 4 mm^2
            if (lbl==j).sum()*px<4: f[lbl==j]=-1; m[lbl==j]=False
        if not m.any(): continue
        key=nm.split()[-1]
        if key=='Accumbens':
            ax.contourf(u,v,f,levels=[0,1e9],colors=[C_ACB],zorder=1)
            print(' ',plane,nm,'area %.0f mm2 | centres inside the outline in this plane: %d of 15'%(m.sum()*px,sum(m[np.argmin(abs(v-d[1])),np.argmin(abs(u-d[0]))] for d in dots[(dots[:,0]>0)==nm.startswith('Right')])))
        ax.contour(u,v,f,levels=[0],colors=C_SUB if sub else C_CTX,linewidths=0.55 if sub else 0.4,zorder=2)
        tag=LABELS.get(key)
        if tag is None: continue
        # label inside the largest piece, where a box of the text size fits and the targets are at least 1.5 mm away
        lbl,nl=ndimage.label(m); sizes=ndimage.sum(m,lbl,range(1,nl+1)); mj=lbl==(int(np.argmax(sizes))+1)
        tw=(len(tag)*0.56*FS*0.3528+0.8)/k; th=(0.72*FS*0.3528+0.8)/k   # text box in atlas mm (Arial, 6 pt) with a 0.4-mm margin
        fit=ndimage.binary_erosion(mj&(dd>1.5),structure=np.ones((int(round(th/STEP))|1,int(round(tw/STEP))|1),bool))
        if not fit.any(): print('  no room for',tag,'in',nm,plane); continue
        d=ndimage.distance_transform_edt(mj)*fit; iy,ix=np.unravel_index(d.argmax(),d.shape)
        ax.text(u[ix],v[iy],tag,ha='center',va='center',fontsize=FS,color='#111',zorder=3)
    ax.axhline(0,color=C_AC,lw=0.5,ls=(0,(3,2)),zorder=1.5)             # level of the AC: y = 0 (axial) or z = 0 (coronal)
    ax.scatter(dots[:,0],dots[:,1],s=4.4,c=C_T,edgecolors='white',linewidths=0.3,zorder=4)
    ax.set_xlim(ur[1],ur[0]); ax.set_ylim(*vr); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(0.6); sp.set_color('#111')
    ax.set_title(title,fontsize=FS,pad=2.0,color='#111')
    ax.text(0.0,1.0,'R',transform=ax.transAxes,ha='left',va='bottom',fontsize=FS)
    ax.text(1.0,1.0,'L',transform=ax.transAxes,ha='right',va='bottom',fontsize=FS)
W,H=127.8,58.7; fig=plt.figure(figsize=(W*MM,H*MM))
UR=(float(SET['x_min_mm']),float(SET['x_max_mm'])); VA=(float(SET['axial_y_min_mm']),float(SET['axial_y_max_mm'])); VC=(float(SET['coronal_z_min_mm']),float(SET['coronal_z_max_mm']))
PW=60.5; K=PW/(UR[1]-UR[0]); PH=(VA[1]-VA[0])*K; X1,X2,Y0=1.0,W-1.0-PW,7.6    # plate 60.5 x 44 mm, 0.917 mm on the page per mm of anatomy
desc=lambda c,a,b,ref: 'through the '+ref if c==0 else '%g mm %s the %s'%(abs(c),a if c<0 else b,ref)
ax1=fig.add_axes([X1/W,Y0/H,PW/W,PH/H]); plate(ax1,'axial',UR,VA,'Axial, '+desc(ZCUT,'below','above','AC-PC plane'),K)
ax2=fig.add_axes([X2/W,Y0/H,PW/W,PH/H]); plate(ax2,'coronal',UR,VC,'Coronal, '+desc(YCUT,'posterior to','anterior to','AC'),K)
hd=[Line2D([],[],ls='',marker='o',ms=3.2,mfc=C_T,mec='white',mew=0.3,label='target (%d patients, both sides)'%NPAT),
    Line2D([],[],ls='',marker='s',ms=4.6,mfc=C_ACB,mec='#111',mew=0.5,label='nucleus accumbens (NAc)'),
    Line2D([],[],ls=(0,(3,2)),lw=0.5,color=C_AC,label='level of the AC')]
fig.legend(handles=hd,loc='lower left',bbox_to_anchor=(X1/W,0.6/H),ncol=3,frameon=False,fontsize=FS,handlelength=1.6,columnspacing=2.2,handletextpad=0.5,borderaxespad=0.0,borderpad=0.0)
xb=W-1.0-7.4-10*K; yb=2.05                                              # 10-mm bar at the scale of the plates, right end of the legend row
fig.add_artist(Line2D([xb/W,(xb+10*K)/W],[yb/H,yb/H],color='#111',lw=1.0,solid_capstyle='butt'))
fig.text((xb+10*K+1.0)/W,yb/H,'10 mm',ha='left',va='center',fontsize=FS)
out='figs/Fig1c_acpc_v3'
for e in ('png','pdf'): fig.savefig(f'{out}.{e}',dpi=600,facecolor='white')
# 3-D check for the notes: how many centres lie inside the Harvard-Oxford accumbens of the template (same offsets from the AC, no scaling)
ras=AC+PT@BASIS.T; Ai=np.linalg.inv(Z['sub_affine']); ijk=(ras@Ai[:3,:3].T+Ai[:3,3]).T; nm=Z['sub_names'].tolist()
pL=ndimage.map_coordinates(Z['sub_data'][...,nm.index('Left Accumbens')].astype(np.float32),ijk,order=1); pR=ndimage.map_coordinates(Z['sub_data'][...,nm.index('Right Accumbens')].astype(np.float32),ijk,order=1)
p=np.where(PT[:,0]>0,pR,pL); print('3-D: Harvard-Oxford accumbens probability at the 30 centres: median %.0f%%, >= 50%% in %d, >= 25%% in %d, 0%% in %d'%(np.median(p),(p>=50).sum(),(p>=25).sum(),(p==0).sum()))
print('saved',out,W,'x',H,'mm | plate',PW,'x',round(PH,1),'mm | scale',round(K,3))
