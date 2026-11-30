"""Consistency checks of the Fig. 1c inputs (2026-11-28). Prints group summaries only, no per-patient rows."""
import sys, numpy as np, openpyxl, collections
wb=openpyxl.load_workbook(sys.argv[1],data_only=True)
def recs(n):
    ws=wb[n]; h=[c.value for c in ws[1]]
    return [dict(zip(h,r)) for r in ws.iter_rows(min_row=2,values_only=True) if any(v is not None for v in r)]
B,Sp,C=recs('Blocks'),recs('Subspots'),recs('Centers')
fr={}
for r in B:
    ac=np.array([r[f'ac_{a}_mm'] for a in 'ras'],float); pc=np.array([r[f'pc_{a}_mm'] for a in 'ras'],float)
    ax=np.array([[r[f'{k}_unit_{a}'] for a in 'ras'] for k in ('right','anterior','superior')],float)
    fr[(r['patient_id'],r['block'])]=(ac,pc,ax,r)
orth=max(np.abs(ax@ax.T-np.eye(3)).max() for ac,pc,ax,r in fr.values()); det=[np.linalg.det(ax) for ac,pc,ax,r in fr.values()]
ant=max(np.abs(ax[1]-(ac-pc)/np.linalg.norm(ac-pc)).max() for ac,pc,ax,r in fr.values())
dd=max(abs(np.linalg.norm(ac-pc)-r['ac_pc_distance_mm']) for ac,pc,ax,r in fr.values())
print('frames',len(fr),'| orthonormality error',f'{orth:.1e}','| det range',round(min(det),6),round(max(det),6),'| anterior axis vs (AC-PC)/|AC-PC| max diff',f'{ant:.1e}','| AC-PC distance check',f'{dd:.1e}')
sp=collections.defaultdict(dict)
for r in Sp:
    ac,pc,ax,_=fr[(r['patient_id'],r['block'])]; p=ax@(np.array([r[f'mri_{a}_mm'] for a in 'ras'],float)-ac)
    sp[(r['patient_id'],r['block'],r['side'])][r['subspot']]=(p,np.array([r[f'native_ac_{a}_mm'] for a in 'xyz'],float))
print('subspot rows',len(Sp),'| groups',len(sp),'| subspots per group',collections.Counter(len(v) for v in sp.values()),'| max |recomputed - stored| subspot',f"{max(np.abs(a-b).max() for g in sp.values() for a,b in g.values()):.1e}")
bc=collections.defaultdict(list)
for (pid,blk,side),g in sp.items(): bc[(pid,side)].append(np.mean([a for a,b in g.values()],axis=0))
cen={(r['subject_id'],r['side']):np.array([r[f'native_ac_{a}_mm'] for a in 'xyz'],float) for r in C}
print('centers',len(cen),'| max |recomputed - Centers sheet|',f"{max(np.abs(np.mean(bc[k],axis=0)-cen[k]).max() for k in cen):.1e}",'| blocks per patient',sorted(collections.Counter(len(bc[(p,'L')]) for p in {k[0] for k in cen}).items()))
# stored block centres in the Blocks sheet against the subspot means
e=0
for (pid,blk),(ac,pc,ax,r) in fr.items():
    for side,nm in (('L','left'),('R','right')):
        m=np.mean([a for a,b in sp[(pid,blk,side)].values()],axis=0); e=max(e,np.abs(m-np.array([r[f'{nm}_center_{a}_mm'] for a in 'xyz'],float)).max())
print('block centres vs subspot means, max diff',f'{e:.1e}')
# geometry of the sub-spots within a block and spread of block centres within a patient
ext=[np.ptp(np.array([a for a,b in g.values()]),axis=0) for g in sp.values()]; print('sub-spot extent within a block (mm, x y z): median',np.median(ext,axis=0).round(2),'max',np.max(ext,axis=0).round(2))
wsd=[np.linalg.norm(np.array(v)-np.mean(v,axis=0),axis=1).max() for v in bc.values()]; print('block centre to patient centre distance (mm): median of maxima',round(float(np.median(wsd)),2),'largest',round(float(np.max(wsd)),2))
A=np.array(list(cen.values())); side=np.array([k[1] for k in cen])
for s in 'LR': print(s,'mean',A[side==s].mean(0).round(2),'sd',A[side==s].std(0,ddof=1).round(2))
lat=np.abs(A[:,0]); print('both sides: lateral',lat.mean().round(2),'sd',lat.std(ddof=1).round(2),'range',lat.min().round(1),lat.max().round(1),'| anterior',A[:,1].mean().round(2),A[:,1].std(ddof=1).round(2),A[:,1].min().round(1),A[:,1].max().round(1),'| inferior',(-A[:,2]).mean().round(2),A[:,2].std(ddof=1).round(2),(-A[:,2]).min().round(1),(-A[:,2]).max().round(1))
pid=sorted({k[0] for k in cen}); sep=[np.linalg.norm(cen[(p,'R')]-cen[(p,'L')]) for p in pid]; print('distance between the two centres of a patient: mean',round(float(np.mean(sep)),1),'range',round(min(sep),1),round(max(sep),1))
