import numpy as np, nibabel as nib, pandas as pd
from scipy import ndimage
import sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from rft import SPMModel

ATLAS_DIR='nas/temp_new_RRC_with_caudate/cmr/ROIs/rois'
class Atlas:
    def __init__(self,path=ATLAS_DIR+'/atlas.nii',txt=ATLAS_DIR+'/atlas.txt'):
        self.img=nib.load(path); self.data=np.asarray(self.img.dataobj).astype(int)
        self.labels=[l.strip() for l in open(txt,encoding='utf-8',errors='replace') if l.strip()]
        self.inv=np.linalg.inv(self.img.affine)
    def label_at_mni(self,xyz):
        ijk=np.round(self.inv@np.append(xyz,1))[:3].astype(int)
        if np.any(ijk<0) or np.any(ijk>=self.data.shape): return 'outside'
        v=self.data[tuple(ijk)]; return self.labels[v-1] if 1<=v<=len(self.labels) else 'unlabeled'
    def composition(self,mask_img,topn=3):
        from nilearn.image import resample_to_img
        r=resample_to_img(mask_img,self.img,interpolation='nearest',force_resample=True,copy_header=True)
        m=np.asarray(r.dataobj)>0; vals=self.data[m]; vals=vals[vals>0]
        if vals.size==0: return ''
        u,c=np.unique(vals,return_counts=True); order=np.argsort(-c)[:topn]
        return '; '.join(f'{self.labels[u[i]-1].split(" (")[0]} {100*c[i]/m.sum():.0f}%' for i in order)

def cluster_table(stat_img_path, spm_mat, con_index=0, p_unc=0.001, min_k=1, atlas=None, connectivity=18):
    M=SPMModel(spm_mat); STAT,eidf=M.con(con_index); u=M.u_height(p_unc,con_index)
    img=nib.load(stat_img_path); data=np.asarray(img.dataobj,dtype=float); data[~np.isfinite(data)]=0
    supra=data>u
    struct=ndimage.generate_binary_structure(3,2 if connectivity==18 else (1 if connectivity==6 else 3))
    lab,n=ndimage.label(supra,structure=struct)
    rows=[]
    for i in range(1,n+1):
        idx=np.argwhere(lab==i); k=len(idx)
        if k<min_k: continue
        vals=data[lab==i]; pk=idx[np.argmax(vals)]; peak=vals.max()
        xyz=(img.affine@np.append(pk,1))[:3]
        Pfwe,p_unc_k,Em,En=M.cluster_p(k,p_unc,con_index)
        row=dict(cluster=i,k_vox=k,k_mm3=k*abs(np.linalg.det(img.affine[:3,:3])),peak=peak,x=xyz[0],y=xyz[1],z=xyz[2],p_cluster_FWE=Pfwe,
                 p_peak_FWE=M.voxel_p_fwe(peak,con_index))
        if atlas is not None:
            row['peak_label']=atlas.label_at_mni(xyz)
            cm=nib.Nifti1Image((lab==i).astype(np.uint8),img.affine); row['composition']=atlas.composition(cm)
        rows.append(row)
    df=pd.DataFrame(rows).sort_values('k_vox',ascending=False).reset_index(drop=True) if rows else pd.DataFrame()
    return df, dict(u=u,STAT=STAT,df=(eidf,M.erdf),k_fwe05=M.k_fwe(0.05,p_unc,con_index),FWHM=M.FWHM,n_images=len(M.files))
