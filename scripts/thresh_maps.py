"""Make cluster-FWE-thresholded maps (CDT p<0.001, cluster FWE p<0.05) from SPM t/F maps."""
import numpy as np, nibabel as nib, sys, os
from scipy import ndimage
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from rft import SPMModel

def fwe_threshold_map(stat_path, spm_mat, con_index=0, p_unc=0.001, alpha=0.05, connectivity=18, signed=False):
    M=SPMModel(spm_mat); u=M.u_height(p_unc,con_index)
    img=nib.load(stat_path); d=np.asarray(img.dataobj,dtype=float); d[~np.isfinite(d)]=0
    struct=ndimage.generate_binary_structure(3,2)
    out=np.zeros_like(d)
    lab,n=ndimage.label(d>u,structure=struct)
    keep=[]
    for i in range(1,n+1):
        k=int((lab==i).sum())
        if M.cluster_p(k,p_unc,con_index)[0]<alpha: keep.append(i)
    if keep: out[np.isin(lab,keep)]=d[np.isin(lab,keep)]
    return nib.Nifti1Image(out,img.affine), u, keep

def combine_pos_neg(pos_img,neg_img):
    p=np.asarray(pos_img.dataobj); n=np.asarray(neg_img.dataobj)
    return nib.Nifti1Image(p-n,pos_img.affine)
