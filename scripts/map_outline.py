"""Display helpers shared by the map panels (2026-11-27, SL): smooth cluster outlines instead of circles.
The thresholded 2-mm map is brought to the 1-mm grid of the MNI background for display only. The cluster mask is interpolated linearly and
smoothed (Gaussian, sigma 1 mm); its 0.5 level is the outline. The t values are smoothed inside the mask only (normalised convolution), so
the coloured area ends at the outline. Cluster extents and voxel counts in text and tables come from the 2-mm maps."""
import numpy as np, nibabel as nib
from scipy import ndimage as ndi
from nilearn import datasets, image
bg=datasets.load_mni152_template(resolution=1); SIG=1.0; OUT=dict(colors='#111111',linewidths=0.55)
def to_bg(arr,affine): return image.resample_to_img(nib.Nifti1Image(np.asarray(arr,np.float32),affine),bg,interpolation='linear',force_resample=True,copy_header=True).get_fdata()
def display_map(img):
    d=img.get_fdata(); out=np.zeros(bg.shape,np.float32)
    for s in (-1,1):
        m=(d*s>0)
        if not m.any(): continue
        Ms=ndi.gaussian_filter(to_bg(m,img.affine),SIG); Ts=ndi.gaussian_filter(to_bg(np.where(m,d,0.0),img.affine),SIG)
        out=np.where(Ms>=0.5,Ts/np.maximum(Ms,1e-3),out)
    return nib.Nifti1Image(out,bg.affine)
def outline(disp,mask,affine): disp.add_contours(nib.Nifti1Image(ndi.gaussian_filter(to_bg(mask,affine),SIG).astype(np.float32),bg.affine),levels=[0.5],**OUT)
