"""Verify GT component coverage in 01147, a descriptive audit only."""
from pathlib import Path
import json,sys,numpy as np,nibabel as nib
from scipy.ndimage import label
root=Path(sys.argv[1])
a,n=label(np.load('../datasets/cache/BraTS2021/BraTS2021_01147/label.npy').transpose(1,2,0)>0,np.ones((3,)*3))
r={'target':np.bincount(a.ravel())[1:].tolist()}
for k in ['O','V','VP4','VI']:
    p=np.asarray(nib.load(root/k/'BraTS2021_01147.nii.gz').dataobj)>0
    r[k]=np.bincount(a[p],minlength=n+1)[1:].tolist()
with Path(sys.argv[2]).open('x') as f:json.dump(r,f,indent=2)
