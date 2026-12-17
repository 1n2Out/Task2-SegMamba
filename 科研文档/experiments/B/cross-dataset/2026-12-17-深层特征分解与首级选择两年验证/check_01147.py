"""Post hoc audit of the direction contributing to the HD95 jump. No model run."""
import hashlib,json,sys,csv
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion,generate_binary_structure
from scipy.spatial import cKDTree
root=Path(sys.argv[1])
case='BraTS2021_01147'
labels=Path('../datasets/cache/BraTS2021')/case/'label.npy'
score=json.loads((root/'scores'/(case+'.json')).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(labels)==score['gt_sha256']
def surf(mask):
    return np.column_stack(np.where(mask&~binary_erosion(mask,generate_binary_structure(3,1))))
truth=surf(np.load(labels).transpose(1,2,0)>0)
r={}
for arm in ['O','V','VP4','VI']:
    f=root/arm/(case+'.nii.gz')
    assert sha(f)==score['masks_sha256'][arm]
    pred=surf(np.asarray(nib.load(f).dataobj)>0)
    fp=cKDTree(truth).query(pred)[0]
    fn=cKDTree(pred).query(truth)[0]
    dist=np.concatenate((fp,fn))
    actual=np.quantile(dist,.95)
    assert abs(actual-score['scores'][arm]['WT_hd95_mm'])<1e-8
    r[arm]=dict(hd95=actual,total=len(dist),pred_to_gt_over20=int(sum(fp>20)),
                gt_to_pred_over20=int(sum(fn>20)),pct_over20=100*float(np.mean(dist>20)))
with Path(sys.argv[2]).open('x') as f:json.dump(r,f,indent=2)
print(r)
