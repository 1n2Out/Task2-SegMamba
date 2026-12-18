"""Exploratory mechanism check. Never remove a component or edit a prediction."""
from pathlib import Path
import sys
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion,label
from scipy.spatial import cKDTree

from study import read,sha,rows
from aggregate import dump,export


def examine(out):
    summary = read(out/'summary.json')
    root = Path(summary['root'])
    m = read(out/'protocol.json')
    case = 'BraTS20_Training_361'
    assert m['year']==2020 and case in m['cases']
    assert sha(out/'summary.json')==read(out/'audit.json')['summary']
    d = read(root/'scores'/(case+'.json'))
    label_file = Path('../datasets/cache/BraTS2020')/case/'label.npy'
    assert sha(label_file)==d['gt_sha256']
    truth = np.load(label_file).transpose(1,2,0)>0
    x = np.argwhere(truth & ~binary_erosion(truth))
    tree = cKDTree(x)
    result,series,dist = {},[],{}
    table = rows(out/'regions.csv')
    for k in m['methods']:
        f = root/k/(case+'.nii.gz')
        assert sha(f)==d['masks_sha256'][k]
        pred = np.asarray(nib.load(f).dataobj)>0
        p = np.argwhere(pred & ~binary_erosion(pred))
        forward = tree.query(p)[0]
        backward = cKDTree(p).query(x)[0]
        pooled = dist[k] = np.r_[forward,backward]
        hd = float(np.quantile(pooled,.95))
        assert abs(hd-d['scores'][k]['WT_hd95_mm'])<1e-8
        components,n = label(pred,np.ones((3,3,3),bool))
        selected = np.setdiff1d(np.arange(1,n+1),components[truth])
        sizes = np.bincount(components.ravel(),minlength=n+1)
        surface_ids = components[tuple(p.T)]
        # For components outside the truth, the nearest foreground voxel is on its surface.
        remote = [i for i in selected if min(forward[surface_ids==i])>20]
        surface_mask = np.isin(surface_ids,remote)
        row, = [r for r in table if r['case']==case and r['method']==k and r['region']=='WT']
        assert sizes[remote].sum()==int(row['remote_voxels'])
        assert surface_mask.sum()==int(row['remote_surface'])
        result[k] = dict(HD95=hd,n_surface_distances=len(pooled),pred_to_gt_gt20=int(sum(forward>20)),
             gt_to_pred_gt20=int(sum(backward>20)),pct_gt20=100*float(np.mean(pooled>20)),
             remote_wt_voxels=int(sizes[remote].sum()),remote_surface_points=int(surface_mask.sum()),
             pct_remote_surface=100*float(surface_mask.sum())/len(pooled),
             largest_remote_voxels=int(max(sizes[remote],default=0)),
             wt_dice=float(row['dice']),macro_dice=d['scores'][k]['macro_dice'])
    pp = np.linspace(90.,99.9,199)
    quant = {k:np.percentile(v,pp) for k,v in dist.items()}
    for j,pt in enumerate(pp):
        series.append(dict(percentile=pt,**{k:q[j] for k,q in quant.items()}))
    delta = summary['quality']['all']['pairs']['P-L1-O']
    influence = {}
    for metric in ['WT_hd95_mm','macro_hd95_mm']:
        v = d['scores']['P-L1'][metric]-d['scores']['O'][metric]
        factor = len(m['cases'])
        influence[metric] = dict(delta_361=v,contribution=v/factor,full=delta[metric]['mean'],
             without_361=(delta[metric]['mean']*factor-v)/(factor-1))
    dump(out/'tail361.json',dict(case=case,analysis='post hoc',methods=result,
         pruning_vs_O=influence,source=sha(Path(__file__))))
    export(out/'tail361.csv',series)
    print(result['O'],result['P-L1'],result['V-Auto'],influence)


if __name__=='__main__':
    examine(Path(sys.argv[1]))
