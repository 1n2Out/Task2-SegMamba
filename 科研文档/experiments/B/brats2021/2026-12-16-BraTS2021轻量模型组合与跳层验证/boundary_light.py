"""Post-hoc localization of large nonempty HD95 shifts. Six-neighbour surface, 26-connected objects."""
import sys
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.ndimage import label, binary_erosion
from scipy.spatial import cKDTree
from groups import ARMS, digest, data, read
from score_light import volume, REGIONS, shared_data
from analyze_light import export


def region(x,r):
    if r=='WT':
        return x>0
    if r=='TC':
        return (x==1)|(x==4)
    assert r=='ET'
    return x==4


def objects(x,y):
    idx,n = label(x,structure=np.ones((3,3,3),bool))
    sizes = np.bincount(idx.ravel(),minlength=n+1)[1:]
    hits = np.bincount(idx[y],minlength=n+1)[1:]
    missed = sizes[hits==0]
    return int(missed.sum()),int(max(missed,default=0))


def inspect(c,r,gt,masks,scores,spacing):
    w = region(gt,r)
    ref = np.argwhere(w ^ binary_erosion(w))*spacing
    tree = cKDTree(ref)
    rows = []
    for k,pred in masks.items():
        v = region(pred,r)
        if not v.any():
            continue
        points = np.argwhere(v ^ binary_erosion(v))*spacing
        gt_dist = cKDTree(points).query(ref)[0]
        pred_dist = tree.query(points)[0]
        dist = np.r_[gt_dist,pred_dist]
        hd = float(np.percentile(dist,95))
        assert abs(hd-scores[k][r+'_hd95_mm'])<1e-7
        fn,largest_fn = objects(w,v)
        fp,largest_fp = objects(v,w)
        row = dict(case=c,region=r,method=k,hd95=hd,gt_p95=np.percentile(gt_dist,95),
                   pred_p95=np.percentile(pred_dist,95),gt_surface=len(ref),pred_surface=len(points),
                   fully_missed=fn,largest_missed=largest_fn,spurious=fp,largest_spurious=largest_fp)
        for cutoff in (5,10,15,20,25,30,40):
            row['gt_above_'+str(cutoff)] = int((gt_dist>cutoff).sum())
            row['pred_above_'+str(cutoff)] = int((pred_dist>cutoff).sum())
            row['percent_above_'+str(cutoff)] = 100*float(np.mean(dist>cutoff))
        rows.append(row)
    return rows


def main(root):
    manifest = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    ids = manifest['splits']['val']
    assert ids==read(root/'protocol.json')['val'] and len(ids)==187
    rows = []
    for c in ids:
        record = read(root/'scores'/(c+'.json'))
        scores = record['scores']
        chosen = []
        for r in REGIONS:
            if not scores['O'][r+'_target']:
                continue
            values = [s[r+'_hd95_mm'] for s in scores.values() if s[r+'_voxels']]
            if any(abs(a-b)>=10 for a,b in combinations(values,2)):
                chosen.append(r)
        if not chosen:
            continue
        raw = manifest['cases'][c]
        info = shared_data.check_cache(data.DEFAULT_CACHE_DIR,raw,data.DEFAULT_DATA_ROOT)
        gtpath = data.DEFAULT_DATA_ROOT/raw['label']
        assert digest(gtpath)==record['raw_gt_sha256']
        gt = volume(gtpath,info)
        masks = {}
        for k in ARMS:
            path = root/k/(c+'.nii.gz')
            assert digest(path)==record['masks_sha256'][k]
            masks[k] = volume(path,info)
        for r in chosen:
            rows.extend(inspect(c,r,gt,masks,scores,np.array(info['spacing_xyz_mm'])))
    export(root/'boundary.csv',rows)
    print('Reviewed',len(set((r['case'],r['region']) for r in rows)),'patient/region pairs.')


if __name__=='__main__':
    main(Path(sys.argv[1]))
