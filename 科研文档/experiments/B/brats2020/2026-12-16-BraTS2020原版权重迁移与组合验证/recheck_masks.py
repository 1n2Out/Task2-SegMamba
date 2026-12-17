"""Exploratory checks against original validation labels and historical parent outputs."""
import sys
from pathlib import Path
from time import monotonic, sleep

import nibabel as nib
import numpy as np
from scipy.ndimage import label

from design import OLD, ARMS, REPLAY, PAIRS
from score_transfer import data, read, digest, REGIONS
from summarize_residual import export
import csv

HISTORY = {'O':OLD.parent/'2026-12-02-small-et-val/baseline',
           'A':OLD.parent/'2026-12-04-encoder5-projection-bypass/accuracy/validation'}


def volume(path, affine):
    img = nib.load(path)
    assert img.shape==(240,240,155) and np.allclose(img.affine,affine)
    return np.asarray(img.dataobj)


def binary(arr,r):
    if r=='TC':
        return (arr==1)|(arr==4)
    return arr==4 if r=='ET' else arr>0


def inspect(root,c,src,rec,hist):
    folder = data.DEFAULT_CACHE_DIR/c
    info = read(folder/'metadata.json')
    def load(p):
        return volume(p,info['affine'])
    y = load(src)
    assert np.array_equal(y,np.load(folder/'label.npy',mmap_mode='r').transpose(1,2,0))
    assert rec['gt_sha256']==digest(folder/'label.npy')
    name = c+'.nii.gz'
    masks = {k:load(root/k/name) for k in ARMS}
    for k,ref in REPLAY.items():
        assert np.array_equal(masks[k],load(OLD/ref/name))
    ref = load(HISTORY['O']/'predictions'/name)
    row = dict(case=c,label_sha=digest(src),cache_image_sha=digest(folder/'image.npy'),
               historical_O_sha=digest(HISTORY['O']/'predictions'/name), **rec['masks_sha256'])
    row['O_old_diff'] = int((masks['O']!=ref).sum())
    row['B_O_diff'] = int((masks['O']!=masks['B']).sum())
    row['B_O_shared_old_changes'] = int(((masks['O']!=ref)&(masks['B']==ref)).sum())
    for k in HISTORY:
        old = hist[k][c]
        for r in REGIONS:
            for metric,scale in [('dice',100),('hd95_mm',1)]:
                f = r+'_'+metric
                row[k+'_'+f+'_vs_history'] = rec['scores'][k][f]-scale*float(old[f])
        row[k+'_ET_volume_change'] = rec['scores'][k]['ET_voxels']-int(old['ET_prediction_voxels'])
    # Crop the union to keep this independent label-level check inexpensive.
    support = y>0
    for x in masks.values():
        support |= x>0
    coords = np.nonzero(support)
    box = tuple(slice(x.min(),x.max()+1) for x in coords)
    y = y[box]
    masks = {k:v[box] for k,v in masks.items()}
    for a,b in PAIRS:
        x,z = masks[a],masks[b]
        diff = x!=z
        change = rec['changes'][a+'-'+b]
        assert change['changed']==np.count_nonzero(diff)
        assert change['corrected']==np.count_nonzero(x[diff]==y[diff])
        assert change['damaged']==np.count_nonzero(z[diff]==y[diff])
    regional = []
    for r in REGIONS:
        target = binary(y,r)
        for k,x in masks.items():
            p = binary(x,r)
            s = rec['scores'][k]
            tp = int(np.count_nonzero(p & target))
            size = int(np.count_nonzero(p))
            n = int(np.count_nonzero(target))
            assert [tp,size,n]==[s[r+'_'+f] for f in ('tp','voxels','target')]
            assert abs((200*tp/(size+n) if size+n else 100)-s[r+'_dice'])<1.e-10
            # Exploratory 26-connected components with no intersection at all.
            comp,count = label(p,structure=np.ones((3,3,3),dtype=bool))
            sizes = np.bincount(comp.ravel(),minlength=count+1)
            sizes[0] = 0
            sizes[np.unique(comp[target])] = 0
            regional.append(dict(case=c,method=k,region=r,target=n,predicted=size,tp=tp,
                                 fp=size-tp,fn=n-tp,components=count,
                                 disjoint_count=int(np.count_nonzero(sizes)),disjoint_voxels=int(sizes.sum()),
                                 largest_disjoint=int(sizes.max())))
    return row,regional


def main(root,follow):
    m = read(root/'protocol.json')
    manifest = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    assert m['cases']==manifest['splits']['val'] and len(m['cases'])==55
    hist,files = {},{}
    for k,path in HISTORY.items():
        summary = read(path/'summary.json')
        assert summary['split']=='val' and summary['manifest_sha256']==m['manifest']
        assert summary['checkpoint']['sha256']==m['A' if k=='A' else 'original']['sha256']
        with (path/'per_patient.csv').open() as f:
            hist[k] = {r['patient_id']:r for r in csv.DictReader(f)}
        assert list(hist[k])==m['cases']
        for name in ('summary.json','per_patient.csv'):
            files[str(path/name)] = digest(path/name)
    rows,regions = [],[]
    for i,c in enumerate(m['cases']):
        score = root/'scores'/(c+'.json')
        end = monotonic()+(240 if follow else 0)
        while not score.exists():
            if monotonic()>end:
                raise RuntimeError('Not scored '+c)
            sleep(1)
        path = data.DEFAULT_DATA_ROOT/manifest['cases'][c]['label']
        row,regional = inspect(root,c,path,read(score),hist)
        rows.append(row)
        regions.extend(regional)
        print(i+1,c,row['O_old_diff'],row['B_O_diff'],flush=True)
    export(root/'history.csv',rows)
    export(root/'regions.csv',regions)
    def stats(f):
        x = np.asarray([r[f] for r in rows])
        return dict(mean=float(x.mean()),median=float(np.median(x)),total=float(x.sum()),
                    max_abs=float(abs(x).max()),nonzero=int((abs(x)>1e-9).sum()))
    data.write_json(root/'mask_audit.json',dict(n=55,artifacts=files,script=digest(Path(__file__)),
        raw_label_matches=len(rows),replay_matches=len(rows)*3,checked_changes=len(rows)*len(PAIRS),
        regional_counts=len(regions),history={f:stats(f) for f in row if not isinstance(row[f],str)}))


if __name__=='__main__':
    main(Path(sys.argv[1]), '--follow' in sys.argv)
