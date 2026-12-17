"""Descriptive whole-cohort risk analyses. No prediction changes."""
import csv
from pathlib import Path
import sys, time
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion, label
from scipy.spatial import cKDTree
from design import ARMS, PAIRS, HERE
from score_projection import read, data, REGIONS, digest
from summarize_residual import export, describe

def binary(v):
    return {'WT':v!=0,'TC':(v==1)|(v==4),'ET':v==4}


def components(y,p):
    """Coordinates on a unit grid. Distances are undefined for a negative truth."""
    labels,n = label(p,np.ones((3,3,3),bool))
    counts = np.bincount(labels.ravel(),minlength=n+1)
    hits = np.bincount(labels[y],minlength=n+1)
    sizes = np.bincount(labels[p & ~binary_erosion(p)],minlength=n+1)
    dst = np.full(n+1,np.inf)
    if y.any() and n:
        surface = y & ~binary_erosion(y)
        tree = cKDTree(np.argwhere(surface))
        points = p & (hits[labels]==0)
        if points.any():
            np.minimum.at(dst, labels[points], tree.query(np.argwhere(points))[0])
    items = []
    for i in range(1,n+1):
        if not hits[i]:
            items.append(dict(component=i,voxels=int(counts[i]),surface=int(sizes[i]),
                              min_mm=float(dst[i]) if np.isfinite(dst[i]) else None,
                              remote=int(np.isfinite(dst[i]) and dst[i]>20)))
    return items


def inspect(root,case):
    folder = data.DEFAULT_CACHE_DIR/case
    gt = np.load(folder/'label.npy',mmap_mode='r').transpose(1,2,0)
    scores = read(root/'scores'/(case+'.json'))['scores']
    preds = {k:np.asarray(nib.load(root/k/(case+'.nii.gz')).dataobj) for k in ARMS}
    support = gt>0
    for p in preds.values():
        support |= p>0
    box = tuple(slice(a.min(),a.max()+1) for a in np.nonzero(support))
    truth = binary(gt[box])
    detail,rows = [],[]
    for k,pred in preds.items():
        for r,p in binary(pred[box]).items():
            y = truth[r]
            z = scores[k]
            n,t,h = (int(z[r+'_'+f]) for f in ('voxels','target','tp'))
            assert (n,t,h)==(p.sum(),y.sum(),(y&p).sum())
            items = components(y,p)
            detail.extend(dict(case=case,method=k,region=r,**d) for d in items)
            far = [d for d in items if d['remote']]
            rows.append(dict(case=case,method=k,region=r,target=t,pred=n,tp=h,
                recall_pct=100*h/t if t else None,positive_empty=int(t>0 and not n),
                positive_zero_nonempty=int(t>0 and n>0 and not h),negative_fp=n if not t else 0,
                disjoint=len(items),disjoint_voxels=sum(x['voxels'] for x in items),
                remote=len(far),remote_voxels=sum(x['voxels'] for x in far),
                remote_surface=sum(x['surface'] for x in far),hd95=z[r+'_hd95_mm'],dice=z[r+'_dice']))
    return detail,rows


def summarize(rows,ids):
    out = {}
    for k in ARMS:
        for r in REGIONS:
            group = [x for x in rows if x['method']==k and x['region']==r]
            assert [x['case'] for x in group]==ids
            sub = out[k+'_'+r] = {}
            for flag in ['positive_empty','positive_zero_nonempty','negative_fp','remote_voxels']:
                sub[flag] = {x['case']:x[flag] for x in group if x[flag]}
            for cutoff in [1,10]:
                sub['recall_lt_'+str(cutoff)] = {x['case']:x['recall_pct'] for x in group
                    if x['target'] and x['recall_pct']<cutoff}
    return out


def main(root):
    assert not any((root/f).exists() for f in ['components.csv','regions.csv','risk.json'])
    meta = read(root/'protocol.json')
    ids = meta['cases']
    assert len(ids) in (55,187)
    detail,rows = [],[]
    for c in ids:
        stop = time.monotonic()+600
        while not (root/'scores'/(c+'.json')).exists():
            assert time.monotonic()<stop, c
            time.sleep(1)
        d,r = inspect(root,c)
        print(c,flush=True)
        detail.extend(d)
        rows.extend(r)
    export(root/'components.csv',detail)
    export(root/'regions.csv',rows)
    summary = summarize(rows,ids)
    from design import PRIOR,ORIG20
    if meta["year"]==2020:PRIOR=ORIG20
    paired = list(csv.DictReader((PRIOR/'paired.csv').open()))
    paired=[r for r in paired if r['case'] in ids]
    assert [r['case'] for r in paired]==ids
    lookup = {(r['case'],r['method']):r for r in rows if r['region']=='ET' and r['target']}
    recall = {}
    for name,sub in [('positive',[c for c in ids if (c,'O') in lookup]),
                     ('small',[row['case'] for row in paired if int(row['small'])])]:
        x = {k:np.array([lookup[c,k]['recall_pct'] for c in sub]) for k in ARMS}
        recall[name] = dict(n=len(sub),means={k:float(v.mean()) for k,v in x.items()},
            effects={a+'-'+b:describe(x[a]-x[b],sub,True) for a,b in PAIRS})
    data.write_json(root/'risk.json',dict(events=summary,recall=recall,sha256=digest(Path(__file__))))
    print('Inspected',len(rows),'regions;',len(detail),'disjoint components')


if __name__=='__main__':
    main(Path(sys.argv[1]))
