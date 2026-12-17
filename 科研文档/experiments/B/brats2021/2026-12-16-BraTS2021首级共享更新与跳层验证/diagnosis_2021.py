"""Exploratory only. Inspect a high-leverage WT example and the nature of shared changes."""
from pathlib import Path
import sys
from time import monotonic,sleep

import numpy as np
import nibabel as nib
from scipy.ndimage import binary_erosion,label
from scipy.spatial import cKDTree

from groups import data, read, digest, ARMS, HERE
from analyze_2021 import export, describe, median_effect


def inspect_wt(gt,masks,record):
    w = gt>0
    labels,n = label(w,structure=np.ones((3,3,3),bool))
    sizes = np.bincount(labels.ravel())
    components = np.argsort(-sizes[1:])[:5]+1
    surface = np.argwhere(w ^ binary_erosion(w))
    targets = labels[tuple(surface.T)]
    tree = cKDTree(surface)
    out = dict(n_gt_components=n,gt_surface=len(surface),case=record['case'],by_arm={})
    for k,y in masks.items():
        v = y>0
        pts = np.argwhere(v ^ binary_erosion(v))
        to_pred = cKDTree(pts).query(surface)[0]
        to_true = tree.query(pts)[0]
        dist = np.r_[to_pred,to_true]
        hd = float(np.percentile(dist,95))
        assert abs(hd-record['scores'][k]['WT_hd95_mm'])<1e-8
        hits = np.bincount(labels[v], minlength=n+1)
        out['by_arm'][k] = dict(hd95=hd,pred_surface=len(pts),gt_gt10=int((to_pred>10).sum()),
            pred_gt10=int((to_true>10).sum()),pooled_pct_gt10=100*float(np.mean(dist>10)),
            gt_p95=float(np.percentile(to_pred,95)),pred_p95=float(np.percentile(to_true,95)),
            components=[dict(size=int(sizes[i]),tp=int(hits[i]),surface=int((targets==i).sum()),
                             above10=int((to_pred[targets==i]>10).sum()),
                             min_mm=float(to_pred[targets==i].min()),median_mm=float(np.median(to_pred[targets==i])),
                             label_counts=np.bincount(gt[labels==i],minlength=5).tolist()) for i in components])
    return out


def classify(gt,masks,record):
    # A P4 change can be shared with I or different. Quantify advantages relative to truth.
    g,p,i = (masks[k] for k in ['G','P4','I'])
    support = (p!=g)|(i!=g)
    g,p,i,y = [vol[support] for vol in (g,p,i,gt)]
    groups = dict(both_same=(p==i),only_skip=(g==p),only_p=(g==i),
                  both_different=(p!=i)&(p!=g)&(i!=g))
    assert sum(sel.sum() for sel in groups.values())==len(y)
    row = dict(case=record['case'])
    for key,sel in groups.items():
        row[key] = int(sel.sum())
        for k,pred in [('G',g),('P4',p),('I',i)]:
            row[key+'_'+k+'_right'] = int((sel&(pred==y)).sum())
    assert sum(row[k] for k in ('only_p','both_same','both_different'))==record['changes']['P4-G']['changed']
    assert sum(row[k] for k in ('only_skip','both_same','both_different'))==record['changes']['I-G']['changed']
    assert len(y)-row['both_same']==record['changes']['P4-I']['changed']
    assert sum(row[k+'_P4_right']-row[k+'_I_right'] for k in groups)==(
        record['changes']['P4-I']['corrected']-record['changes']['P4-I']['damaged'])
    return row


def main(root,follow):
    m = read(root/'protocol.json')
    ids = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')['splits']['val']
    assert ids==m['cases']==read(HERE/'groups.json')['val']
    focus = 'BraTS2021_01147'
    rows,records = [],{}
    result = dict(script=digest(Path(__file__)))
    for j,c in enumerate(ids):
        path = root/'scores'/(c+'.json')
        end = monotonic()+(480 if follow else 0)
        while not path.exists():
            if monotonic()>end:
                raise RuntimeError(str(path))
            sleep(2)
        rec = records[c] = read(path)
        assert rec['case']==c
        gt = np.load(data.DEFAULT_CACHE_DIR/c/'label.npy',mmap_mode='r').transpose(1,2,0)
        arms = ARMS if c==focus else ('G','P4','I')
        masks = {k:np.asarray(nib.load(root/k/(c+'.nii.gz')).dataobj) for k in arms}
        rows.append(classify(gt,masks,rec))
        if c==focus:
            result['wt'] = inspect_wt(gt,masks,rec)
            print(result['wt'],flush=True)
        if (j+1)%40==0:
            print('Checked',j+1,flush=True)
    export(root/'spatial.csv',rows)
    result['totals'] = {k:sum(r[k] for r in rows) for k in rows[0] if k!='case'}
    result['fractions'] = {}
    for k in ['I','P4']:
        denominator = np.array([records[c]['changes'][k+'-G']['changed'] for c in ids])
        ix = denominator>0
        shared = np.array([r['both_same'] for r in rows])
        result['fractions'][k] = dict(n=int(ix.sum()),**median_effect(100*shared[ix]/denominator[ix]))
    result['exclude_01147'] = {}
    subset = [c for c in ids if c!=focus]
    for k in ['P4-D4','D4-G','P4-I']:
        a,b = k.split('-')
        def delta(f):
            return np.array([records[c]['scores'][a][f]-records[c]['scores'][b][f] for c in subset])
        result['exclude_01147'][k] = {f:describe(delta(f),subset,f.endswith('dice'))
            for f in ['macro_dice','macro_hd95_mm','WT_dice','WT_hd95_mm']}
    data.write_json(root/'diagnosis.json',result)


if __name__=='__main__':
    main(Path(sys.argv[1]),'--follow' in sys.argv)
