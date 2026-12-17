"""Post hoc review. No image correction, postprocessing or changes to the primary cohort."""
import csv
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion,label
from scipy.spatial import cKDTree

from design import ARMS, OLD
from score_transfer import data, read, digest
from summarize_residual import describe, export

HIST = OLD.parent/'2026-12-04-original-encoder5-bypass/statistics/paired_patients.csv'


def wt_distances(root,c):
    gt = np.load(data.DEFAULT_CACHE_DIR/c/'label.npy',mmap_mode='r').transpose(1,2,0)>0
    scores = read(root/'scores'/(c+'.json'))['scores']
    g = np.argwhere(gt ^ binary_erosion(gt))
    tree = cKDTree(g)
    results = {}
    for k in ARMS:
        w = np.asarray(nib.load(root/k/(c+'.nii.gz')).dataobj)>0
        lab,n = label(w,structure=np.ones((3,3,3),bool))
        counts = np.bincount(lab.ravel())
        hits = np.bincount(lab[gt],minlength=n+1)
        p = np.argwhere(w ^ binary_erosion(w))
        pred_to_gt = tree.query(p)[0]
        gt_to_pred = cKDTree(p).query(g)[0]
        both = np.r_[pred_to_gt,gt_to_pred]
        hd = float(np.percentile(both,95))
        assert abs(hd-scores[k]['WT_hd95_mm'])<1.e-9
        comp = lab[tuple(p.T)]
        unrelated = hits[comp]==0
        results[k] = dict(hd95=hd, predicted_surface=len(p), target_surface=len(g),
                          gt_to_pred_p95=float(np.percentile(gt_to_pred,95)),
                          pred_to_gt_p95=float(np.percentile(pred_to_gt,95)),
                          target_over_10mm=int((gt_to_pred>10).sum()),
                          pred_over_10mm=int((pred_to_gt>10).sum()),
                          disjoint_pred_over_10mm=int((unrelated & (pred_to_gt>10)).sum()),
                          disjoint_pct_of_pooled_surface=float(100*unrelated.sum()/len(both)),
                          largest_components=[])
        for i in np.argsort(-counts[1:])[:6]+1:
            dist = pred_to_gt[comp==i]
            results[k]['largest_components'].append(dict(size=int(counts[i]),tp=int(hits[i]),
                   surface=len(dist),min_mm=float(dist.min()),median_mm=float(np.median(dist)),
                   max_mm=float(dist.max())))
    return results


def main(root):
    with (root/'paired.csv').open() as f:
        rows = list(csv.DictReader(f))
    ids = [r['case'] for r in rows]
    assert ids==data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')['splits']['val']
    with HIST.open() as f:
        old = {r['patient_id']:r for r in csv.DictReader(f)}
    assert list(old)==ids
    history = []
    for c in ids:
        if c[-3:] in ('086','298','281','361'):
            for k in ('original','deep_only','light_decoder2','both'):
                history.append(dict(case=c,parent=k,**{f:old[c][k+'_'+f] for f in
                  ('WT_hd95_mm','ET_prediction_voxels','ET_tp_voxels','TC_hd95_mm','ET_hd95_mm')}))
    export(root/'prior_ablation.csv',history)
    def col(k,f):
        return np.array([float(r[k+'_'+f]) for r in rows])
    def who(flag):
        return [c for c,v in zip(ids,flag) if v]
    focus = next(c for c in ids if c.endswith('_361'))
    s = dict(prior_source=str(HIST),sha256=digest(HIST),script=digest(Path(__file__)),
             wt_361=wt_distances(root,focus))
    for a,b in [('AB','O'),('A','O'),('B','O'),('AB','A')]:
        diff = {r:col(a,r+'_hd95_mm')-col(b,r+'_hd95_mm') for r in ('macro','WT','TC','ET')}
        attribution = {}
        for reg,x in diff.items():
            attribution[reg] = dict(mean=float(np.mean(x)),omission={})
            for omit in [('086',),('361',),('086','361')]:
                keep = np.array([c[-3:] not in omit for c in ids])
                attribution[reg]['omission']['_'.join(omit)] = float(np.mean(x[keep]))
        s[a+'-'+b] = attribution
    jumps = [col(k,'macro_dice')-col('O','macro_dice') for k in ('A','AB')]
    s['shared_drops'] = who((jumps[0]<-1)&(jumps[1]<-1))
    s['new_drops'] = who((jumps[0]>=-1)&(jumps[1]<-1))
    s['resolved_drops'] = who((jumps[0]<-1)&(jumps[1]>=-1))
    same = np.ones(len(ids),dtype=bool)
    for reg in ('WT','TC','ET'):
        same &= col('O',reg+'_target')>0
        for k in ARMS:
            same &= col(k,reg+'_voxels')>0
    s['all_six_positive'] = dict(n=int(same.sum()),comparisons={})
    for a,b in [('B','O'),('AB','A'),('A','O'),('AB','O'),('B','D'),('AB','AD')]:
        s['all_six_positive']['comparisons'][a+'-'+b] = {
           f:describe((col(a,f)-col(b,f))[same],who(same),f.endswith('dice'))
           for f in ('macro_dice','macro_hd95_mm')}
    data.write_json(root/'diagnosis.json',s)


if __name__=='__main__':
    main(Path(sys.argv[1]))
