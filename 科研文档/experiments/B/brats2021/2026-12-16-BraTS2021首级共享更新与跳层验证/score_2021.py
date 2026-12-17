"""CPU-only BraTS2021 validation. Run from the SegMamba root with an output path."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import monotonic, sleep

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path('../common').resolve()))
from brats2020 import data as shared_data, metrics
from brats2021 import data

HERE = Path(__file__).resolve().parent
HISTORY = Path('results/brats2021/analysis/2026-12-08-boundary-pilot/segmamba-baseline-val')
WEIGHT = '56c3866c00d97f768d815fabbb9c87e82c5ab6088545dde0790ee865910a3882'
ARMS = ['G', 'P4', 'D4', 'I']
PAIRS = [('P4','G'), ('P4','D4'), ('P4','I'), ('D4','G'), ('I','G'), ('D4','I')]
REGIONS = tuple(metrics.REGIONS)
SHAPE = (240, 240, 155)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as src:
        for buf in iter(lambda: src.read(1048576), b''):
            sha.update(buf)
    return sha.hexdigest()


def wait_for(path, timeout):
    stop = monotonic() + timeout
    while not path.is_file():
        if monotonic() >= stop:
            raise RuntimeError('Missing record: ' + str(path))
        sleep(1)


def volume(path, info):
    nii = nib.load(path)
    assert nii.shape == SHAPE == tuple(info['shape_xyz']), path
    assert nii.header.get_xyzt_units()[0] == info['spatial_unit'] == 'mm', path
    assert np.allclose(nii.header.get_zooms(), info['spacing_xyz_mm']), path
    assert np.allclose(nii.affine, info['affine'], rtol=0, atol=1.e-4), path
    x = np.asarray(nii.dataobj)
    assert np.isin(x, data.RAW_LABELS).all(), path
    return x.astype(np.uint8, copy=False)


def surfaces(x, spacing):
    # Crop to the nonzero box of each volume independently. Reapply global XYZ offsets.
    nonzero = np.nonzero(x)
    if not nonzero[0].size:
        return {r: np.empty((0, 3)) for r in REGIONS}
    box = tuple(slice(i.min(), i.max()+1) for i in nonzero)
    start = np.asarray([i.start for i in box])
    t = x[box]
    masks = dict(WT=t>0, TC=(t==1)|(t==4), ET=t==4)
    return {r: (np.argwhere(m ^ binary_erosion(m)) + start)*spacing for r,m in masks.items()}


def boundary(gt, pred, spacing):
    if len(gt)==0 and len(pred)==0:
        return 0., None
    if len(gt)==0 or len(pred)==0:
        return float(np.linalg.norm(spacing*np.array(SHAPE))), 0.
    d = np.concatenate((cKDTree(gt).query(pred)[0], cKDTree(pred).query(gt)[0]))
    return float(np.percentile(d,95)), float(100*np.mean(d<=2.))


def score_mask(pred, gt, spacing, gt_points):
    official = metrics.evaluate_regions(pred, gt, spacing)
    points = surfaces(pred, spacing)
    counts = np.bincount((5*gt+pred).ravel(), minlength=25).reshape(5,5)
    assert counts[3,:].sum() + counts[:,3].sum() == 0
    scores = dict(target=int(counts[4].sum()))
    sd = {}
    max_error = 0.
    for r,idx in metrics.REGIONS.items():
        n = int(counts[:,idx].sum())
        t = int(counts[list(idx),:].sum())
        tp = int(counts[np.ix_(idx,idx)].sum())
        dice = 2*tp/(t+n) if t+n else 1.
        assert abs(official[r]['dice']-dice) < 1.e-10
        hd,sd[r] = boundary(gt_points[r], points[r], spacing)
        error = abs(official[r]['hd95_mm']-hd)
        assert error < 1.e-7, (r,hd,official[r])
        max_error = max(max_error,error)
        scores[r+'_dice'] = 100*dice
        scores[r+'_hd95_mm'] = official[r]['hd95_mm']
        scores[r+'_voxels'],scores[r+'_target'],scores[r+'_tp'] = n,t,tp
    for f in ('dice','hd95_mm'):
        scores['macro_'+f] = float(np.mean([scores[r+'_'+f] for r in REGIONS]))
    return scores,sd,max_error


def changes(a,b,y):
    # a is the candidate. Errors that stay incorrect but change class form a third group.
    different = a!=b
    actual = y[different]
    a_ok,b_ok = a[different]==actual, b[different]==actual
    correct,damage,other = int(a_ok.sum()),int(b_ok.sum()),int((~a_ok & ~b_ok).sum())
    assert correct+damage+other == actual.size
    return dict(changed=actual.size, corrected=correct, damaged=damage, both_wrong=other)


def score_case(root, case, record, old):
    folder = data.DEFAULT_CACHE_DIR/case
    info = shared_data.check_cache(data.DEFAULT_CACHE_DIR, record, data.DEFAULT_DATA_ROOT)
    spacing = np.asarray(info['spacing_xyz_mm'])
    assert info['case_id']==case and np.array_equal(spacing,[1.,1.,1.])
    path = data.DEFAULT_DATA_ROOT/record['label']
    raw = volume(path,info)
    gt = np.load(folder/'label.npy',mmap_mode='r').transpose(1,2,0)
    assert np.array_equal(raw,gt), case
    count = np.bincount(raw.ravel(),minlength=5)
    assert {str(i):int(n) for i,n in enumerate(count) if n} == info['label_voxel_counts']
    gt_points = surfaces(gt,spacing)
    keys, masks, scores, surf = {}, {}, {}, {}
    max_error = 0.
    for arm in ARMS:
        source = root/arm/(case+'.nii.gz')
        masks[arm] = volume(source,info)
        keys[arm] = digest(source)
        scores[arm],sd,error = score_mask(masks[arm],gt,spacing,gt_points)
        max_error = max(max_error,error)
        surf.update({arm+'_'+r:v for r,v in sd.items()})
    pairs = {a+'-'+b:changes(masks[a],masks[b],raw) for a,b in PAIRS}
    # Historical G has the same weights but different fusion. It never replaces a trial mask.
    refpath = HISTORY/'predictions'/(case+'.nii.gz')
    ref = volume(refpath,info)
    ref_score,_,_ = score_mask(ref,gt,spacing,gt_points)
    for r in REGIONS:
        for f,factor in [('dice',100),('hd95_mm',1)]:
            key = r+'_'+f
            assert abs(ref_score[key]-factor*float(old[key])) < 1.e-8, (case,key)
    assert ref_score['target']==int(old['ET_target_voxels'])
    assert ref_score['ET_voxels']==int(old['ET_prediction_voxels'])
    comparison = changes(masks['G'],ref,raw)
    comparison.update(sha256=digest(refpath),
                      shared_with_P4=int(((masks['G']!=ref)&(masks['P4']==ref)).sum()),
                      delta={f:scores['G'][f]-v for f,v in ref_score.items() if f.endswith(('_dice','_hd95_mm'))})
    return dict(case=case,scores=scores,changes=pairs,surfaces=surf,max_hd95_error=max_error,
                masks_sha256=keys,gt_sha256=digest(folder/'label.npy'),raw_gt_sha256=digest(path),
                cache_image_sha256=digest(folder/'image.npy'),history=comparison)


def validate(root):
    m = read(root/'protocol.json')
    manifest = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    assert m['manifest']==manifest['sha256'] and m['methods']==ARMS
    ids = m['cases']
    assert ids==manifest['splits']['val'] and len(ids)==len(set(ids))==187
    h = read(HISTORY/'summary.json')
    assert h['split']=='val' and h['manifest_sha256']==m['manifest'] and h['n_patients']==len(ids)
    assert h['checkpoint']['sha256']==m['original']['sha256']==WEIGHT
    assert h['checkpoint']['epoch']==m['original']['epoch']==100
    assert h['efficiency']['protocol']['output_device']=='cpu'
    with (HISTORY/'per_patient.csv').open() as f:
        history = {r['patient_id']:r for r in csv.DictReader(f)}
    assert list(history)==ids
    sha = {p.name:digest(p) for p in [Path(__file__),Path(data.__file__),Path(metrics.__file__),root/'protocol.json']}
    sha.update({'shared_data.py':digest(Path(shared_data.__file__)),
                'history_summary.json':digest(HISTORY/'summary.json'),
                'history_per_patient.csv':digest(HISTORY/'per_patient.csv')})
    return ids,manifest,history,sha


def main(root,follow,resume):
    if not __debug__:
        raise RuntimeError('Run without -O to keep the audit assertions enabled.')
    wait_for(root/'protocol.json',1800 if follow else 0)
    ids,manifest,history,sha = validate(root)
    print('Validated manifest, weights and historical G',len(ids),flush=True)
    for i,c in enumerate(ids,1):
        ready = root/'runs'/(c+'.json')
        wait_for(ready,480 if follow else 0)
        assert read(ready)['case']==c
        dest = root/'scores'/(c+'.json')
        if resume and dest.exists():
            saved = read(dest)
            assert saved['case']==c and saved['sources']==sha
            assert all(digest(root/k/(c+'.nii.gz'))==saved['masks_sha256'][k] for k in ARMS)
            continue
        result = score_case(root,c,manifest['cases'][c],history[c])
        data.write_json(dest,dict(result,sources=sha))
        print('Scored',i,c,'max_hd95_error',result['max_hd95_error'],
              'old_G_diff',result['history']['changed'],flush=True)
    print('Completed',len(ids),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--follow',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    main(args.root,args.follow,args.resume)
