"""CPU validation. Independently cross-check overlap and surface metrics."""
import sys,json
from pathlib import Path
import time

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
from design import BASE, PRIOR
PREV = BASE / 'brats2020' / '2026-12-16-BraTS2020首级序列压缩与残差验证'
sys.path.insert(0,str(PREV))
sys.path.insert(0,str(Path("../common").resolve()))
from brats2021 import data as d21
from brats2020 import data as d20
# Each process is launched with its protocol directory as first argument.
year=json.loads((Path(sys.argv[1])/'protocol.json').read_text())['year']
data={2020:d20,2021:d21}[year]
from score_residual import metrics, read, digest, REGIONS
from check_surfaces import points, distances

from design import ARMS, PAIRS


def score_case(root, case):
    folder = data.DEFAULT_CACHE_DIR / case
    metadata = read(folder/'metadata.json')
    gt = np.load(folder/'label.npy', mmap_mode='r').transpose(1,2,0)
    spacing = np.array(metadata['spacing_xyz_mm'])
    assert (spacing==1).all()
    truth = points(gt)
    masks, keys, scores, surfaces = {}, {}, {}, {}
    max_diff = 0.
    for k in ARMS:
        path = root/k/(case+'.nii.gz')
        nii = nib.load(path)
        assert nii.shape == gt.shape == (240,240,155) and np.allclose(nii.affine,metadata['affine'])
        pred = masks[k] = np.asarray(nii.dataobj)
        keys[k] = digest(path)
        result = metrics.evaluate_regions(pred,gt,spacing)
        pts = points(pred)
        counts = np.bincount((gt.astype(np.uint8)*5+pred).ravel(),minlength=25).reshape(5,5)
        assert counts[3].sum()+counts[:,3].sum()==0
        s = scores[k] = {'target':int(counts[4].sum())}
        for r,idx in metrics.REGIONS.items():
            n = int(counts[:,idx].sum())
            t = int(counts[list(idx),:].sum())
            tp = int(counts[np.ix_(idx,idx)].sum())
            dice = 2*tp/(n+t) if n+t else 1.
            assert abs(result[r]['dice']-dice)<1.e-10
            hd, surfaces[k+'_'+r] = distances(truth[r],pts[r],gt.shape,spacing)
            max_diff = max(max_diff,abs(hd-result[r]['hd95_mm']))
            assert max_diff<1.e-7, (case,k,r)
            s[r+'_dice'] = 100*dice
            s[r+'_hd95_mm'] = result[r]['hd95_mm']
            s[r+'_voxels'], s[r+'_target'], s[r+'_tp'] = n,t,tp
        for f in ('dice','hd95_mm'):
            s['macro_'+f] = float(np.mean([s[r+'_'+f] for r in REGIONS]))
    # Four mutually exclusive classes. Count wrong-to-wrong changes separately.
    changes = {}
    for alt,ref in PAIRS:
        a,b = masks[alt],masks[ref]
        diff = a!=b
        total = int(diff.sum())
        good = int((diff & (gt==a)).sum())
        bad = int((diff & (gt==b)).sum())
        changes[alt+'-'+ref] = dict(changed=total, corrected=good, damaged=bad, both_wrong=total-good-bad)
    return dict(case=case,scores=scores,changes=changes,surfaces=surfaces,
                max_hd95_error=max_diff,masks_sha256=keys,
                gt_sha256=digest(folder/'label.npy'))


def main(root,follow):
    m = read(root/'protocol.json')
    manifest = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    assert m['manifest']==manifest['sha256'] and m['methods']==ARMS
    assert m['cases']==manifest['splits']['val'] and len(m['cases']) in (55,187)
    paths = [Path(__file__), HERE/'design.py', PREV/'score_residual.py', PREV/'check_surfaces.py',
             Path(metrics.__file__),Path(data.__file__),root/'protocol.json']
    sha = {p.name:digest(p) for p in paths}
    for i,case in enumerate(m['cases']):
        ready = root/'runs'/(case+'.json')
        stop = time.monotonic() + (240 if follow else 0)
        while not ready.exists():
            if time.monotonic()>=stop:
                raise RuntimeError('Missing run record: '+str(ready))
            time.sleep(1)
        assert read(ready)['case']==case
        assert not (root/'scores'/(case+'.json')).exists()
        record = score_case(root,case)
        data.write_json(root/'scores'/(case+'.json'),dict(record,sources=sha))
        print('Scored',i+1,case,flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]),'--follow' in sys.argv)
