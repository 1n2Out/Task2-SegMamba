"""Score only completed validation volumes on CPU, independent of inference."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path('../common').resolve()))
from brats2020 import data, metrics

ARMS = 'GINDP'
REGIONS = tuple(metrics.REGIONS)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def score_case(root, case):
    folder = data.DEFAULT_CACHE_DIR / case
    metadata = read(folder / 'metadata.json')
    gt = np.load(folder / 'label.npy', mmap_mode='r').transpose(1, 2, 0)
    assert metadata['spacing_xyz_mm'] == [1.0] * 3
    masks, keys, scores = {}, {}, {}
    for k in ARMS:
        path = root / k / (case + '.nii.gz')
        nii = nib.load(path)
        assert nii.shape == gt.shape == (240,240,155) and np.allclose(nii.affine, metadata['affine'])
        pred = masks[k] = np.asarray(nii.dataobj)
        keys[k] = digest(path)
        result = metrics.evaluate_regions(pred, gt, metadata['spacing_xyz_mm'])
        # Verify all regional Dice scores independently from original 4-class confusion counts.
        matrix = np.bincount((gt.astype(np.uint8)*5 + pred).ravel(), minlength=25).reshape(5,5)
        assert matrix[3].sum() + matrix[:,3].sum() == 0
        s = scores[k] = {'target': int(matrix[4].sum())}
        for reg, idx in metrics.REGIONS.items():
            n = int(matrix[:,idx].sum())
            t = int(matrix[list(idx),:].sum())
            tp = int(matrix[np.ix_(idx,idx)].sum())
            value = 2*tp/(n+t) if n+t else 1.
            assert abs(result[reg]['dice'] - value) < 1.e-10
            s[reg+'_dice'] = 100*value
            s[reg+'_hd95_mm'] = result[reg]['hd95_mm']
            s[reg+'_voxels'] = n
            s[reg+'_target'] = t
            s[reg+'_tp'] = tp
        for field in ['dice','hd95_mm']:
            s['macro_'+field] = float(np.mean([s[r+'_'+field] for r in REGIONS]))
    # Original mutually exclusive labels. Do not add error counts from nested regions.
    changes = {}
    for alt, ref in ('PG','DG','PD','IG','NG'):
        a, b = masks[alt], masks[ref]
        changed = a != b
        changes[alt+ref] = dict(changed=int(changed.sum()),
                                corrected=int((changed & (gt == a)).sum()),
                                damaged=int((changed & (gt == b)).sum()))
    return dict(case=case, scores=scores, changes=changes, masks_sha256=keys)


def main(root, follow):
    m = read(root/'protocol.json')
    manifest = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    assert m['manifest'] == manifest['sha256'] and m['methods'] == ARMS
    assert m['cases'] == manifest['splits']['val'] and len(m['cases']) == 55
    here = Path(__file__)
    sha = {p.name: digest(p) for p in [here, Path(metrics.__file__), Path(data.__file__), root/'protocol.json']}
    for i, case in enumerate(m['cases']):
        ready = root/'runs'/(case+'.json')
        stop = time.monotonic() + (300 if follow else 0)
        while not ready.exists():
            if time.monotonic() >= stop:
                raise RuntimeError('Missing run record: '+str(ready))
            time.sleep(1)
        assert read(ready)['case'] == case
        record = score_case(root, case)
        data.write_json(root/'scores'/(case+'.json'), dict(record, sources=sha))
        print('Scored', i+1, case, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--follow', action='store_true')
    args = parser.parse_args()
    main(args.out, args.follow)
