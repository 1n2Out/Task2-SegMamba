"""Score all original-space predictions and check input coverage, crop and timing."""
import csv
from itertools import product
import json
from pathlib import Path
import sys
import time

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path('../common').resolve()))
from brats2020.data import write_json
from brats2020.metrics import REGIONS, evaluate_regions
from brats2021 import data

ROOT = Path('results/brats2021/analysis')
ORIGINAL = ROOT/'2026-12-08-boundary-pilot/segmamba-baseline-val'
BASE = [r+'_'+m for m in ('dice','hd95_mm') for r in REGIONS]


def read(path):
    return json.loads(path.read_text())


def check_grid(runs, image):
    mask = ((image.view(np.uint16) & 32767) != 0).any(axis=(0,1))
    x, y = np.where(mask)
    box = [min(24,int(x.min())), max(216,int(x.max())+1),
           min(24,int(y.min())), max(216,int(y.max())+1)]
    assert runs['E2']['box'] == box
    for name, info in runs.items():
        a, b, c, d = info['box']
        assert name == 'E2' or (a,b,c,d) == (0,240,0,240)
        xs, ys = ([0,64,112], [0,64,112]) if name == 'orig' else ([a,b-128], [c,d-128])
        assert info['grid'] == list(map(list,product([0,27], xs, ys)))
    a, b, c, d = box
    return np.s_[a:b, c:d, :]


def metrics(pred, gt, spacing):
    scores = evaluate_regions(pred, gt, spacing)
    row = {r+'_'+m: scores[r][m] for m in ('dice','hd95_mm','recall','precision') for r in REGIONS}
    for m in ('dice','hd95_mm'):
        row['macro_'+m] = float(np.mean([row[r+'_'+m] for r in REGIONS]))
    for r, labels in REGIONS.items():
        row[r+'_prediction_voxels'] = int(sum(np.count_nonzero(pred==k) for k in labels))
        row[r+'_target_voxels'] = int(sum(np.count_nonzero(gt==k) for k in labels))
    return row


def score_case(out, case, original):
    folder = data.DEFAULT_CACHE_DIR/case
    meta = read(folder/'metadata.json')
    spacing = meta['spacing_xyz_mm']
    assert spacing == [1,1,1]
    record = read(out/f'{case}.json')
    assert case == record['case']
    runs = record['runs']
    roi = check_grid(runs, np.load(folder/'image.npy',mmap_mode='r'))
    gt = np.moveaxis(np.load(folder/'label.npy',mmap_mode='r'), 0, -1)
    assert np.count_nonzero(gt) == np.count_nonzero(gt[roi])
    rows = {}
    for name, path in [('orig', ORIGINAL/'predictions'), ('E1', out/'E1'), ('E2', out/'E2')]:
        nii = nib.load(path/f'{case}.nii.gz')
        assert nii.header.get_xyzt_units()[0] == 'mm'
        assert np.allclose(nii.affine, meta['affine']) and np.allclose(nii.header.get_zooms(), spacing)
        pred = np.asarray(nii.dataobj)
        assert pred.shape == gt.shape
        row = metrics(pred, gt, spacing)
        row['outside'] = int(np.count_nonzero(pred)-np.count_nonzero(pred[roi]))
        if name == 'orig':
            assert all(abs(float(original[k])-row[k]) < 1.e-10 for k in BASE)
            assert row['ET_prediction_voxels'] == int(original['ET_prediction_voxels'])
        if name == 'E2':
            assert row['outside'] == 0
        if row['outside']:
            clipped = np.zeros_like(pred)
            clipped[roi] = pred[roi]
            alt = metrics(clipped, gt, spacing)
        else:
            alt = row
        row.update({'clipped_'+key: alt[key] for key in BASE + ['macro_dice','macro_hd95_mm']})
        rows[name] = row
    return rows


if __name__ == '__main__':
    out = Path(sys.argv[1])
    ids = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')['splits']['val']
    assert len(ids) == 187 and ids == read(out/'protocol.json')['cases']
    with (ORIGINAL/'per_patient.csv').open() as f:
        base = {r['patient_id']:r for r in csv.DictReader(f)}
    assert list(base) == ids
    (out/'scores').mkdir(exist_ok=True)
    for i, case in enumerate(ids):
        deadline = time.monotonic()+240
        while not (out/f'{case}.json').exists():
            if '--wait' not in sys.argv or time.monotonic() > deadline:
                raise FileNotFoundError(case)
            time.sleep(2)
        result = score_case(out, case, base[case])
        write_json(out/'scores'/f'{case}.json',result)
        print(i+1,case,' '.join('%s %.5f'%(k,v['macro_dice']) for k,v in result.items()),flush=True)
