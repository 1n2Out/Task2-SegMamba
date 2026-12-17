"""Recheck remote components, timing stability, decision rules and artifact bindings."""
import csv
from pathlib import Path
import sys
import numpy as np
import nibabel as nib
from scipy.ndimage import distance_transform_edt, generate_binary_structure, label, minimum
from design import HERE, ARMS, PAIRS
from score_projection import data, read, digest
from summarize_residual import FIELDS, export, interval

def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check_events(root,ids):
    all_rows = rows(root/'regions.csv')
    details = rows(root/'components.csv')
    assert len(all_rows)==len(ids)*12
    checked = 0
    for c in ids:
        y = np.load(data.DEFAULT_CACHE_DIR/c/'label.npy',mmap_mode='r').transpose(1,2,0)
        predictions = {k:np.asarray(nib.load(root/k/(c+'.nii.gz')).dataobj) for k in ARMS}
        mask = y>0
        for pred in predictions.values():
            mask |= pred>0
        box = tuple(slice(a.min(),a.max()+1) for a in np.nonzero(mask))
        for r,values in [('WT',[1,2,4]),('TC',[1,4]),('ET',[4])]:
            gt = np.isin(y[box],values)
            distance = distance_transform_edt(~gt) if gt.any() else None
            for k,p in predictions.items():
                pred = np.isin(p[box],values)
                one, = [x for x in all_rows if (x['case'],x['method'],x['region'])==(c,k,r)]
                assert [int(one[f]) for f in ['target','pred','tp']]==[gt.sum(),pred.sum(),np.count_nonzero(pred & gt)]
                comp,n = label(pred,generate_binary_structure(3,3))
                missing = np.setdiff1d(np.arange(1,n+1),comp[gt])
                nvox = np.bincount(comp.ravel())[missing]
                far = np.zeros_like(missing,dtype=bool)
                if distance is not None and len(missing):
                    d = minimum(distance,comp,missing)
                    far = d>20
                lines = [x for x in details if (x['case'],x['method'],x['region'])==(c,k,r)]
                assert len(lines)==len(missing)==int(one['disjoint'])
                assert [int(x['voxels']) for x in lines]==list(nvox)
                if distance is not None and len(missing):
                    np.testing.assert_allclose([float(x['min_mm']) for x in lines],d)
                assert int(one['remote_voxels'])==nvox[far].sum()
                assert int(one['remote'])==far.sum()
                checked+=len(lines)
    assert len(details)==checked
    return checked


