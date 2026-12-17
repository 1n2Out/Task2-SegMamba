"""Independent HD95 check via KD trees. Exploratory Surface Dice at 2 mm."""
from pathlib import Path
import sys
from time import monotonic, sleep

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from score_residual import ARMS, data, digest, read


def points(volume):
    # Work only on the non-background box. Erosion treats outside as zero.
    coords = np.nonzero(volume)
    if not coords[0].size:
        return {key: np.empty((0,3)) for key in ('WT','TC','ET')}
    box = tuple(slice(x.min(), x.max()+1) for x in coords)
    v = volume[box]
    start = np.array([s.start for s in box])
    masks = dict(WT=v!=0, TC=(v==1)|(v==4), ET=v==4)
    return {key: np.argwhere(mask ^ binary_erosion(mask)) + start for key,mask in masks.items()}


def distances(gt, pred, shape, spacing):
    if not len(gt) or not len(pred):
        return (0., None) if len(gt)==len(pred) else (float(np.linalg.norm(shape*spacing)), 0.)
    x, y = gt*spacing, pred*spacing
    d = np.concatenate((cKDTree(x).query(y)[0],cKDTree(y).query(x)[0]))
    return float(np.percentile(d,95)), float(100*np.mean(d<=2.))


def check(root, case):
    from_folder = data.DEFAULT_CACHE_DIR / case
    vol = np.load(from_folder/'label.npy', mmap_mode='r').transpose(1,2,0)
    spacing = np.array(read(from_folder/'metadata.json')['spacing_xyz_mm'])
    truth = points(vol)
    scores = read(root/'scores'/(case+'.json'))['scores']
    sd, errors = {}, []
    for k in ARMS:
        nii = nib.load(root/k/(case+'.nii.gz'))
        pred = points(np.asarray(nii.dataobj))
        for r,t in truth.items():
            hd, sd[k+'_'+r] = distances(t,pred[r],vol.shape,spacing)
            errors.append(abs(hd-scores[k][r+'_hd95_mm']))
    assert max(errors)<1e-7, (case,errors)
    return dict(case=case, max_error=max(errors), **sd)


def main(root, follow):
    import csv
    ids = read(root/'protocol.json')['cases']
    rows = []
    for i,case in enumerate(ids):
        stop = monotonic() + (300 if follow else 0)
        while not (root/'scores'/(case+'.json')).is_file():
            if monotonic() >= stop:
                raise RuntimeError('Missing scores for '+case)
            sleep(1)
        rows.append(check(root,case))
        if i%10==0:
            print('Checked',i+1,case,flush=True)
    with (root/'surfaces.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    data.write_json(root/'surface_check.json',dict(n_hd95=len(rows)*len(ARMS)*3,
        max_error=max(x['max_error'] for x in rows), script=digest(Path(__file__)),
        surfaces_sha256=digest(root/'surfaces.csv')))


if __name__ == '__main__':
    main(Path(sys.argv[1]), '--follow' in sys.argv)
