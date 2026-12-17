"""Targeted independent rescore of archived problem cases using original validation labels."""
from pathlib import Path
import json
from hashlib import sha256
import numpy as np
import nibabel as nib
from scipy.spatial import cKDTree


def read(path):
    return json.loads(path.read_text())


def surface(x):
    # Extract six-face boundary voxels independently of scipy's morphology functions.
    a = np.pad(x,1)
    zz = np.nonzero(a)
    inside = np.ones(len(zz[0]),dtype=bool)
    for axis in range(3):
        for step in [-1,1]:
            index = list(zz)
            index[axis] = zz[axis] + step
            inside &= a[tuple(index)]
    return np.column_stack(zz)[~inside] - 1


def rescore(x,y):
    pred = int(x.sum())
    target = int(y.sum())
    hit = int(np.count_nonzero(x & y))
    dice = 200*hit/(pred+target) if pred+target else 100.
    if min(pred,target) == 0:
        hd = float(np.linalg.norm(x.shape)) if pred+target else 0.
    else:
        p,t = surface(x),surface(y)
        distances = np.sort(np.r_[cKDTree(p).query(t)[0],cKDTree(t).query(p)[0]])
        hd = float(np.interp(0.95*(len(distances)-1),np.arange(len(distances)),distances))
    return dict(voxels=pred,target=target,tp=hit,dice=dice,hd95_mm=hd)


def regional(x,region):
    if region == 'WT':
        return x>0
    if region == 'TC':
        return (x==4)|(x==1)
    return x==4


def run(year, IDs, phases):
    data = Path(f'../datasets/BraTS{year}')
    manifest = read(data/'split_seed42.json')
    out = {}
    for suffix in IDs:
        patient, = [key for key in manifest['splits']['val'] if key.endswith('_'+suffix)]
        gt = nib.load(data/manifest['cases'][patient]['label'])
        assert gt.shape==(240,240,155) and tuple(gt.header.get_zooms()) == (1.,1.,1.)
        y = np.asarray(gt.dataobj)
        for phase in phases:
            folder = Path(f'results/brats{year}/analysis/2026-12-16-stage0-{phase}')
            scores = read(folder/'scores'/(patient+'.json'))['scores']
            for arm,expected in scores.items():
                nii = nib.load(folder/arm/(patient+'.nii.gz'))
                assert np.array_equal(nii.affine,gt.affine) and nii.shape==gt.shape
                x = np.asarray(nii.dataobj)
                q = {}
                for region in ['WT','TC','ET']:
                    actual = rescore(regional(x,region),regional(y,region))
                    for k,value in actual.items():
                        assert abs(expected[region+'_'+k] - value)<1e-8
                    q[region] = actual
                out[f'{patient}/{phase}/{arm}'] = q
    return out


if __name__=='__main__':
    results = run(2020,['086','281','298','361'],['transfer'])
    results.update(run(2021,['00518','01428','01435','01551'],['transfer','light']))
    print(json.dumps(dict(script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                          predictions=len(results),region_checks=3*len(results),details=results),indent=2))
