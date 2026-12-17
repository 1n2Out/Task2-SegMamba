"""Audit image reuse across the two seed-42 validation splits, excluding all labels."""
import hashlib
import json
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

DATA = Path('../datasets')
MODS = ('t1','t1ce','t2','flair')
OUT = Path(__file__).resolve().parent


def write(name, rows):
    if rows:
        with (OUT/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    else:
        (OUT/name).write_text('')


def inspect(args):
    year,cid,images=args
    row=dict(year=year,case=cid)
    samples=[]
    for key in MODS:
        im=nib.load(DATA/f'BraTS{year}'/images[key])
        a=np.asanyarray(im.dataobj)
        assert a.shape==(240,240,155)
        assert np.allclose(im.affine,[[-1,0,0,0],[0,-1,0,239],[0,0,1,0],[0,0,0,1]])
        # Canonical float64 preserves all observed voxel values exactly.
        v=np.asarray(a,dtype='<f8',order='F').ravel(order='F')
        assert np.isfinite(v).all() and a.dtype.itemsize<=4
        row[key]=hashlib.sha256(v).hexdigest()
        row[key+'_nz']=hashlib.sha256(np.packbits(v!=0)).hexdigest()
        samples.append(a[2::4,2::4,2::4].copy().flatten().astype('float32'))
    return row,np.stack(samples)


def main():
    subjects=[]
    manifests={}
    for y,n in [(2020,55),(2021,187)]:
        manifest=json.loads((DATA/f'BraTS{y}'/'split_seed42.json').read_text())
        cases=manifest['splits']['val']
        assert manifest['seed']==42 and len(cases)==len(set(cases))==n
        manifests[y]=dict(manifest_sha256=manifest['sha256'],val_count=n)
        subjects.extend((y,cid,manifest['cases'][cid]['images']) for cid in cases)
    records=[]
    samples=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for idx,(row,sample) in enumerate(pool.map(inspect,subjects),1):
            records.append(row)
            samples.append(sample)
            if idx%10==0:
                print('Inspected',idx,flush=True)
    write('hashes.csv',records)
    arr=np.stack(samples,axis=1)
    print('All images read',flush=True)
    masks=np.any(arr!=0,axis=0).astype('float32')
    n=masks.sum(axis=1)
    dice=2*(masks[:55]@masks[55:].T)/(n[:55,None]+n[None,55:])
    corrs=[]
    for chan in arr:
        centered=chan-chan.mean(axis=1,keepdims=True)
        centered/=np.linalg.norm(centered,axis=1,keepdims=True)
        corrs.append(centered[:55] @ centered[55:].T)
    mean_r=np.mean(corrs,axis=0)
    rows=[]
    for i,a in enumerate(records[:55]):
        for j,b in enumerate(records[55:]):
            exact=[m for m in MODS if a[m]==b[m]]
            support=[m for m in MODS if a[m+'_nz']==b[m+'_nz']]
            row=dict(case2020=a['case'],case2021=b['case'],n_exact=len(exact),n_nz_exact=len(support),
                     exact_channels=','.join(exact),nz_exact_channels=','.join(support),
                     coarse_foreground_dice=float(dice[i,j]),coarse_mean_r=float(mean_r[i,j]))
            row.update({'coarse_r_'+m:float(corrs[k][i,j]) for k,m in enumerate(MODS)})
            rows.append(row)
    assert len(rows)==55*187
    rows.sort(key=lambda r:r['coarse_mean_r'],reverse=True)
    write('pairwise.csv',rows)
    exact=[r for r in rows if r['n_exact']==4]
    write('exact_matches.csv',exact)
    candidates=[r for r in rows if r['n_exact']<4]
    write('top_other_by_correlation.csv',candidates[:25])
    summary=dict(manifests=manifests,n_pairs=len(rows),exact_by_count={n:sum(r['n_exact']==n for r in rows) for n in range(5)},
                 same_nonzero_by_count={n:sum(r['n_nz_exact']==n for r in rows) for n in range(5)},
                 max_other_corr=max(r['coarse_mean_r'] for r in candidates),
                 max_other_dice=max(r['coarse_foreground_dice'] for r in candidates),
                 exact_cases=[(r['case2020'],r['case2021']) for r in exact])
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary,flush=True)


if __name__=='__main__':
    main()
