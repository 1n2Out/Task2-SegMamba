"""Evaluate pilot on cached validation labels. Run from the SegMamba root."""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib

import nibabel as nib
import numpy as np

sys.path.insert(0,str(Path('../common').resolve()))
from brats2020 import data, metrics

ROOT = Path('results/brats2020/analysis')
HERE = Path(__file__).resolve().parent
GROUPS = ('G0','G1','G2','G3')
FIELDS = [r+'_'+m for m in ('dice','hd95_mm') for r in ('WT','TC','ET','macro')]
ET = 'ET_voxels'


def read(path):
    return json.loads(path.read_text())


def table(path,key='case'):
    with path.open() as f:
        return {r[key]:r for r in csv.DictReader(f)}


def write_rows(path,rows):
    with path.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def score(arg):
    out,case,names = arg
    folder = data.DEFAULT_CACHE_DIR/case
    gt = np.load(folder/'label.npy',mmap_mode='r').transpose(1,2,0)
    meta = read(folder/'metadata.json')
    result = {}
    for name in names:
        nii = nib.load(out/name/(case+'.nii.gz'))
        assert nii.shape==gt.shape and np.allclose(nii.affine,meta['affine'])
        pred = np.asarray(nii.dataobj)
        s = metrics.evaluate_regions(pred,gt,meta['spacing_xyz_mm'])
        row = {ET:int(np.count_nonzero(pred==4)), 'target':int(np.count_nonzero(gt==4))}
        for m in ('dice','hd95_mm'):
            for reg in metrics.REGIONS:
                row[reg+'_'+m] = s[reg][m]*(100 if m=='dice' else 1)
            row['macro_'+m] = float(np.mean([row[r+'_'+m] for r in metrics.REGIONS]))
        result[name] = row
    return case,result


def archive(ids):
    base = table(ROOT/'2026-12-15-adaptive-inference/paired.csv')
    a = table(ROOT/'2026-12-04-encoder5-projection-bypass/accuracy/validation/per_patient.csv','patient_id')
    assert set(ids)==set(base)==set(a)
    db = {}
    for c in ids:
        old = base[c]
        target = int(old['ET_target'])
        assert target==int(a[c]['ET_target_voxels'])
        db[c] = {}
        for k,prefix in [('G0','orig_'),('G2','E2_'),('F10','F10_'),('R2','R2_')]:
            row = {m:float(old[prefix+m]) for m in FIELDS}
            row.update(target=target,ET_voxels=int(old[prefix+ET]))
            db[c][k] = row
        row = dict(target=target,ET_voxels=int(a[c]['ET_prediction_voxels']))
        for m in ('dice','hd95_mm'):
            for r in metrics.REGIONS:
                row[r+'_'+m] = float(a[c][r+'_'+m])*(100 if m=='dice' else 1)
            row['macro_'+m] = float(np.mean([row[r+'_'+m] for r in metrics.REGIONS]))
        db[c]['G1'] = row
    return db


def quality(db,ids,names):
    et = np.array([db[c][names[0]]['target'] for c in ids])
    positive = et>0
    group = {}
    small = np.flatnonzero(positive)
    if len(ids)==55:
        assert positive.sum()==50
        small = small[np.argsort(et[small],kind='stable')[:25]]
        low = np.argsort([db[c]['G0']['TC_dice'] for c in ids],kind='stable')[:11]
    def col(name,k):
        return np.array([db[c][name][k] for c in ids])
    for name in names:
        assert np.array_equal(col(name,'target'),et)
        vox = col(name,ET)
        z = col(name,'ET_dice')==0
        d = {m:float(col(name,m).mean()) for m in FIELDS}
        d.update(n=len(ids),positive=int(positive.sum()),fp_cases=int((vox[~positive]>0).sum()),
                 fp_voxels=int(vox[~positive].sum()),empty=int((vox[positive]==0).sum()),
                 nonempty_zero=int((positive & z & (vox>0)).sum()))
        if positive.any():
            d['positive_ET_dice'] = float(col(name,'ET_dice')[positive].mean())
        if len(ids)==55:
            for m in ('dice','hd95_mm'):
                d['small_ET_'+m] = float(col(name,'ET_'+m)[small].mean())
                d['low_TC_'+m] = float(col(name,'TC_'+m)[low].mean())
        group[name] = d
    return group


def paired(db,ids,names):
    draws = np.random.default_rng(42).integers(0,len(ids),(10000,len(ids)))
    result = {}
    for m in FIELDS:
        d = np.array([sum(mult*db[c][name][m] for mult,name in zip((1,-1,-1,1),names)) for c in ids])
        result[m] = dict(delta=float(d.mean()),ci95=np.percentile(d[draws].mean(1),[2.5,97.5]).tolist())
        if m=='macro_dice' and len(names)==2:
            result['drops'] = [c for c,x in zip(ids,d) if x < -1]
            result['gains'] = [c for c,x in zip(ids,d) if x > 1]
            result['worst'] = float(d.min())
    return result


def timing(out,meta):
    records = [read(out/'runs'/f'{c}.json') for c in meta['timed']]
    times,profiles,rows = {},{},[]
    for i,r in enumerate(records):
        assert r['order']==[[0,1,3,2],[1,2,0,3],[2,3,1,0],[3,0,2,1]][i%4]
        for name in GROUPS:
            v = r['runs'][name]
            assert v['windows']==(18 if name in GROUPS[:2] else 8)
            rows.append(dict(case=r['case'],name=name,position=r['order'].index(int(name[1]))+1,
                             seconds=v['seconds'],peak_bytes=v['allocated']))
    write_rows(out/'timing.csv',rows)
    secs = {n:np.array([r['runs'][n]['seconds'] for r in records]) for n in GROUPS}
    for n,s in secs.items():
        a = records[0]['runs'][n]
        peak = max(r['runs'][n]['allocated'] for r in records)
        times[n] = dict(n=len(s),median=float(np.median(s)),p90=float(np.percentile(s,90)),
            total=float(s.sum()), peak_gib=peak/2**30,adjusted_gib=(peak-a['idle_bytes'])/2**30,
            paired_reduction={k:float(np.median(100*(1-s/v))) for k,v in secs.items()},
            total_reduction=100*(1-float(s.sum()/secs['G0'].sum())))
        prof = read(out/f'profile-{n}.json')
        assert all(len(v)==a['windows'] for v in prof.values())
        total = sum(map(sum,prof.values()))
        profiles[n] = dict(total_ms_per_window=total/a['windows'],
            modules={k:dict(median_ms=float(np.median(v)),share=100*sum(v)/total) for k,v in prof.items()})
    return dict(timing=times, profile=profiles,
                snapshots=sorted({r[k] for r in records for k in ('before','after')}))


def main(out):
    meta = read(out/'protocol.json')
    ids, timed = meta['val'], meta['timed']
    assert ids==data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')['splits']['val']
    assert timed==ids[::7] and len(ids)==55
    db = archive(ids)
    report = timing(out,meta)
    if '--timing' in sys.argv:
        print(report['timing'],report['snapshots'])
        return
    with ProcessPoolExecutor(4) as pool:
        new = dict(pool.map(score,[(out,c,GROUPS if c in timed else ['G3']) for c in ids]))
    for c in ids:
        db[c]['G3'] = new[c]['G3']
        r = read(out/'runs'/f'{c}.json')
        assert r['case']==c and r['runs']['G3']['windows']==8
    report['fresh8'] = quality(new,timed,GROUPS)
    report['replay_max_abs'] = {name:{m:max(abs(db[c][name][m]-new[c][name][m]) for c in timed)
        for m in FIELDS+[ET]} for name in GROUPS[:3]}
    report['all55'] = quality(db,ids,GROUPS)
    report['pairs'] = {'-'.join(p[:2]) if len(p)==2 else 'interaction':paired(db,ids,p)
        for p in [('G3','G1'),('G2','G0'),('G3','G0'),('G3','G2'),('G3','G1','G2','G0')]}
    report['timed'] = timed
    report['protocol_sha'] = hashlib.sha256((out/'protocol.json').read_bytes()).hexdigest()
    write_rows(out/'paired.csv',[dict(case=c,**{k+'_'+m:db[c][k][m] for k in GROUPS
                for m in FIELDS+[ET,'target']}) for c in ids])
    data.write_json(out/'summary.json',report)
    print(report['all55'],report['replay_max_abs'])


if __name__=='__main__':
    main(Path(sys.argv[1]))
