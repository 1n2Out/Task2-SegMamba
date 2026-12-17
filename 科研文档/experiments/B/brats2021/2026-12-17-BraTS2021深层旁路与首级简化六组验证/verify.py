"""Recheck remote components, timing stability, decision rules and artifact bindings."""
import csv
from pathlib import Path
import sys
import numpy as np
import nibabel as nib
from scipy.ndimage import distance_transform_edt, generate_binary_structure, label, minimum
from design import HERE, ARMS, PAIRS, OLD
from score_projection import data, read, digest
from summarize_residual import FIELDS, export, interval

def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check_events(root,ids):
    all_rows = rows(root/'regions.csv')
    details = rows(root/'components.csv')
    assert len(all_rows)==3366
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


def verify(root):
    meta = read(root/'protocol.json')
    s = read(root/'summary.json')
    ids = meta['cases']
    assert len(ids)==187 and ids==data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')['splits']['val']
    audit = read(root/'audit.json')
    for name,sha in audit['artifacts'].items():
        assert digest(root/name)==sha
    assert audit['script']==digest(HERE/'audit.py')
    assert audit['criteria']==s['criteria']
    assert digest(HERE/'diagnostics.py')==read(root/'risk.json')['sha256']
    if (root/'components_check.json').exists():
        detail=read(root/'components_check.json')
        assert detail['code']==digest(Path(__file__))
        for f,sha in detail['inputs'].items():
            assert digest(root/f)==sha
        checked=detail['n']
    else:
        checked=check_events(root,ids)
    monitor = Path(str(root)+'.pmon.log')
    samples = set()
    foreign = {}
    ctx = {int(r.split(',')[0]) for r in meta['initial'].splitlines()}
    for line in monitor.read_text().splitlines():
        x = line.split()
        if x[1]=='#':
            continue
        samples.add(float(x[0]))
        if x[3]=='G' or x[2]=='-' or int(x[2])==meta['pid']:
            continue
        assert int(x[2]) in ctx and all(v in ('-','0') for v in x[4:6])
        foreign.setdefault(x[2],set()).add(x[10])
    decisions = {}
    changes = rows(root/'changes.csv')
    table = rows(root/'paired.csv')
    timing = rows(root/'timing.csv')
    for k in ARMS:
        positions = [sum(x['method']==k and x['round']=='1' and int(x['position'])==j for x in timing)
                     for j in range(1,7)]
        assert sorted(positions)==[31,31,31,31,31,32]
    for reference,shared,skip in [('O','P4','I'),('E','EP4','EI')]:
        shared_key,skip_key = shared+'-'+reference,skip+'-'+reference
        shared_ok,skip_ok = [audit['criteria'][k]['passed'] for k in (shared_key,skip_key)]
        fail = [f for f,passed in audit['criteria'][skip_key]['gates'].items()
                if not passed and f not in ['peak','total','speed','p90']]
        gains = []
        for case in ids:
            first = {x['method']:float(x['seconds']) for x in timing
                     if x['round']=='1' and x['case']==case}
            gains.append(100*(first[shared]-first[skip])/first[shared])
        faster = np.median(gains)>0
        pick = 'undetermined'
        if skip_ok and (faster or not shared_ok):
            pick = skip
        if not skip_ok and shared_ok and fail:
            pick = shared
        if not skip_ok and not shared_ok:
            pick = reference
        def benefit(metric,sign):
            vals = np.array([sign*(float(row[shared+'_macro_'+metric])-float(row[skip+'_macro_'+metric]))
                             for row in table])
            boot = np.random.default_rng(42).choice(vals,(10000,len(vals)))
            low = np.quantile(boot.mean(axis=1),.025)
            clean = np.array([int(row['overlap'])==0 for row in table])
            assert sum(clean)==180
            return vals.mean()>=0,vals[clean].mean()>0 and low>0 and min(np.delete(vals,j).mean() for j in range(len(ids)))>=0
        d,db = benefit('dice',1)
        h,hb = benefit('hd95_mm',-1)
        def et_events(a):
            y = np.array([int(row[a+'_ET_target']) for row in table])
            p = np.array([int(row[a+'_ET_voxels']) for row in table])
            tp = np.array([int(row[a+'_ET_tp']) for row in table])
            return np.array([sum((y>0)&(p==0)),sum((y>0)&(p>0)&(tp==0)),sum((y==0)&(p>0))])
        acc = bool(((db and h) or (hb and d)) and all(et_events(shared)<=et_events(skip)))
        counts = np.array([int(x[skip_key+'_changed'])-int(x[shared_key+'_changed']) for x in changes])
        ci = np.quantile(np.median(np.random.default_rng(42).choice(counts,(10000,len(ids))),axis=1),[.025,.975])
        check = s['selection'][reference]
        assert (pick,acc,pick==shared,ci[0]>0)==tuple(check[f] for f in
                    ('preference','accuracy_advantage','required','fewer_changes'))
        assert np.isclose(np.median(gains),check['direct_saving'])
        assert np.median(counts)==check['saved_changes']['median']
        assert list(ci)==check['saved_changes']['ci95']
        for pair,fields in check['counts'].items():
            for f,v in fields.items():
                assert sum(int(r[pair+'_'+f]) for r in changes)==v
        decisions[reference] = dict(chosen=pick,accuracy=acc,less_drift=bool(ci[0]>0),
                        reduction_median=float(np.median(counts)),ci95=ci.tolist(),faster=int(sum(v>0 for v in gains)))
    report = dict(script=digest(Path(__file__)),pmon=digest(monitor),n_monitor_samples=len(samples),
                  monitor_s=max(samples),other_compute_contexts_mib={k:sorted(v) for k,v in foreign.items()},
                  n_disjoint_checked=checked,decisions=decisions)
    assert not (root/'verified.json').exists()
    data.write_json(root/'verified.json',report)
    print(report)


if __name__=='__main__':
    root=Path(sys.argv[1])
    if '--components' in sys.argv:
        ids=read(root/'protocol.json')['cases']
        n=check_events(root,ids)
        assert not (root/'components_check.json').exists()
        data.write_json(root/'components_check.json',dict(n=n,code=digest(Path(__file__)),
              inputs={f:digest(root/f) for f in ['regions.csv','components.csv','risk.json']}))
        print('Verified',n)
    else:
        verify(root)
