"""Recheck remote components, timing stability, old scores and artifact bindings."""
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
    assert len(all_rows)==660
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
    assert len(ids)==55 and ids==data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')['splits']['val']
    audit = read(root/'audit.json')
    for name,sha in audit['artifacts'].items():
        assert digest(root/name)==sha
    assert audit['script']==digest(HERE/'audit.py')
    assert audit['criteria']==s['criteria']
    assert digest(HERE/'diagnostics.py')==read(root/'risk.json')['sha256']
    checked = check_events(root,ids)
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
    old = rows(OLD/'paired.csv')
    table = rows(root/'paired.csv')
    early = OLD.parent/'2026-12-04-original-encoder5-bypass/statistics/paired_patients.csv'
    comparisons = []
    for i,(x,h,cpu) in enumerate(zip(table,old,rows(early))):
        c = x['case']
        assert ids[i]==c==h['case']==cpu['patient_id']
        r = dict(case=c)
        for k in ['O','P4']:
            r[k+'_cross_device_voxels'] = read(root/'runs'/(c+'.json'))['replay'][k]
        for f in FIELDS:
            for a,b in [('O','O'),('P4','B'),('EP4','AB')]:
                r[a+'_vs_prior_'+b+'_'+f]=float(x[a+'_'+f])-float(h[b+'_'+f])
            for a,b in [('O','original'),('E','deep_only')]:
                k=f.replace('macro','mean')
                r[a+'_vs_prior_cpu_'+f]=float(x[a+'_'+f])-float(cpu[b+'_'+k])*(100 if k.endswith('dice') else 1)
        comparisons.append(r)
    assert len(comparisons)==55
    assert not (root/'history.csv').exists()
    export(root/'history.csv',comparisons)
    timing = rows(root/'timing.csv')
    positions = {}
    for k in ARMS:
        positions[k] = [sum(x['method']==k and x['round']=='1' and int(x['position'])==j for x in timing)
                        for j in range(1,5)]
        assert sorted(positions[k])==[13,14,14,14]
    diffs = rows(root/'deltas.csv')
    by_order = {}
    for a,b in PAIRS:
        key = a+'-'+b
        savings = np.array([float(x[key+'_percent_saved']) for x in diffs])
        by_order[key] = dict(above20=int((savings>=20).sum()),
           by_rotation_median=[float(np.median(savings[j::4])) for j in range(4)],
           loo_range=[float(f([np.median(np.delete(savings,j)) for j in range(55)])) for f in (min,max)])
    old_diff = {}
    for col in list(comparisons[0])[1:]:
        v = np.array([r[col] for r in comparisons])
        old_diff[col]=dict(mean=float(np.mean(v)),median=float(np.median(v)),ci95=interval(v),
                           max_abs=float(np.max(abs(v))),total=float(v.sum()))
    report = dict(script=digest(Path(__file__)),pmon=digest(monitor),n_monitor_samples=len(samples),
                  monitor_s=max(samples),other_compute_contexts_mib={k:sorted(v) for k,v in foreign.items()},
                  n_disjoint_checked=checked,positions=positions,stability=by_order,
                  historical_sources={str(p):digest(p) for p in (early,OLD/'paired.csv')},history=old_diff)
    assert not (root/'verified.json').exists()
    data.write_json(root/'verified.json',report)
    print('Verified',checked,'disjoint components,',len(samples),'GPU samples.')
    print(by_order)
    print({k:v for k,v in old_diff.items() if 'macro' in k or 'voxels' in k})


if __name__=='__main__':
    verify(Path(sys.argv[1]))
