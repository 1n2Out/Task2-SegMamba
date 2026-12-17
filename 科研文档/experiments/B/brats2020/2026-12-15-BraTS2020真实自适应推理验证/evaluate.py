"""Score measured arms, using prior metrics only after exact mask equality checks."""
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path('../common').resolve()))
from brats2020 import data, metrics

HERE = Path(__file__).resolve().parent
OLD = Path('results/brats2020/analysis/2026-12-15-entropy-transfer')
METHODS = ('orig','E2','F10','R2')
KEYS = [r+'_'+m for m in ('dice','hd95_mm') for r in ('macro','WT','TC','ET')]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score_one(args):
    out, row, i, config = args
    case = row['case']
    a = read(out/'runs'/f'{case}.json')
    assert a['case'] == case and a['verified']
    assert a['order'] == [METHODS[j] for j in config['orders'][i%4]]
    runs = a['runs']
    flag = runs['R2']['trigger']
    risk = runs['R2']['risk']
    assert flag == (risk >= config['threshold']) == bool(int(row['trigger']))
    assert abs(risk-float(row['R2'])) < 1e-7
    assert runs['R2']['grid'] == runs['E2']['grid'] + (runs['orig']['grid'] if flag else [])
    x,u,y,v = runs['E2']['box']
    corners = [[z,b,c] for z in (0,27) for b in (x,u-128) for c in (y,v-128)]
    assert runs['E2']['grid'] == corners
    assert runs['F10']['grid'] == corners + [[z,(x+u-128)//2,(y+v-128)//2] for z in (0,27)]
    assert runs['orig']['grid'] == [[z,b,c] for z in (0,27) for b in (0,64,112) for c in (0,64,112)]
    others = set()
    for snapshot in (a['before'],a['after']):
        for line in snapshot.splitlines():
            pid = line.split(',')[0].strip()
            if pid != str(a['pid']):
                others.add(pid)
    result = dict(case=case, order=' '.join(a['order']), other_pids=' '.join(sorted(others)),
                  risk=risk, trigger=int(flag), ET_target=int(row['ET_target']))
    label = np.load(data.DEFAULT_CACHE_DIR/case/'label.npy',mmap_mode='r').transpose(1,2,0)
    meta = read(data.DEFAULT_CACHE_DIR/case/'metadata.json')
    obj = nib.load(out/'F10'/f'{case}.nii.gz')
    assert obj.shape == label.shape and np.allclose(obj.affine,meta['affine'])
    f10 = np.asarray(obj.dataobj)
    assert np.count_nonzero(label==4) == result['ET_target']
    scores = metrics.evaluate_regions(f10,label,meta['spacing_xyz_mm'])
    for name, expected in zip(METHODS,[18,8,10,26 if flag else 8]):
        r = runs[name]
        assert r['windows'] == len(r['grid']) == expected and r['seconds'] > 0
        for k in ('windows','seconds','allocated','reserved'):
            result[name+'_'+k] = r[k]
        if name != 'F10':
            source = ('orig' if flag else 'E2') if name == 'R2' else name
            for k in KEYS:
                result[name+'_'+k] = float(row[source+'_'+k])
            result[name+'_ET_voxels'] = int(row[source+'_ET_voxels'])
        else:
            result['F10_ET_voxels'] = int((f10==4).sum())
            for m in ('dice','hd95_mm'):
                parts = []
                for k in ('WT','TC','ET'):
                    value = scores[k][m]*(100 if m=='dice' else 1)
                    result['F10_'+k+'_'+m] = value
                    parts.append(value)
                result['F10_macro_'+m] = float(np.mean(parts))
    return result


def summary(rows, overlap):
    def col(k):
        return np.asarray([r[k] for r in rows])
    ids = col('case')
    n = len(ids)
    positive = col('ET_target')>0
    ix = np.flatnonzero(positive)
    small = ix[np.argsort(col('ET_target')[ix],kind='stable')[:25]]
    low = np.argsort(col('orig_TC_dice'),kind='stable')[:11]
    flag = col('trigger')>0
    assert positive.sum() == 50 and flag.sum() == 7
    draws = np.random.default_rng(42).integers(0,n,(10000,n))

    def timing(name, keep):
        sec = col(name+'_seconds')[keep]
        base = col('orig_seconds')[keep]
        return dict(n=len(sec), median=float(np.median(sec)), p90=float(np.percentile(sec,90)),
                    mean=float(sec.mean()), total=float(sec.sum()), max=float(sec.max()),
                    median_paired_reduction=float(np.median(100*(1-sec/base))),
                    total_reduction=float(100*(1-sec.sum()/base.sum())),
                    faster=int((sec<base).sum()),
                    peak_allocated_gib=float(col(name+'_allocated')[keep].max()/2**30),
                    peak_reserved_gib=float(col(name+'_reserved')[keep].max()/2**30),
                    windows=int(col(name+'_windows')[keep].sum()),
                    mean_windows=float(col(name+'_windows')[keep].mean()))

    def quality(name, keep):
        def v(key):
            return col(name+'_'+key)
        fp = keep & ~positive & (v('ET_voxels')>0)
        pos = keep & positive
        diff = v('macro_dice')-col('orig_macro_dice')
        return dict(n=int(keep.sum()), levels={k:float(v(k)[keep].mean()) for k in KEYS},
                    et_fp_ids=ids[fp].tolist(), et_fp_voxels=int(v('ET_voxels')[fp].sum()),
                    et_blank=int((pos & (v('ET_voxels')==0)).sum()),
                    et_zero_nonempty=int((pos & (v('ET_voxels')>0) & (v('ET_dice')==0)).sum()),
                    et_positive_dice=float(v('ET_dice')[pos].mean()), et_positive_n=int(pos.sum()),
                    losses_gt1=ids[keep & (diff < -1)].tolist(),
                    gains_gt1=ids[keep & (diff > 1)].tolist(), worst_delta=float(diff[keep].min()))

    def paired(name, ref):
        def interval(pt, samples):
            return dict(point=float(pt), ci95=np.percentile(samples,[2.5,97.5]).tolist())
        result = {}
        for k in KEYS:
            diff = col(name+'_'+k)-col(ref+'_'+k)
            result[k] = interval(diff.mean(),diff[draws].mean(axis=1))
        sa, sb = col(name+'_seconds'), col(ref+'_seconds')
        pct = 100*(1-sa/sb)
        result['median_paired_reduction'] = interval(np.median(pct), np.median(pct[draws],axis=1))
        result['p90_diff_s'] = interval(np.percentile(sa,90)-np.percentile(sb,90),
                np.percentile(sa[draws],90,axis=1)-np.percentile(sb[draws],90,axis=1))
        result['total_reduction'] = interval(100*(1-sa.sum()/sb.sum()),
                100*(1-sa[draws].sum(axis=1)/sb[draws].sum(axis=1)))
        delta = col(name+'_macro_dice')-col(ref+'_macro_dice')
        result.update(improved=int((delta>0).sum()), worse=int((delta<0).sum()),
                      tied=int((delta==0).sum()), faster=int((sa<sb).sum()))
        return result

    all_cases = np.ones(n,dtype=bool)
    fresh = ~np.isin(ids,list(overlap))
    assert int(fresh.sum()) == 48
    s = dict(n=n, units='seconds, GiB, Dice %, differences pp, HD95 mm, reductions %',
             bootstrap='paired patients, 10000 draws, seed 42', triggered=ids[flag].tolist(),
             overlap=ids[~fresh].tolist(), small_et=ids[small].tolist(), low_tc=ids[low].tolist(),
             concurrent=ids[col('other_pids')!=''].tolist(), methods={}, paired={})
    for name in METHODS:
        group = dict(timing=timing(name,all_cases),quality=quality(name,all_cases),
                     triggered=timing(name,flag),not_triggered=timing(name,~flag),
                     nonoverlap=quality(name,fresh), nonoverlap_timing=timing(name,fresh))
        for key, region, which in [('small_et','ET',small),('low_tc','TC',low)]:
            group[key] = {m:float(col(name+'_'+region+'_'+m)[which].mean()) for m in ('dice','hd95_mm')}
        s['methods'][name] = group
    for a,b in [('E2','orig'),('F10','orig'),('R2','orig'),('R2','F10'),('R2','E2'),('F10','E2')]:
        s['paired'][a+'-'+b] = paired(a,b)
    for name in METHODS[1:]:
        g = s['methods'][name]
        base = s['methods']['orig']
        q,orig = g['quality'],base['quality']
        delta = s['paired'][name+'-orig']
        g['criteria'] = dict(median=g['timing']['median_paired_reduction']>=25,
                p90=g['timing']['p90']<=base['timing']['p90'],
                dice=delta['macro_dice']['point']>=-.5,hd95=delta['macro_hd95_mm']['point']<=0,
                fp=len(q['et_fp_ids'])<=len(orig['et_fp_ids']),blank=q['et_blank']<=orig['et_blank'],
                zero=q['et_zero_nonempty']<=orig['et_zero_nonempty'])
    return s


def main(out):
    protocol = read(out/'protocol.json')
    assert sha(HERE/'registration.txt') == protocol['registered']
    assert sha(HERE/'benchmark.py') == protocol['source']
    assert sha(OLD/'protocol.json') == protocol['previous']
    ids = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')['splits']['val']
    with (OLD/'paired.csv').open() as f:
        previous = list(csv.DictReader(f))
    assert [r['case'] for r in previous] == ids == protocol['cases']
    assert len(ids) == len(set(ids)) == 55
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(score_one,[(out,r,i,protocol) for i,r in enumerate(previous)]))
    with (out/'paired.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    reference = read(OLD/'summary.json')
    results = summary(rows, reference['overlap_ids'])
    for name,prior in [('orig',reference['original']),('E2',reference['E2']),
                       ('R2',reference['main']['full']['R2'])]:
        for k in KEYS:
            assert abs(results['methods'][name]['quality']['levels'][k]-prior['levels'][k])<1e-10
    data.write_json(out/'summary.json',results)
    print('Scored',len(rows),'case pairs. Other GPU processes observed:',results['concurrent'])


if __name__=='__main__':
    main(Path(sys.argv[1]))
