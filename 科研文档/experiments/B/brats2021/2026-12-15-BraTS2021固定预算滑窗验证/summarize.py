"""Paired fixed-split report, including the same 24 timed patients for each arm."""
import csv
from pathlib import Path
import sys

import numpy as np
from score import BASE, ROOT, REGIONS, data, read, write_json
from brats2020.compare import paired_interval


def event_stats(rows, region):
    neg = [c for c,r in rows.items() if not r[region+'_target_voxels']]
    empty, no_hits = [], []
    fp = {}
    for c, r in rows.items():
        n = r[region+'_prediction_voxels']
        if c in neg:
            if n:
                fp[c] = n
        elif not n:
            empty.append(c)
        elif not r[region+'_dice']:
            no_hits.append(c)
    return dict(neg=len(neg), pos=len(rows)-len(neg), fp=fp, fp_total=sum(fp.values()),
                empty=empty, nonempty_zero=no_hits)


def column(rows, ids, key):
    return np.array([rows[c][key] for c in ids])*(1 if 'hd95' in key else 100)


def compare(a, b, ids, keys):
    return {k: paired_interval((column(b,ids,k)-column(a,ids,k)).tolist(),10000,42) for k in keys}


def report(out):
    ids = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')['splits']['val']
    p = read(out/'protocol.json')
    assert len(ids) == 187 and p['cases'] == ids
    timings = {c:read(out/f'{c}.json') for c in ids}
    timed = [c for c in ids if 'orig' in timings[c]['runs']]
    assert timed == ids[::8] == p['timed_cases']
    others = [c for c in ids if timings[c]['processes'].split(',')[0]!=str(p['pid'])
              or '\n' in timings[c]['processes']]
    rows = {c:read(out/'scores'/f'{c}.json') for c in ids}
    arms = {a:{c:rows[c][a] for c in ids} for a in ('orig','E1','E2')}
    orig = arms['orig']
    pos = [c for c in ids if orig[c]['ET_target_voxels']]
    small = sorted(read(ROOT/'2026-12-05-lightweight-decoder2/val_statistics.json')['small_et_ids'])
    low = sorted(read(ROOT/'2026-12-11-tc-wt-margin/protocol.json')['low_tc'])
    assert len(pos) == 181
    assert sorted(sorted(pos,key=lambda c: orig[c]['ET_target_voxels'])[:90]) == small
    assert sorted(sorted(ids,key=lambda c: orig[c]['TC_dice'])[:37]) == low
    expanded = [c for c in ids if timings[c]['runs']['E2']['box'] != [24,216,24,216]]
    groups = dict(positive=pos, small=small, low=low, expanded=expanded, fixed=[c for c in ids if c not in expanded])
    result = dict(n=len(ids), paired_timing_n=len(timed), gpu_snapshot_exceptions=others,
                  subgroups={k:len(v) for k,v in groups.items()}, models={}, comparisons={})
    metrics = ['macro_dice','macro_hd95_mm']+BASE
    keys = metrics+['ET_recall','ET_precision']
    times = {}
    patient_table = {c:dict(patient_id=c, expanded=c in expanded, timed=c in timed) for c in ids}
    for name, arm in arms.items():
        for c, row in arm.items():
            patient_table[c].update({name+'_'+k:v for k,v in row.items()})
            patient_table[c][name+'_seconds'] = timings[c]['runs'].get(name,{}).get('seconds')
        records = [timings[c]['runs'][name] for c in timed]
        times[name] = np.array([r['seconds'] for r in records])
        mem = {k:max(r[k] for r in records)/2**30 for k in ['allocated','reserved']}
        stat = dict(median=float(np.median(times[name])), p90=float(np.percentile(times[name],90)),
                    peak_gib=mem, paired_median_reduction_pct=float(np.median(1-times[name]/times['orig'])*100))
        events = {r:event_stats(arm,r) for r in REGIONS}
        result['models'][name] = dict(
            time=stat, events=events, outside_crop_voxels=sum(r['outside'] for r in arm.values()),
            outside_crop_n=sum(r['outside']>0 for r in arm.values()),
            levels={k:float(column(arm,ids,k).mean()) for k in metrics},
            groups={tag:{k:float(column(arm,sub,k).mean()) for k in keys} for tag,sub in groups.items()})
    for a,b in [('orig','E1'), ('orig','E2'), ('E1','E2')]:
        src, dest = arms[a], arms[b]
        paired = compare(src,dest,ids,metrics+['clipped_macro_dice','clipped_macro_hd95_mm'])
        diff = column(dest,ids,'macro_dice') - column(src,ids,'macro_dice')
        order = np.argsort(diff)
        shift = {ids[i]:float(diff[i]) for i in [*order[:5],*order[-5:]]}
        pair = dict(all=paired, groups={tag:compare(src,dest,sub,keys) for tag,sub in groups.items()},
                    wins=int((diff>0).sum()), losses=int((diff<0).sum()), extremes=shift)
        if a == 'orig':
            m = result['models'][b]
            et = m['events']['ET']
            pair['screen'] = dict(speed=m['time']['paired_median_reduction_pct'] >= 25,
                dice=paired['macro_dice']['mean_delta']>=-0.50, hd95=paired['macro_hd95_mm']['mean_delta']<=0,
                fp=len(et['fp'])<=4, empty=not et['empty'], zero=not et['nonempty_zero'])
        result['comparisons'][b+'-'+a] = pair
    write_json(out/'summary.json',result)
    with (out/'paired_patients.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=patient_table[ids[0]])
        writer.writeheader()
        writer.writerows(patient_table.values())
    for name,m in result['models'].items():
        print(name, m['levels'], m['time'], m['events']['ET'])
    for name,v in result['comparisons'].items():
        print(name,v['all']['macro_dice'],v['all']['macro_hd95_mm'],v.get('screen'))


if __name__ == '__main__':
    report(Path(sys.argv[1]))
