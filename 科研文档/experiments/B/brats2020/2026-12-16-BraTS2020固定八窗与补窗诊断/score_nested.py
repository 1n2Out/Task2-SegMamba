"""Summarize matched-grid validation and training-only diagnostic separately."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from score import archive, data, metrics, paired, quality, read, score, write_rows, FIELDS


def summarize_train(records):
    summary, rows = {}, []
    for reg in metrics.REGIONS:
        group = [r['regions'][reg] for r in records]
        summary[reg] = dict(gain=sum(r['gain'] for r in group),harm=sum(r['harm'] for r in group))
        for tag in ('cross','depth'):
            part = []
            for record,r in zip(records,group):
                d = {k:v for k,v in r.items() if not isinstance(v,dict)}
                d.update(r[tag])
                assert d['gain_improved']<=d['gain_covered']<=d['gain']<=d['base_errors']
                assert d['stable_fix_full']<=d['gain_covered'] and d['stable_break_full']<=d['harm']
                assert d['full_errors']==d['base_errors']+d['harm']-d['gain']
                rows.append(dict(case=record['case'],region=reg,split=tag,**d))
                part.append(d)
            z = {}
            for k in ('covered','improved','stable_fix','stable_break','gain_improved','harm_improved',
                      'gain_covered','stable_fix_full','stable_break_full'):
                z[k] = sum(r[k] for r in part)
            z['n_with_fixes'] = sum(r['stable_fix_full']>0 for r in part)
            z['more_fix_than_break'] = sum(r['stable_fix_full']>r['stable_break_full'] for r in part)
            for num,den in [('covered','roi'),('gain_covered','gain'),('gain_improved','gain'),
                            ('stable_fix_full','gain'),('stable_break_full','harm'),('improved','roi')]:
                a = [100*r[num]/r[den] for r in part if r[den]]
                z[num+'_pct'] = dict(n=len(a),median=float(np.median(a)) if a else None,
                                     mean=float(np.mean(a)) if a else None)
            summary[reg][tag] = z
    return summary,rows


def main(out):
    meta = read(out/'protocol.json')
    ids = meta['val']
    assert data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')['splits']['train'][::22]==meta['train']
    db = archive(ids)
    val = meta['trigger']+meta['control']
    assert not set(meta['train'])&set(ids) and len(set(val))==14
    records = {c:read(out/'runs'/f'{c}.json') for c in val+meta['train']}
    for c,r in records.items():
        a,b,y,v = r['box']
        corners = [[z,i,j] for z in (0,27) for i in (a,b-128) for j in (y,v-128)]
        grid = [[z,i,j] for z in (0,27) for i in (a,(a+b-128)//2,b-128)
                for j in (y,(y+v-128)//2,v-128)]
        assert r['case']==c and c in meta[r['group']]
        assert r['grid'][:8]==corners and sorted(r['grid'])==grid
        assert all(len(set(g))==5 and all(0<=x<10 for x in g) for g in r['split_indices'])
    with ProcessPoolExecutor(4) as pool:
        for c,result in pool.map(score,[(out,c,['first','full']) for c in val]):
            db[c].update(result)
    summary = {'diff_archive':{c:records[c]['diff_archive'] for c in val}}
    for c in ids:
        db[c]['sim'] = db[c]['full'] if c in meta['trigger'] else db[c]['G2']
    for tag in ('trigger','control'):
        cases = meta[tag]
        summary[tag] = dict(scores=quality(db,cases,['G0','first','full']),
                          full_vs_first=paired(db,cases,('full','first')),
                          full_vs_orig=paired(db,cases,('full','G0')),
                          first_vs_orig=paired(db,cases,('first','G0')))
    summary['simulation'] = quality(db,ids,['G0','G2','F10','R2','sim'])
    for name in ('G0','G2','R2'):
        summary['sim_vs_'+name] = paired(db,ids,('sim',name))
    summary['train'],rows = summarize_train([records[c] for c in meta['train']])
    write_rows(out/'training.csv',rows)
    write_rows(out/'validation.csv',[dict(case=c,group=records[c]['group'],
        **{k+'_'+m:db[c][k][m] for k in ('G0','first','full') for m in FIELDS+['ET_voxels','target']}) for c in val])
    data.write_json(out/'summary.json',summary)
    print(summary['diff_archive'],summary['simulation']['sim'])


if __name__=='__main__':
    main(Path(sys.argv[1]))
