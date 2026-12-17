"""Compare changes on each model, preserving the original selection."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from score import archive, data, paired, quality, read, score, write_rows, FIELDS, table


def main(out):
    meta = read(out/'protocol.json')
    ids = meta['val']
    cases = meta['trigger']+meta['control']
    db = archive(ids)
    g3 = table(out.parent/'paired.csv')
    orig = table(out.parent/'nested/validation.csv')
    summary = {}
    assert set(orig)==set(cases)
    for c in ids:
        db[c]['G3'] = {k:float(g3[c]['G3_'+k]) for k in FIELDS+['ET_voxels','target']}
    diffs = {}
    args = []
    for c in cases:
        rec = read(out/'runs'/f'{c}.json')
        assert rec['grid']==read(out.parent/'nested/runs'/f'{c}.json')['grid']
        diffs[c] = rec['diff_archive']
        args.append((out,c,['first','full']+(['matched'] if c in meta['trigger'] else [])))
    with ProcessPoolExecutor(4) as pool:
        for c,res in pool.map(score,args):
            db[c].update(res)
    summary['diff_first_vs_G3'] = diffs
    for group in ['trigger','control','other48']:
        sub = meta[group] if group!='other48' else [c for c in ids if c not in meta['trigger']]
        summary[group] = dict(reduction_effect=paired(db,sub,('G3','G1')))
        if group=='other48':
            continue
        summary[group].update(scores=quality(db,sub,['G1','first','full']+(['matched'] if group=='trigger' else [])),
                              extra_effect=paired(db,sub,('full','first')))
    sub = meta['trigger']
    for n in ['first','full']:
        summary[n+'_vs_matched'] = paired(db,sub,(n,'matched'))
    summary['matched_vs_history'] = paired(db,sub,('matched','G1'))
    summary['posthoc_no086'] = paired(db,[c for c in ids if not c.endswith('_086')],('G3','G1'))
    summary['interaction_no086'] = paired(db,[c for c in ids if not c.endswith('_086')],('G3','G1','G2','G0'))
    rows = []
    for c in cases:
        def delta(label):
            return float(orig[c]['full_'+label])-float(orig[c]['first_'+label])
        rows.append(dict(case=c,group=orig[c]['group'],orig_change=delta('macro_dice'),
                         A_change=db[c]['full']['macro_dice']-db[c]['first']['macro_dice'],
                         **{name+'_'+k:db[c].get(name,{}).get(k,'') for name in
                            ('G1','matched','first','full') for k in FIELDS+['ET_voxels','target']}))
    write_rows(out/'validation.csv',rows)
    data.write_json(out/'summary.json',summary)
    print(diffs,summary['full_vs_matched']['macro_dice'])


if __name__=='__main__':
    main(Path(sys.argv[1]))
