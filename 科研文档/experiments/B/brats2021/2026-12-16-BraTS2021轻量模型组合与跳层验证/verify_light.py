"""Reconcile the primary report, a separate audit from masks, and the paired CSV."""
from pathlib import Path
import sys
import csv
import hashlib
import numpy as np
from groups import HERE, ARMS, data, digest, read
from analyze_light import EVENTS

sys.path.insert(0,str(Path.cwd()))
from research.paired import review


def same(actual,expected):
    if isinstance(expected,dict):
        for k,v in expected.items():
            same(actual[k],v)
    else:
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1.e-9)


def verify(root):
    s = read(root/'summary.json')
    audit = read(root/'audit.json')
    assert audit['registration']==digest(HERE/'registration.txt')
    assert audit['groups_sha256']==digest(HERE/'groups.json')
    assert audit['script']==digest(HERE/'audit_light.py')
    assert s['sources']['analysis']==digest(HERE/'analyze_light.py')
    assert s['sources']['groups']==audit['groups_sha256']
    for name,h in audit['score_sources'].items():
        assert s['sources'][name]==h
    assert audit['verified_masks']==748 and audit['verified_changes']==1122
    assert audit['repeat_matches']==64 and not s['time']['repeat_diff']
    assert audit['n_hd95']==2244 and audit['max_hd95_error']<1e-7
    assert s['criteria']==audit['criteria']
    for k,v in s['criteria_decision'].items():
        assert audit[k]==v
    same(s['time']['first']['pairs']['AI-AB'],audit['ai_vs_ab_saving'])
    same(s['parameter_reduction'],audit['parameter_reduction_percent'])
    assert s['history']['O_changed']==audit['history']['O']['changed_voxels']
    assert s['history']['O_affected']==audit['history']['O']['changed_cases']
    assert s['history']['A_ET_volume_differences']==audit['history']['A']['changed_ET_volume_cases']
    for k,v in audit['history']['A']['max_abs'].items():
        vals = s['history']['A_delta'][k]
        same(max(abs(vals['worst']),abs(vals['best'])),v)
    assert s['time']['snapshots']==audit['snapshot_values']
    for k,sample in audit["timing_details"]["by_start"].items():
        strat = s["time"]["by_first"][k]
        assert sample["n"]==strat["n"]
        for key,v in sample["saving"].items():
            same(strat["pairs"][key]["median"],v)
    for key,period in [("repeat_first","repeat_first"),("repeat_reverse","repeat_reverse"),("repeat_mean","repeated_mean")]:
        for label,v in audit["timing_details"][key].items():
            same(s["time"][period]["pairs"][label]["median"],v)
    for key,values in audit['fidelity'].items():
        same(s['fidelity']['savings'][key]['saved'],values)
    with (root/'changes.csv').open() as f:
        changes = {x['case']:x for x in csv.DictReader(f)}
    cohort = read(HERE/'groups.json')
    assert list(changes)==cohort['val']
    for g,t in [('all','first'),('distinct','distinct')]:
        ids = cohort['val' if g=='all' else 'without_overlap']
        a = audit[g]
        q = s[g]
        time = s['time'][t]
        assert q['n']==a['n']==time['n']
        for k in ARMS:
            row = dict(q['levels'][k],**time['levels'][k])
            for f in EVENTS:
                row[f] = len(row[f])
            row.update(recall_lt_10=len(row['below10']),recall_lt_1=len(row['below1']))
            same(row,a['levels'][k])
        for key,values in a['pairs'].items():
            row = q['pairs'][key]
            total = {k:sum(int(changes[c][key+'_'+k]) for c in ids) for k in values['changes']}
            same(dict(row,drops=len(row['drops']),saving=time['pairs'][key],changes=total),values)
            if g=='all':
                alt,ref = key.split('-')
                pair = review(root/'paired.csv',(ref,alt))
                assert pair['dice_drop_over_1pp']==len(row['drops'])
                assert pair['et_common_n']==row['common']['ET']['n']
                for region,v in pair['metrics'].items():
                    for metric,stat in v.items():
                        f = ('macro' if region=='Macro' else region)+'_'+metric
                        for item in ['mean','median']:
                            same(row[f][item],stat[item])
    meta = read(root/'protocol.json')
    sig = ''.join(digest(root/k/(c+'.json')) for c in meta['cases'] for k in ('runs','scores'))
    assert hashlib.sha256(sig.encode()).hexdigest()==audit['records_sha256']
    with (root/'timing.csv').open() as f:
        times = list(csv.DictReader(f))
    assert len(times)==audit['n_timing']==812
    assert len({(x['case'],x['round'],x['method']) for x in times})==812
    with (root/'et_coverage.csv').open() as f:
        coverage = list(csv.DictReader(f))
    with (root/'paired.csv').open() as f:
        scores = list(csv.DictReader(f))
    for rows in (coverage,scores):
        assert [r['case'] for r in rows]==meta['cases']
    for x,y in zip(coverage,scores):
        for a in ARMS:
            tp,fp,fn = [int(x[a+'_'+key]) for key in ['tp','fp','fn']]
            assert int(y[a+'_ET_target'])==tp+fn==int(x['target'])
            assert int(y[a+'_ET_tp'])==tp and int(y[a+'_ET_voxels'])==tp+fp
            if tp+fn:
                same(float(x[a+'_recall']),100*tp/(tp+fn))
            else:
                assert not x[a+'_recall']
            same(float(x[a+'_dice']),200*tp/(2*tp+fp+fn) if tp+fp+fn else 100)
    for f in ('WT','TC','ET'):
        assert all(s['all']['pairs'][pair]['common'][f]['n']>0 for pair in s['all']['pairs'])
    files = ['audit.json','summary.json','protocol.json','complete.json','timing.csv',
             'paired.csv','et_coverage.csv','history.csv','surfaces.csv','changes.csv']
    out = dict(criteria=s['criteria'],decision=s['criteria_decision'],mask_audit=True,
               paired_csv=True,cohorts=[187,180],script=digest(Path(__file__)),
               artifacts={k:digest(root/k) for k in files})
    data.write_json(root/'verified.json',out)
    print('Six pairs and four screens reconciled. Decision:',out['decision'])


if __name__=='__main__':
    verify(Path(sys.argv[1]))
