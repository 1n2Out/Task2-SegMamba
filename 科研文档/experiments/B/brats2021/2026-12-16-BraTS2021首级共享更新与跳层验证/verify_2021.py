"""Reconcile the primary report, a separate audit from masks, and the paired CSV."""
from pathlib import Path
import sys
import csv
import hashlib
import numpy as np
from groups import HERE, ARMS, data, digest, read
from analyze_2021 import EVENTS, median_effect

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
    assert audit['script']==digest(HERE/'audit_2021.py')
    assert s['sources']['analysis']==digest(HERE/'analyze_2021.py')
    assert s['sources']['groups']==audit['groups_sha256']
    for name,h in audit['score_sources'].items():
        assert s['sources'][name]==h
    assert audit['verified_masks']==748 and audit['verified_changes']==1122
    assert audit['repeat_matches']==64 and not s['time']['repeat_diff']
    assert audit['n_hd95']==2244 and audit['max_hd95_error']<1e-7
    assert s['criteria']==audit['criteria']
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
    for g,t in [('all','first'),('distinct','distinct')]:
        a = audit[g]
        q = s[g]
        time = s['time'][t]
        assert q['n']==a['n']==time['n']
        for k in ARMS:
            row = dict(q['levels'][k],**time['levels'][k])
            for f in EVENTS:
                row[f] = len(row[f])
            same(row,a['levels'][k])
        for key,values in a['pairs'].items():
            row = q['pairs'][key]
            same(dict(row,drops=len(row['drops']),saving=time['pairs'][key]),values)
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
    def seconds(arm):
        rows = [r for r in times if r['method']==arm and r['round']=='1']
        assert [r['case'] for r in rows]==meta['cases']
        return np.array([float(r['seconds']) for r in rows])
    gain = median_effect(100*(1-seconds('I')/seconds('P4')))
    same(gain['positive'],s['time']['first']['pairs']['P4-I']['negative'])
    sheets = []
    for filename in ('probe','et_coverage','diagnosis'):
        report = read(root/(filename+'.json'))
        sheets.append(root/(filename+'.json'))
        if filename=='probe':
            assert report['patients']==meta['repeated'] and report['gpu']==meta['uuid']
            assert report['checkpoint_sha256']==meta['original']['sha256']
            assert all(digest(Path(p))==h for p,h in report['files'].items())
            with (root/'probe.csv').open() as f:
                samples = list(csv.DictReader(f))
            assert [(r['case'],int(r['window'])) for r in samples]==[
                (c,j) for c in meta['repeated'] for j in range(18)]
            for k,stats in report['summary']['O'].items():
                values = np.array([float(r[k]) for r in samples]).reshape(16,18)
                v = np.median(values,axis=1)
                same(stats,dict(patients=v,median=np.median(v),min=v.min(),max=v.max()))
        else:
            script = 'coverage' if filename=='et_coverage' else filename
            assert report['script']==digest(HERE/(script+'_2021.py'))
            if filename=='et_coverage':
                assert report['table']==digest(root/'paired.csv')
            else:
                for k,v in report['wt']['by_arm'].items():
                    score = read(root/'scores'/(report['wt']['case']+'.json'))['scores'][k]
                    same(v['hd95'],score['WT_hd95_mm'])
    out = dict(I_vs_P4_saving_pct=gain,criteria=s['criteria'],mask_audit=True,paired_csv=True,cohorts=[187,180],
               script=digest(Path(__file__)),artifacts={p.name:digest(p) for p in
               [root/'audit.json',root/'summary.json',root/'protocol.json',root/'complete.json',
                *sheets,*sorted(root.glob('*.csv'))]})
    data.write_json(root/'verified.json',out)
    print('Reconciled all six pairs in both cohorts and all decisions.')


if __name__=='__main__':
    verify(Path(sys.argv[1]))
