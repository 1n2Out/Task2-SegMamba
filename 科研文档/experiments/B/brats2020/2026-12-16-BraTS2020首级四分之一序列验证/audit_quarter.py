"""Audit the exported patient-level tables from the SegMamba repository root."""
from pathlib import Path
import csv
import sys
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from research.paired import review
from analyze_quarter import HERE, PREV, ARMS, PAIRS, REGIONS, FIELDS, read, digest, interval, data


def table(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def column(rows, k):
    return np.array([float(r[k]) for r in rows])


def audit(root):
    m, s = (read(root/(n+'.json')) for n in ('protocol','summary'))
    ids = m['cases']
    assert ids == data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')['splits']['val']
    assert m['A']['parameters']==43327300 and m['A']['surgery']['optimizer_updates']==0
    assert m['A']['sha256']=='c03c160e63601d48fc3ec8a1aa36f7d7bd867a6daeab4578d540c30b92144176'
    files = {Path(k).resolve():v for k,v in m['files'].items()}
    seq = HERE.parent/'2026-12-16-BraTS2020跨窗共享冻结验证'
    for p in [HERE/'quarter.py', HERE/'validate_quarter.py', HERE/'registration.txt',
              PREV/'validate_residual.py', seq/'sequence.py', seq/'run.py', Path('model_segmamba/projection.py')]:
        assert files[p.resolve()]==digest(p), p
    for name in ('segmamba.py','experiment.py'):
        assert m['files'][name]==digest(Path('model_segmamba')/name)
    assert m['registration']==digest(HERE/'registration.txt')
    assert s['sources']['script']==digest(HERE/'analyze_quarter.py')
    assert s['sources']['group_input']==digest(PREV/'paired.csv')
    pairs, changes, surf, timing = [table(root/(k+'.csv')) for k in ('paired','changes','surfaces','timing')]
    old = table(PREV/'paired.csv')
    for t in (pairs, changes, surf, old):
        assert [r['case'] for r in t]==ids and len(t)==55
    assert s['time']['replayed']==165 and not s['time']['replay_diff']
    for k,l in [('G','G'),('P2','P'),('D2','D')]:
        for f in FIELDS:
            np.testing.assert_allclose(column(pairs,k+'_'+f), column(old,l+'_'+f), atol=1e-9,rtol=0)
    assert max(column(surf,'max_error'))<1e-7
    assert len(timing)==315
    times = {}
    for k in ARMS:
        rows = [r for r in timing if r['method']==k and r['round']=='1']
        assert [r['case'] for r in rows]==ids
        assert [sum(int(r['position'])==j for r in rows) for j in range(1,6)]==[11]*5
        for c in m['repeated']:
            pos = [int(r['position']) for r in timing if r['method']==k and r['case']==c]
            assert len(pos)==2 and sum(pos)==6
        t = times[k] = column(rows,'seconds')
        level = s['time']['first']['levels'][k]
        np.testing.assert_allclose([np.median(t),np.percentile(t,90),sum(t),max(column(rows,'peak'))/2**30],
                                   [level[f] for f in ('median','p90','total','peak_gib')])
    surfaces = {}
    for a,b in PAIRS:
        key = a+'-'+b
        x = review(root/'paired.csv',(b,a))
        q = s['all']['pairs'][key]
        assert x['dice_drop_over_1pp']==len(q['drops'])
        assert x['et_common_n']==q['common']['ET']['n']
        for region,v in x['metrics'].items():
            for metric,desc in v.items():
                name = ('macro' if region=='Macro' else region)+'_'+metric
                for f in ('mean','median'):
                    assert abs(desc[f]-q[name][f])<1e-8
        t = 100*(times[b]-times[a])/times[b]
        stats = s['time']['first']['pairs'][key]
        np.testing.assert_allclose(np.median(t),stats['median'])
        np.testing.assert_allclose(interval(t,np.median),stats['ci95'],atol=1e-10)
        changed = column(changes,key+'_changed')
        np.testing.assert_array_equal(changed, sum(column(changes,key+'_'+f)
                                      for f in ('damaged','corrected','both_wrong')))
        surfaces[key] = {}
        for r in REGIONS:
            ix = [i for i,row in enumerate(pairs) if all(int(row[k+'_'+r+'_'+f])
                     for k,f in ((a,'target'),(a,'voxels'),(b,'voxels')))]
            assert len(ix)==q['common'][r]['n']
            diff = np.array([float(surf[i][a+'_'+r])-float(surf[i][b+'_'+r]) for i in ix])
            surfaces[key][r] = dict(n=len(ix),mean=float(diff.mean()),ci95=interval(diff))
    for f in FIELDS:
        def delta(k):
            return column(pairs,k+'4_'+f)-column(pairs,k+'2_'+f)
        x = delta('P')-delta('D')
        obj = s['all']['interaction'][f]
        np.testing.assert_allclose(interval(x),obj['ci95'],atol=1.e-10)
        assert abs(x.mean()-obj['mean'])<1e-10
    def residual_gain(n):
        return column(changes,'D'+n+'-G_changed')-column(changes,'P'+n+'-G_changed')
    for k,x in [('half',residual_gain('2')),('quarter',residual_gain('4')),
                ('interaction',residual_gain('4')-residual_gain('2'))]:
        obj = s['all']['fidelity'][k]
        assert obj['median']==np.median(x)
        np.testing.assert_allclose(interval(x,np.median),obj['ci95'])
    data.write_json(root/'audit.json',dict(patients=len(ids),timings=len(timing),replay_matches=165,
        n_hd95=55*5*3, max_hd95_error=float(max(column(surf,'max_error'))),
        common_surface_dice_2mm=surfaces, script=digest(Path(__file__)),
        tables={p.name:digest(p) for p in root.glob('*.csv')}))
    print('Validated paired effects, interactions, label changes, timings and common surfaces.')


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
