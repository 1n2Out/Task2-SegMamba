"""Verify run bookkeeping, paired metrics, timing and the independent surface check."""
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path.cwd()))
from research.paired import review
from score_residual import ARMS, REGIONS, read, digest, data
from summarize_residual import PAIRS, HERE, PILOT, SEQUENCE, interval


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def fidelity(pairs, changes):
    """Descriptive similarity to G. Does not award accuracy credit for imitating G."""
    def column(rows, key):
        return np.array([float(r[key]) for r in rows])
    def compare(p, d):
        return dict(p_median=float(np.median(p)), d_median=float(np.median(d)),
                    p_closer=int((p<d).sum()), d_closer=int((p>d).sum()), equal=int((p==d).sum()),
                    median_p_minus_d=float(np.median(p-d)), ci95=interval(p-d, np.median))
    g = column(pairs,'G_macro_dice')
    result = dict(changed_voxels=compare(column(changes,'PG_changed'),column(changes,'DG_changed')),
                  abs_dice_change=compare(abs(column(pairs,'P_macro_dice')-g),
                                          abs(column(pairs,'D_macro_dice')-g)))
    return result


def audit(out):
    meta, report = (read(out/p) for p in ('protocol.json','summary.json'))
    ids = meta['val']
    assert ids == data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')['splits']['val']
    files = {Path(k).resolve():v for k,v in meta['files'].items()}
    for source in [HERE/'validate_residual.py', HERE/'registration.txt', SEQUENCE/'sequence.py',
                   SEQUENCE/'run.py', PILOT/'pilot.py', Path('model_segmamba/segmamba.py'),
                   Path('model_segmamba/projection.py'),Path('model_segmamba/experiment.py')]:
        # pilot.init stored segmamba.py and experiment.py under their basenames.
        key = Path(source.name) if source.name in ('segmamba.py','experiment.py') else source
        assert digest(source) == files[key.resolve()], source
    assert meta['registration']==digest(HERE/'registration.txt')
    assert meta['A']['parameters']==43327300 and meta['A']['surgery']['optimizer_updates']==0
    assert meta['A']['sha256']=='c03c160e63601d48fc3ec8a1aa36f7d7bd867a6daeab4578d540c30b92144176'
    pairs, surfaces, changes, timing = [rows(out/(n+'.csv')) for n in ('paired','surfaces','changes','timing')]
    for table in (pairs,surfaces,changes):
        assert [r['case'] for r in table]==ids
    assert len(timing)==315 and len(pairs)==55
    assert [sum(int(r[f]) for r in pairs) for f in ('small','low','pilot')]==[25,11,16]
    check = read(out/'surface_check.json')
    assert check['surfaces_sha256']==digest(out/'surfaces.csv')
    assert check['script']==digest(HERE/'check_surfaces.py')
    assert check['n_hd95']==825 and check['max_error']<1e-7
    assert report['time']['replayed']==64
    effects = {}
    for pair in PAIRS:
        a,b = pair
        x = review(out/'paired.csv',(b,a))
        q = report['all']['pairs'][pair]
        assert x['dice_drop_over_1pp']==len(q['drops'])
        assert x['et_common_n']==q['common']['ET']['n']
        for region,v in x['metrics'].items():
            for metric,desc in v.items():
                name = ('macro' if region=='Macro' else region)+'_'+metric
                for field in ('mean','median'):
                    assert abs(desc[field]-q[name][field])<1.e-8
                raw = np.array([float(r[a+'_'+name])-float(r[b+'_'+name]) for r in pairs])
                assert np.allclose(q[name]['ci95'],interval(raw),rtol=0,atol=1.e-10)
        sd = effects[pair] = {}
        for reg in REGIONS:
            keep = [i for i,r in enumerate(pairs) if all(int(r[k]) for k in
                    [a+'_'+reg+'_target',a+'_'+reg+'_voxels',b+'_'+reg+'_voxels'])]
            dif = np.array([float(surfaces[i][a+'_'+reg])-float(surfaces[i][b+'_'+reg]) for i in keep])
            assert len(dif)==q['common'][reg]['n']
            sd[reg] = dict(n=len(dif),mean=float(np.mean(dif)),median=float(np.median(dif)),ci95=interval(dif))
    times = {(r['case'],r['method'],int(r['round'])):float(r['seconds']) for r in timing}
    assert len(times)==315
    for k in ARMS:
        trial = [r for r in timing if r['method']==k and r['round']=='1']
        assert [r['case'] for r in trial]==ids
        assert [sum(int(r['position'])==j for r in trial) for j in range(1,6)]==[11]*5
        t = np.array([times[c,k,1] for c in ids])
        base = np.array([times[c,'G',1] for c in ids])
        m = report['time']['first'][k]
        assert np.allclose([sum(t), np.median(t), np.quantile(t,0.9), 100*np.median((base-t)/base)],
                           [m[f] for f in ('total','median','p90','median_gain')], atol=1.e-9,rtol=0)
        for c in meta['repeated']:
            positions = [int(r['position']) for r in timing if r['method']==k and r['case']==c]
            assert len(positions)==2 and sum(positions)==6
    assert [r['case'] for r in rows(PILOT/'paired.csv')]==ids
    remaining = [i for i,r in enumerate(pairs) if int(r['pilot'])==0]
    consistency = dict(all=fidelity(pairs,changes),
                       remaining=fidelity([pairs[i] for i in remaining], [changes[i] for i in remaining]))
    return dict(patients=len(ids), masks=55*len(ARMS), scored_hd95=check['n_hd95'],
                exploratory_fidelity_to_G=consistency,
                max_hd95_error=check['max_error'],timings=len(times),replays=report['time']['replayed'],
                replay_diff=report['time']['replay_diff'], first_position_balance_per_arm=[11]*5,
                common_surface_dice_2mm_pp=effects, script=digest(Path(__file__)))


if __name__ == '__main__':
    root = Path(sys.argv[1])
    result = audit(root)
    data.write_json(root/'audit.json',result)
    print('Verified',result['masks'],'predictions and',result['timings'],'timings')
