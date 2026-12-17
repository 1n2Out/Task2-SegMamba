"""Check raw metadata, patient tables, decisions and paired estimates independently."""
from collections import Counter
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path.cwd()))
from research.paired import review
from design import HERE, QUARTER, ARMS, PAIRS, REPLAY
from score_transfer import read, digest, data, REGIONS


def table(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def col(rows,k):
    return np.asarray([float(r[k]) for r in rows])


def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-9,rtol=0)


def ci(x,func=np.mean):
    sample = np.random.default_rng(42).choice(x,size=(10000,len(x)),replace=True)
    return np.quantile(func(sample,axis=1),[.025,.975]).tolist()


def audit(root):
    m,s,z = [read(root/(n+'.json')) for n in ('protocol','summary','mask_audit')]
    ids = m['cases']
    assert ids==data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')['splits']['val']
    assert m['A']['surgery']['optimizer_updates']==0 and m['A']['surgery']['parent_loaded_strictly']
    assert m['A']['parameters']==43327300 and m['original']['parameters']==67416196
    for key,parent in [('A','segmamba-lightweight-decoder2'),('original','segmamba-baseline')]:
        entry = m[key]
        assert entry['epoch']==100 and entry['state_bytes']==entry['parameters']*4
        assert entry['sha256']==digest(Path('results/brats2020')/parent/'best.pth')
    assert m['registration']==digest(HERE/'registration.txt')
    short = {'registration.txt':HERE.parent/'2026-12-16-BraTS2020固定八窗与补窗诊断/registration.txt',
             'pilot.py':HERE.parent/'2026-12-16-BraTS2020固定八窗与补窗诊断/pilot.py',
             'benchmark.py':HERE.parent/'2026-12-15-BraTS2020真实自适应推理验证/benchmark.py',
             'infer.py':HERE.parent.parent/'brats2021/2026-12-15-BraTS2021固定预算滑窗验证/infer.py',
             'infer_transfer.py':HERE.parent/'2026-12-15-BraTS2020预测熵跨年复核/infer_transfer.py',
             'selection.csv':root.parent/'2026-12-15-entropy-transfer/selection.csv',
             'segmamba.py':Path('model_segmamba/segmamba.py'),
             'experiment.py':Path('model_segmamba/experiment.py'),
             'utils.py':Path('monai/inferers/utils.py')}
    for name,h in m['files'].items():
        path = short.get(name,Path(name))
        assert digest(path)==h,path
    assert s['sources']['script']==digest(HERE/'analyze_transfer.py')
    assert z['script']==digest(HERE/'recheck_masks.py')
    assert z['regional_counts']==990 and z['raw_label_matches']==55 and z['replay_matches']==165
    rows,changes,surf,timing,history = [table(root/(n+'.csv')) for n in
                                        ('paired','changes','surfaces','timing','history')]
    old = table(QUARTER/'paired.csv')
    assert s['sources']['group_input']==digest(QUARTER/'paired.csv')
    for lines in (rows,old,surf,changes,history):
        assert [r['case'] for r in lines]==ids and len(lines)==55
    for k,v in REPLAY.items():
        for f in rows[0]:
            if f.startswith(k+'_'):
                close(col(rows,f),col(old,v+f[len(k):]))
    assert max(col(surf,'max_error'))<1e-7
    assert len(timing)==378 and not s['time']['repeat_diff'] and not s['time']['replay_diff']
    assert s['time']['replayed']==165 and s['time']['repeated']==48
    times,peak = {},{}
    for k in ARMS:
        lines = [r for r in timing if r['method']==k and r['round']=='1']
        assert [r['case'] for r in lines]==ids
        assert sorted(Counter(r['position'] for r in lines).values())==[9]*5+[10]
        for c in ids[::7]:
            pos = [int(r['position']) for r in timing if r['case']==c and r['method']==k]
            assert len(pos)==2 and sum(pos)==7
        t = times[k] = col(lines,'seconds')
        peak[k] = max(col(lines,'peak'))/2**30
        stats = s['time']['first']['levels'][k]
        close([np.median(t),np.percentile(t,90),t.sum(),peak[k]],
              [stats[f] for f in ('median','p90','total','peak_gib')])
    gates,sd = {},{}
    for a,b in PAIRS:
        key = a+'-'+b
        ref = review(root/'paired.csv',(b,a))
        diff = s['all']['pairs'][key]
        assert ref['dice_drop_over_1pp']==len(diff['drops']) and ref['et_common_n']==diff['common']['ET']['n']
        for r,metrics in ref['metrics'].items():
            for metric,v in metrics.items():
                f = ('macro' if r=='Macro' else r)+'_'+metric
                e = diff[f]
                x = col(rows,a+'_'+f)-col(rows,b+'_'+f)
                close(ci(x),e['ci95'])
                close([v['mean'],v['median']],[e['mean'],e['median']])
                close(np.array([np.delete(x,i).mean() for i in range(55)])[[np.argmax(x),np.argmin(x)]],
                      e['loo_range'])
                if r!='Macro':
                    assert all(v[g]==e[g] for g in ['better','tied','worse'])
        x,y = times[a],times[b]
        gain = 100*(y-x)/y
        stats = s['time']['first']['pairs'][key]
        close(np.median(gain),stats['median'])
        close(ci(gain,np.median),stats['ci95'])
        close(col(changes,key+'_changed'),sum(col(changes,key+'_'+f)
              for f in ('corrected','damaged','both_wrong')))
        sd[key] = {}
        for r in REGIONS:
            ix = (col(rows,a+'_'+r+'_target')>0)&(col(rows,a+'_'+r+'_voxels')>0)&(col(rows,b+'_'+r+'_voxels')>0)
            common = diff['common'][r]
            assert int(ix.sum())==common['n']
            for metric in ('hd95_mm','dice'):
                f = '_'+r+'_'+metric
                v = (col(rows,a+f)-col(rows,b+f))[ix]
                close(common[metric]['mean'],v.mean())
                close(common[metric]['ci95'],ci(v))
            v = np.asarray([float(t[a+'_'+r])-float(t[b+'_'+r]) for t,i in zip(surf,ix) if i])
            sd[key][r] = dict(n=len(v),mean=float(v.mean()),ci95=ci(v))
        if key in ['AB-O','B-O','AB-A']:
            def misses(k):
                return np.count_nonzero((col(rows,k+'_target')>0)&(col(rows,k+'_ET_voxels')>0)&(col(rows,k+'_ET_tp')==0))
            passed = (np.median(gain)>=(20 if key=='AB-O' else 10) and x.sum()<y.sum()
                      and np.percentile(x,90)<=np.percentile(y,90) and peak[a]-peak[b]<=.25
                      and (key!='AB-O' or m['A']['parameters']/m['original']['parameters']<=.7)
                      and misses(a)<=misses(b) and all(ref[f][0]>=ref[f][1] for f in ('et_misses','et_false_positives'))
                      and all(v['dice']['mean']>=-.5 and v['hd95_mm']['mean']<=(.25 if r=='Macro' else .5)
                              for r,v in ref['metrics'].items()))
            gates[key] = bool(passed)
            assert gates[key]==s['criteria'][key]['passed']
    for f,obj in s['all']['interaction'].items():
        get = lambda k:col(rows,k+'_'+f)
        v = (get('AB')-get('B'))-(get('A')-get('O'))
        close(v.mean(),obj['mean'])
        close(ci(v),obj['ci95'])
    v = 100*(times['B']/times['O']-times['AB']/times['A'])
    close(ci(v,np.median),s['time']['first']['interaction_pp']['ci95'])
    for parent,p,d in [('O','B','D'),('A','AB','AD')]:
        v = col(changes,d+'-'+parent+'_changed')-col(changes,p+'-'+parent+'_changed')
        close(ci(v,np.median),s['fidelity'][parent]['saved']['ci95'])
    data.write_json(root/'audit.json',dict(n=55,n_timing=378,registration=m['registration'],decision=gates,
        replay_matches=165,repeat_matches=48,n_hd95=990,max_hd95_error=float(max(col(surf,'max_error'))),
        common_surface_dice_2mm=sd, script=digest(Path(__file__)),
        tables={p.name:digest(p) for p in root.glob('*.csv')}))
    print('Audited',gates)


if __name__=='__main__':
    audit(Path(sys.argv[1]))
