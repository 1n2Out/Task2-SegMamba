"""Read-only CPU audit from the SegMamba root. Checks historical development data only."""
from pathlib import Path
import json, hashlib, csv
import numpy as np
import nibabel as nib

DOC = Path('科研文档/experiments/B')
DATA = Path('../datasets')
RESULTS = Path('results')
YEARS = (2020, 2021)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def rows(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def local(year, title):
    return DOC / f'brats{year}/2026-12-16-BraTS{year}{title}'


def root(year):
    return RESULTS / f'brats{year}/analysis'


def review(folder, server=None):
    lines = (folder/'review.sha256').read_text().splitlines()
    for line in lines:
        wanted, name = line.split('  ', 1)
        assert sha(folder/name) == wanted, name
        if server is not None and (server/name).is_file():
            assert sha(server/name) == wanted, name
    return len(lines)


def sources(files):
    for src, wanted in files.items():
        p = Path(src)
        if not p.exists() and '/' not in src:
            candidates = list(DOC.glob('*/2026-12-1[56]-*/' + src))
            candidates += [Path('model_segmamba')/src, Path('monai/inferers')/src,
                           root(2020)/'2026-12-15-entropy-transfer'/src]
            p = next(q for q in candidates if q.is_file() and sha(q) == wanted)
        assert sha(p) == wanted, src


def val(year):
    manifest = read(DATA/f'BraTS{year}/split_seed42.json')
    assert manifest['seed'] == 42 and len(set(manifest['splits']['val'])) == {2020:55,2021:187}[year]
    return manifest


def equal(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)


def series(table, column):
    return np.array([float(row[column]) for row in table])


def overlap():
    ref = DOC/'brats2020/2026-12-15-BraTS2020预测熵跨年复核'
    folder = root(2020)/'2026-12-15-entropy-transfer/overlap'
    review(ref)
    digest_table = rows(folder/'hashes.csv')
    assert len(digest_table) == 242
    manifests = {year:val(year) for year in YEARS}
    modes = ['t1','t1ce','t2','flair']
    maps = {}
    for year in YEARS:
        maps[year] = {r['case']:tuple(r[k] for k in modes) for r in digest_table if int(r['year']) == year}
        assert list(maps[year]) == manifests[year]['splits']['val']
    pairs = sorted([u,v] for u,h in maps[2020].items() for v,g in maps[2021].items() if h == g)
    assert len(pairs) == 7 and pairs == sorted(read(ref/'overlap/summary.json')['exact_cases'])
    for pair in pairs:
        for mode in modes:
            imgs = [nib.load(DATA/f'BraTS{year}'/manifests[year]['cases'][case]['images'][mode])
                    for year,case in zip(YEARS,pair)]
            assert np.array_equal(imgs[0].affine, imgs[1].affine)
            assert np.array_equal(np.asarray(imgs[0].dataobj), np.asarray(imgs[1].dataobj))
    return pairs


def historical_ablation():
    name = '2026-12-04-original-encoder5-bypass'
    x, y = [rows(root(year)/name/'statistics/paired_patients.csv') for year in YEARS]
    for year, table in zip(YEARS, [x, y]):
        assert [r['patient_id'] for r in table] == val(year)['splits']['val']
    macro = {k:series(x,k+'_mean_hd95_mm').mean() for k in ['original','deep_only','light_decoder2','both']}
    new_fp = {r['patient_id']:int(r['deep_only_ET_prediction_voxels']) for r in y
              if not int(r['original_ET_target_voxels']) and not int(r['original_ET_prediction_voxels'])
              and int(r['deep_only_ET_prediction_voxels'])}
    provenance = read(root(2020)/name/'timing/provenance.json')['parameters']
    deep = 100*(1-provenance['deep_only']['parameters']/provenance['original']['parameters'])
    sharing = local(2020, '跨窗共享冻结验证')
    review(sharing)
    profile = [r for r in rows(sharing/'profile.csv') if r['arm']=='G']
    part = 100*series(profile,'stage0_ms')/series(profile,'total_ms')
    equal(part, series(profile,'stage0_percent'))
    return dict(macro_HD95_2020=macro, deep_only_parameter_reduction_pct=deep, new_negative_ET_FP_2021=new_fp,
                A_stage0_share_of_profiled_gpu_time_pct=part.tolist())


def skip_2020():
    old = local(2020,'首级序列压缩与残差验证')
    review(old)
    first = rows(old/'paired.csv')
    later = rows(local(2020,'原版权重迁移与组合验证')/'paired.csv')
    assert [r['case'] for r in first] == [r['case'] for r in later] == val(2020)['splits']['val']
    for a,b in zip(first,later):
        assert all(a[k] == b['A_'+k[2:]] for k in a if k.startswith('G_'))
        name = a['case'] + '.nii.gz'
        assert sha(root(2020)/'2026-12-16-stage0-residual/G'/name) == sha(root(2020)/'2026-12-16-stage0-transfer/A'/name)
    prior = read(local(2021,'首级共享更新与跳层验证')/'prior_2020.json')['all']
    result = {}
    for pair,table,method,ref in [('I-A',first,'I','G'),('P4-A',later,'AB','A')]:
        delta = series(table,method+'_macro_dice')-series(table,ref+'_macro_dice')
        cases = [r['case'] for r,d in zip(table,delta) if d < -1]
        assert prior[pair]['drops'] == cases
        result[pair] = cases
    return result


def check(year, title, run, shared):
    folder = local(year,title)
    server = root(year)/('2026-12-16-stage0-'+run)
    count = review(folder, server)
    p, agg, probe = [read(folder/file) for file in ('protocol.json','summary.json','probe.json')]
    man = val(year)
    ids = man['splits']['val']
    n = len(ids)
    assert ids == p['cases'] == p['val'] == p['timed'] and man['sha256'] == p['manifest']
    assert p['registration'] == sha(folder/'registration.txt')
    assert p['grid'] == [[z,x,y] for z in [0,27] for x in [0,64,112] for y in [0,64,112]]
    sources(p['files'])
    sources(probe['files'])
    for key,suffix in [('original','baseline'),('A','lightweight-decoder2')]:
        if key in p:
            assert p[key]['epoch'] == 100
            assert sha(RESULTS/f'brats{year}/segmamba-{suffix}/best.pth') == p[key]['sha256']
    arms = p['methods']
    timing, table, changes, features = [rows(folder/file) for file in ('timing.csv','paired.csv','changes.csv','probe.csv')]
    assert [r['case'] for r in table] == [r['case'] for r in changes] == ids
    if year == 2021:
        assert sorted(r['case'] for r in table if int(r['overlap'])) == sorted(v for u,v in shared)
    repeated = ids[::7] if year == 2020 else (ids[::12] if run=='transfer' else ids[::11][:16])
    assert repeated == p['repeated']
    start = (0,1,5,2,4,3) if year == 2020 else (0,1,3,2)
    idx = 0
    for i,case in enumerate(ids):
        rec,score = [read(server/name/(case+'.json')) for name in ['runs','scores']]
        first = [arms[(i+j)%len(arms)] for j in start]
        assert rec['case'] == score['case'] == case
        assert rec['orders'] == ([first, first[::-1]] if case in repeated else [first])
        assert rec['repeat_diff'] == (dict.fromkeys(arms,0) if case in repeated else {})
        assert not any(rec.get('replay',{}).values())
        assert score['max_hd95_error'] < 1e-7
        for trial,r in enumerate(rec['runs'],1):
            assert list(r) == rec['orders'][trial-1]
            for pos,(arm,t) in enumerate(r.items(),1):
                a = timing[idx]
                idx += 1
                assert [a['case'],a['method'],int(a['round']),int(a['position'])] == [case,arm,trial,pos]
                assert all(float(a[k])==v for k,v in t.items())
        for arm,values in score['scores'].items():
            assert sha(server/arm/(case+'.nii.gz')) == score['masks_sha256'][arm]
            assert all(float(table[i][arm+'_'+k]) == v for k,v in values.items())
            for region in ['WT','TC','ET']:
                tp,target,pred = [values[region+'_'+f] for f in ['tp','target','voxels']]
                dice = 200*tp/(target+pred) if target+pred else 100
                assert abs(dice-values[region+'_dice']) < 1e-9
                if not target or not pred:
                    expected = np.linalg.norm([240,240,155]) if target+pred else 0
                    assert abs(expected-values[region+'_hd95_mm']) < 1e-7
            for metric in ['dice','hd95_mm']:
                assert abs(values['macro_'+metric]-sum(values[r+'_'+metric] for r in ['WT','TC','ET'])/3) < 1e-9
        for pair,change in score['changes'].items():
            assert all(int(changes[i][pair+'_'+k]) == v for k,v in change.items())
    assert idx == len(timing) == (n+len(repeated))*len(arms)
    result = dict(files=count, review_sha256=sha(folder/'review.sha256'), n=n, device=p['uuid'],
                  timings=idx, reverse_matches=len(repeated)*len(arms), mask_fingerprints=n*len(arms))
    if 'A' in p:
        result['A_parameter_reduction_pct'] = 100*(1-p['A']['parameters']/p['original']['parameters'])
        if 'stage0_parameters' in p:
            result['A_stage0_parameter_share_pct'] = 100*p['stage0_parameters']['parameters']/p['A']['parameters']
    result['probe_patients'] = len(probe['patients'])
    assert probe['patients'] == (ids[::7] if year==2020 else ids[::12])
    result['probe_update_pct'] = {}
    for parent,stats in probe['summary'].items():
        patients = []
        for case in probe['patients']:
            x = [r for r in features if r['case']==case and r['parent']==parent]
            assert [int(r['window']) for r in x] == list(range(18))
            patients.append(np.median(series(x,'update')))
        equal(patients,stats['update']['patients'])
        equal(np.median(patients),stats['update']['median'])
        result['probe_update_pct'][parent] = 100*np.median(patients)
    draw = np.random.default_rng(42).integers(0,n,(10000,n))
    def ci(x, f):
        return np.quantile(f(x[draw], axis=1),[.025,.975]).tolist()
    times, risks = {}, {}
    levels = agg['time']['first']['levels']
    metrics = [region+'_'+f for region in ['macro','WT','TC','ET'] for f in ['dice','hd95_mm']]
    for arm in arms:
        one = [z for z in timing if z['method']==arm and z['round']=='1']
        assert [z['case'] for z in one] == ids
        sec = times[arm] = series(one,'seconds')
        equal([np.median(sec),np.quantile(sec,.9),sec.sum(),max(series(one,'peak'))/2**30],
              [levels[arm][k] for k in ['median','p90','total','peak_gib']])
        z = agg['all']['levels'][arm]
        equal([series(table,arm+'_'+k).mean() for k in metrics],[z[k] for k in metrics])
        gt,pred,tp = [series(table,arm+'_ET_'+k) for k in ['target','voxels','tp']]
        risk = dict(empty=(gt>0)&(pred==0),nonempty_zero=(gt>0)&(pred>0)&(tp==0),fp_cases=(gt==0)&(pred>0))
        for key,mask in risk.items():
            assert z[key] == np.array(ids)[mask].tolist()
        assert z['fp_voxels'] == sum(pred[gt==0])
        risks[arm] = {key:int(mask.sum()) for key,mask in risk.items()}
    result['ET_counts'] = risks
    result['pairs'] = {}
    for pair,record in agg['all']['pairs'].items():
        a,b = pair.split('-')
        time = agg['time']['first']['pairs'][pair]
        speed = 100*(1-times[a]/times[b])
        equal(np.median(speed), time['median'])
        equal(ci(speed,np.median),time['ci95'])
        diffs = {k:series(table,a+'_'+k)-series(table,b+'_'+k) for k in metrics}
        for key,x in diffs.items():
            equal(x.mean(),record[key]['mean'])
            equal(ci(x,np.mean),record[key]['ci95'])
        losses = np.array(ids)[diffs['macro_dice'] < -1].tolist()
        assert losses == record['drops']
        out = dict(macro_dice_pp=diffs['macro_dice'].mean(),macro_hd95_mm=diffs['macro_hd95_mm'].mean(),
                   paired_saving_pct=np.median(speed),drops_gt_1pp=len(losses))
        if 'gates' in agg['criteria'].get(pair,{}):
            overall = pair in ['AB-O','AI-O']
            gates = dict(speed=bool(np.median(speed) >= (20 if overall else 10)),
                         total=bool(sum(times[a])<sum(times[b])),p90=levels[a]['p90']<=levels[b]['p90'],
                         peak=levels[a]['peak_gib']<=levels[b]['peak_gib']+.25)
            if overall:
                gates['parameters'] = result['A_parameter_reduction_pct'] >= 30
            for key,x in diffs.items():
                gates[key.replace('_mm','')] = bool(x.mean()>=-.5 if key.endswith('dice') else x.mean()<=(.25 if key.startswith('macro') else .5))
            gates.update({k:risks[a][k]<=risks[b][k] for k in risks[a]})
            assert gates == agg['criteria'][pair]['gates']
            assert all(gates.values()) == agg['criteria'][pair]['passed']
            out['failed_gates'] = sorted(k for k,v in gates.items() if not v)
        result['pairs'][pair] = out
    if year == 2021:
        p4,skip,parent = ('P4','I','G') if run=='transfer' else ('AB','AI','A')
        saved = series(changes,skip+'-'+parent+'_changed') - series(changes,p4+'-'+parent+'_changed')
        k = p4+'-'+skip
        fewer = ci(saved,np.median)
        equal(fewer,agg['fidelity']['savings'][k]['saved']['ci95'])
        adv = agg['all']['pairs'][k]
        assert fewer[0]>0 and adv['macro_dice']['ci95'][0]<=0 and adv['macro_hd95_mm']['ci95'][1]>=0
        assert not agg['criteria'][k]['quality_advantage']
        result['P4_fewer_changes_median_ci95'] = fewer
        result['skip_vs_P4_saving_pct'] = np.median(100*(1-times[skip]/times[p4]))
        result['reverse_patient_first_arms'] = {a:sum(first==a for first in [arms[ids.index(c)%4] for c in repeated]) for a in arms}
    return result


def main():
    shared = overlap()
    data = dict(script_sha256=sha(Path(__file__)), overlap=shared, historical_ablation=historical_ablation(),
                A_2020_drops_gt_1pp=skip_2020())
    for year,title,run in [(2020,'原版权重迁移与组合验证','transfer'),(2021,'首级共享更新与跳层验证','transfer'),
                           (2021,'轻量模型组合与跳层验证','light')]:
        data[local(year,title).name] = check(year,title,run,shared)
    print(json.dumps(data,indent=2,ensure_ascii=False))


if __name__ == '__main__':
    main()
