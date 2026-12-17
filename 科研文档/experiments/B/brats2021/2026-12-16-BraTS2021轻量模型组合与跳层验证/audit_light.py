"""CPU audit of four frozen BraTS2021 validation arms, from raw logs, labels and masks."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import monotonic, sleep

import nibabel as nib
import numpy as np
from scipy.spatial import KDTree

HERE = Path(__file__).resolve().parent
ARCHIVE = Path('results/brats2021/analysis')
HIST = ARCHIVE/'2026-12-05-lightweight-decoder2/accuracy/validation'
OLD = ARCHIVE/'2026-12-16-stage0-transfer'
LIGHT = Path('results/brats2021/segmamba-lightweight-decoder2/best.pth')
LIGHT_SHA = 'a7a97e91cf43ba87caaf80f3c397efcf385d39824f6cdedfd153f0ad5f611ed8'
DATA = Path('../datasets/BraTS2021')
CACHE = Path('../datasets/cache/BraTS2021')
WEIGHT = Path('results/brats2021/segmamba-baseline/best.pth')
SPLIT = 'a27e07f4fb5a1290ee0c4542c21993249afc73d399cb43d67e83fdb648ac1def'
SHA = '56c3866c00d97f768d815fabbb9c87e82c5ab6088545dde0790ee865910a3882'
REG = 'bfd285e241b6afe70a7180d1fe9dbbdd6294729c8014176b6d49fe886c4dca0b'
ARMS = ['O','A','AB','AI']
KEYS = ('AB-A','AI-A','AB-AI','A-O','AB-O','AI-O')
REGIONS = ('WT','TC','ET')
METRICS = ('dice','hd95_mm')
FIELDS = [r+'_'+f for r in ('macro',)+REGIONS for f in METRICS]
RISKS = ('empty','nonempty_zero','fp_cases')
SHAPE = (240,240,155)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as fp:
        for data in iter(lambda:fp.read(2**20), b''):
            digest.update(data)
    return digest.hexdigest()


def check_setup(root):
    manifest = read(DATA/'split_seed42.json')
    digest = manifest.pop('sha256')
    assert hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()==digest==SPLIT
    ids = manifest['splits']['val']
    assert ids==sorted(set(ids)) and len(ids)==187 and manifest['seed']==42
    meta = read(root/'protocol.json')
    assert meta['manifest']==SPLIT and meta['split']=='val' and meta['methods']==ARMS
    assert ids==meta['cases']==meta['timed']==meta['val'] and meta['repeated']==ids[::11][:16]
    assert meta['warmup']==1 and meta['threads']==4
    assert meta['grid']==[[z,x,y] for z in (0,27) for x in (0,64,112) for y in (0,64,112)]
    assert sha(HERE/'registration.txt')==REG==meta['registration']
    sources = {Path(path).resolve():h for path,h in meta['files'].items()}
    for path,h in sources.items():
        assert sha(path)==h, path
    assert {HERE/k for k in ('infer_light.py','registration.txt','groups.json')} <= set(sources)
    assert meta['resident']=='one full parent on GPU per arm, O for O and complete A for A/AB/AI'
    assert meta['util']==0 and sum(int(s.split(',')[1].split()[0]) for s in meta['initial'].splitlines())<1024
    prior = read(OLD/'protocol.json')
    for field in ['original','cases','manifest','split','grid','scope','threads','warmup']:
        assert prior[field]==meta[field],field
    for path,h in prior['files'].items():
        if Path(path).name!='registration.txt':
            assert sources[Path(path).resolve()]==h,path
    ck = meta['original']
    assert ck['epoch']==100 and ck['optimizer_updates']==0 and ck['parent_loaded_strictly']
    assert sha(WEIGHT)==ck['sha256']==SHA and Path(ck['path']).resolve()==WEIGHT.resolve()
    config = ck['config']
    assert config['manifest_sha256']==SPLIT and config['seed']==42 and not any(config['modules'].values())
    assert config['patch_size']==[128]*3 and config['batch_size']==1 and not config['smoke']
    assert ck['parameters']==67416196 and ck['state_bytes']==269664784
    light = meta['A']
    assert sha(LIGHT)==light['sha256']==LIGHT_SHA and Path(light['path']).resolve()==LIGHT.resolve()
    assert light['epoch']==100 and light['optimizer_updates']==0 and light['parent_loaded_strictly']
    cfg = light['config']
    assert cfg['seed']==42 and cfg['manifest_sha256']==SPLIT and not cfg['smoke']
    assert cfg['patch_size']==[128]*3 and cfg['batch_size']==1
    enabled = {name for name,value in cfg['modules'].items() if value}
    assert enabled=={'lightweight_decoder2','encoder5_projection_bypass'}
    surgery = light['surgery']
    assert surgery['optimizer_updates']==0 and surgery['parent_loaded_strictly']
    assert surgery['parameters_before']==67215172 and surgery['parameters_after']==43327300
    assert surgery['parameters_before']-surgery['parameters_after']==23887872
    assert surgery['retained_state_keys_exact']==288
    assert light['parameters']==43327300 and light['state_bytes']==173309200
    for a,count in zip(ARMS,(67416196,43327300,43327300,43264324)):
        assert meta['variants'][a]==dict(parameters=count,state_bytes=4*count)
    assert meta['stage0_parameters']==dict(parameters=62976,state_bytes=251904)
    helpers = {'score_light.py':HERE/'score_light.py', 'data.py':Path('../common/brats2021/data.py'),
               'shared_data.py':Path('../common/brats2020/data.py'),
               'metrics.py':Path('../common/brats2020/metrics.py'), 'protocol.json':root/'protocol.json',
               'history_protocol.json':OLD/'protocol.json',
               'history_summary.json':HIST/'summary.json','history_per_patient.csv':HIST/'per_patient.csv'}
    return manifest,meta,{k:sha(p) for k,p in helpers.items()}


def check_groups(ids):
    overlap = HERE.parent.parent/'brats2020/2026-12-15-BraTS2020预测熵跨年复核/overlap/summary.json'
    assert sha(overlap)=='74709185a9ca9d7fabef4a8180d497194d12799fdfa91b7adee0bc10686ca91b'
    shared = {c for _,c in read(overlap)['exact_cases']}
    assert len(shared)==7 and shared<set(ids)
    with (ARCHIVE/'2026-12-15-window-budget/paired_patients.csv').open() as stream:
        previous = {row['patient_id']:row for row in csv.DictReader(stream)}
    assert list(previous)==ids
    positive = [c for c in ids if int(previous[c]['orig_ET_target_voxels'])>0]
    small = sorted(positive,key=lambda c:int(previous[c]['orig_ET_target_voxels']))[:90]
    low = sorted(ids,key=lambda c:float(previous[c]['orig_TC_dice']))[:37]
    groups = read(HERE/'groups.json')
    for name,h in groups['files'].items():
        assert sha(Path(name))==h,name
    assert groups['manifest']==SPLIT and groups['val']==ids and groups['repeated']==ids[::11][:16]
    assert groups['overlap']==sorted(shared)
    assert groups['without_overlap']==[c for c in ids if c not in shared]
    assert len(positive)==181 and groups['positive']==positive
    assert groups['small']==sorted(small) and groups['low']==sorted(low)
    assert sorted(small)==sorted(read(ARCHIVE/'2026-12-05-lightweight-decoder2/val_statistics.json')['small_et_ids'])
    assert sorted(low)==sorted(read(ARCHIVE/'2026-12-11-tc-wt-margin/protocol.json')['low_tc'])
    hist = read(HIST/'summary.json')
    assert hist['split']=='val' and hist['manifest_sha256']==SPLIT and hist['n_patients']==187
    assert not hist['smoke_checkpoint'] and not hist['partial_evaluation']
    assert hist['checkpoint']['epoch']==100 and hist['checkpoint']['sha256']==LIGHT_SHA
    assert hist['surgery']['optimizer_updates']==0 and hist['efficiency']['parameters']==43327300
    with (HIST/'per_patient.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r['patient_id'] for r in rows]==ids
    for row in rows:
        c = row['patient_id']
        assert int(row['ET_target_voxels'])==int(previous[c]['orig_ET_target_voxels'])
    return groups,dict(zip(ids,rows))


def check_run(log,c,i):
    first = [ARMS[(i+j)%4] for j in (0,1,3,2)]
    repeat = i%11==0 and i//11<16
    expected = [first,first[::-1]] if repeat else [first]
    assert log['case']==c and log['orders']==expected and len(log['runs'])==len(expected)
    assert log['repeat_diff']==({a:0 for a in ARMS} if repeat else {}),c
    for trial,order in zip(log['runs'],expected):
        assert list(trial)==order
        for r in trial.values():
            assert 0<r['seconds']<np.inf and 0<r['peak']<=r['reserved']


def binary(v,r):
    if r=='WT':
        return v!=0
    if r=='TC':
        return (v==1)|(v==4)
    return v==4


def mask(path,expected):
    assert sha(path)==expected,path
    im = nib.load(path)
    assert im.shape==SHAPE and tuple(im.header.get_zooms())==(1,1,1)
    assert im.header.get_xyzt_units()[0]=='mm'
    assert np.allclose(im.affine[:3,:3].T@im.affine[:3,:3],np.eye(3),atol=1e-4)
    return np.asarray(im.dataobj)


def surface_points(volume):
    # Six-neighbor shell using shifted slices, outside voxels are background.
    padded = np.pad(volume,1)
    interior = volume.copy()
    for axis in range(3):
        for offset in (0,2):
            index = [slice(1,-1)]*3
            index[axis] = slice(offset,offset+volume.shape[axis])
            interior &= padded[tuple(index)]
    return np.argwhere(volume & ~interior)


def boundary_check(y,pred,s,reported_sd,r):
    truth_points = surface_points(binary(y,r))
    pred_points = surface_points(binary(pred,r))
    # Validation geometry is 1 mm isotropic and checked on every mask.
    if len(truth_points) and len(pred_points):
        distances = np.r_[KDTree(truth_points).query(pred_points)[0],
                          KDTree(pred_points).query(truth_points)[0]]
        hd = float(np.quantile(distances,.95))
        sd = 100.*np.count_nonzero(distances<=2.)/len(distances)
        assert abs(sd-reported_sd)<1e-10
    elif len(truth_points) or len(pred_points):
        hd = float(np.linalg.norm(SHAPE))
        assert reported_sd==0.
    else:
        hd = 0.
        assert reported_sd is None
    error = abs(hd-s[r+'_hd95_mm'])
    assert error<1e-7
    return error


def check_score(root,c,case,record,sources,previous):
    """Recount directly in the union foreground, independently of the original scorer."""
    assert record['sources']==sources and record['case']==c and set(record['scores'])==set(ARMS)
    assert 0<=record['max_hd95_error']<1e-7
    assert sha(CACHE/c/'label.npy')==record['gt_sha256']
    assert sha(CACHE/c/'image.npy')==record['cache_image_sha256']
    gt = mask(DATA/case['label'],record['raw_gt_sha256'])
    assert np.array_equal(gt,np.load(CACHE/c/'label.npy',mmap_mode='r').transpose(1,2,0))
    filename = c+'.nii.gz'
    preds = {a:mask(root/a/filename,record['masks_sha256'][a]) for a in ARMS}
    historical = record['history']
    past = historical['O']
    old = mask(OLD/'G'/filename,past['sha256'])
    prior_path = OLD/'scores'/(c+'.json')
    assert sha(prior_path)==past['score_sha256']
    prior = read(prior_path)
    assert prior['case']==c and prior['masks_sha256']['G']==past['sha256']
    for k in ('gt_sha256','raw_gt_sha256','cache_image_sha256'):
        assert prior[k]==record[k],(c,k)
    different = old!=preds['O']
    assert np.count_nonzero(different)==past['changed']
    assert np.count_nonzero(different & (preds['O']==gt))==past['corrected']
    assert np.count_nonzero(different & (old==gt))==past['damaged']
    assert past['changed']==past['damaged']+past['corrected']+past['both_wrong']
    light = {}
    for f in METRICS:
        for r in REGIONS:
            key = r+'_'+f
            light[key] = float(previous[key])*(100 if f=='dice' else 1)
        light['macro_'+f] = sum(light[r+'_'+f] for r in REGIONS)/3
    for arm,ref in [('A',light),('O',prior['scores']['G'])]:
        assert set(historical[arm]['delta'])==set(FIELDS)
        for f in FIELDS:
            assert abs(record['scores'][arm][f]-ref[f]-historical[arm]['delta'][f])<1.e-10
    assert record['scores']['A']['ET_voxels']-int(previous['ET_prediction_voxels'])==historical['A']['ET_voxels_delta']
    active = gt>0
    for p in preds.values():
        active |= p>0
    loc = np.nonzero(active)
    box = tuple(slice(k.min(),k.max()+1) for k in loc)
    y = gt[box]
    x = {a:p[box] for a,p in preds.items()}
    max_error = 0.
    assert int(previous['ET_target_voxels'])==np.count_nonzero(y==4)
    for vec in [y,*x.values()]:
        assert set(np.unique(vec))<={0,1,2,4}
    for a in ARMS:
        s = record['scores'][a]
        assert s['target']==s['ET_target']
        for r in REGIONS:
            pred,truth = binary(x[a],r),binary(y,r)
            n = np.count_nonzero(pred)
            t = np.count_nonzero(truth)
            tp = np.count_nonzero(pred & truth)
            assert (n,t,tp)==tuple(s[r+'_'+k] for k in ('voxels','target','tp'))
            dice = 200.*tp/(n+t) if n+t else 100.
            assert abs(dice-s[r+'_dice'])<1e-10
            max_error = max(max_error,boundary_check(y,x[a],s,record['surfaces'][a+'_'+r],r))
        for m in METRICS:
            assert abs(sum(s[r+'_'+m] for r in REGIONS)/3-s['macro_'+m])<1e-10
    for k in KEYS:
        a,b = k.split('-')
        diff = x[a]!=x[b]
        n = int(np.count_nonzero(diff))
        good = int(np.count_nonzero(diff & (x[a]==y)))
        bad = int(np.count_nonzero(diff & (x[b]==y)))
        assert record['changes'][k]==dict(changed=n,corrected=good,damaged=bad,both_wrong=n-good-bad)
    return max_error


def ci(x,func=np.mean):
    # Reinitialize the generator for each endpoint, preserving the manifest order.
    rng = np.random.default_rng(42)
    samples = rng.choice(x,size=(10000,len(x)),replace=True)
    return np.quantile(func(samples,axis=1),[.025,.975]).tolist()


def med(x):
    return dict(median=float(np.median(x)),ci95=ci(x,np.median),
                positive=int((x>0).sum()),zero=int((x==0).sum()),negative=int((x<0).sum()))


def stats(x,dice):
    sign = x if dice else -x
    loo = [float(np.delete(x,i).mean()) for i in range(len(x))]
    return dict(mean=float(x.mean()),median=float(np.median(x)),ci95=ci(x),
                better=int((sign>0).sum()),tied=int((sign==0).sum()),worse=int((sign<0).sum()),
                loo_range=[min(loo),max(loo)])


def aggregate(ids,logs,scores):
    def col(a,f):
        return np.asarray([scores[c]['scores'][a][f] for c in ids])
    times,levels,pairs = {},{},{}
    for a in ARMS:
        raw = [logs[c]['runs'][0][a] for c in ids]
        times[a] = seconds = np.asarray([r['seconds'] for r in raw])
        positive = col(a,'target')>0
        n,tp = col(a,'ET_voxels'),col(a,'ET_tp')
        levels[a] = {f:float(col(a,f).mean()) for f in FIELDS}
        levels[a].update(recall_lt_10=int((positive & (10*tp<col(a,'target'))).sum()),
                         recall_lt_1=int((positive & (100*tp<col(a,'target'))).sum()),
                         empty=int((positive & (n==0)).sum()),
                         nonempty_zero=int((positive & (n>0) & (tp==0)).sum()),
                         fp_cases=int((~positive & (n>0)).sum()),fp_voxels=int(n[~positive].sum()),
                         median=float(np.median(seconds)),p90=float(np.quantile(seconds,.9)),
                         total=float(seconds.sum()),peak_gib=max(r['peak'] for r in raw)/2**30)
    for key in KEYS:
        a,b = key.split('-')
        diff = {f:col(a,f)-col(b,f) for f in FIELDS}
        p = {f:stats(v,f.endswith('dice')) for f,v in diff.items()}
        p['changes'] = {k:sum(scores[c]['changes'][key][k] for c in ids)
                        for k in ('changed','corrected','damaged','both_wrong')}
        p['drops'] = int((diff['macro_dice'] < -1).sum())
        p['saving'] = med(100*(times[b]-times[a])/times[b])
        p['common'] = {}
        for r in REGIONS:
            keep = (col(a,r+'_target')>0)&(col(a,r+'_voxels')>0)&(col(b,r+'_voxels')>0)
            assert keep.sum()>1
            p['common'][r] = dict(n=int(keep.sum()),**{
                m:stats(diff[r+'_'+m][keep],m=='dice') for m in METRICS})
        pairs[key] = p
    return dict(n=len(ids),levels=levels,pairs=pairs)


def assess(full,distinct,fidelity,reduction,ai_saving):
    levels = full['levels']
    decisions = {}
    quality_pass = {}
    for key in ('AB-A','AI-A','AB-O','AI-O'):
        a,b = key.split('-')
        v,g = levels[a],levels[b]
        delta = full['pairs'][key]
        threshold = 10 if b=='A' else 20
        gates = dict(speed=delta['saving']['median']>=threshold,total=v['total']<g['total'],
                     p90=v['p90']<=g['p90'],peak=v['peak_gib']-g['peak_gib']<=.25)
        if b=='O':
            # Both interventions retain the full lightweight model on the device.
            gates['parameters'] = reduction>=30
        quality = {}
        for r in ('macro',)+REGIONS:
            quality[r+'_dice'] = delta[r+'_dice']['mean']>=-.50
            quality[r+'_hd95'] = delta[r+'_hd95_mm']['mean']<=(.25 if r=='macro' else .5)
        for f in RISKS:
            quality[f] = v[f]<=g[f]
        quality_pass[key] = all(quality.values())
        gates.update(quality)
        decisions[key] = dict(passed=all(gates.values()),gates=gates,
                              old_hd95=delta['macro_hd95_mm']['mean']<=0)
    p = full['pairs']['AB-AI']
    d,h = p['macro_dice'],p['macro_hd95_mm']
    sub = distinct['pairs']['AB-AI']
    safe = all(levels['AB'][f]<=levels['AI'][f] for f in RISKS)
    dice = (d['ci95'][0]>0 and h['mean']<=0 and safe and d['loo_range'][0]>=0
            and sub['macro_dice']['mean']>0)
    hd = (h['ci95'][1]<0 and d['mean']>=0 and safe and h['loo_range'][1]<=0
          and sub['macro_hd95_mm']['mean']<0)
    decisions['AB-AI'] = dict(fewer_changes=fidelity['AB-AI']['ci95'][0]>0,et_safe=safe,
                              dice_advantage=dice,hd95_advantage=hd,quality_advantage=hd or dice)
    ab,ai = decisions['AB-A']['passed'],decisions['AI-A']['passed']
    necessary = ab and not quality_pass['AI-A']
    prefer_ai = ai and (not ab or ai_saving['median']>0)
    return decisions,necessary,prefer_ai


def timings(ids,logs):
    repeated = ids[::11][:16]
    assert len(repeated)==16
    starts = [logs[c]['orders'][0][0] for c in repeated]
    counts = {a:starts.count(a) for a in ARMS}
    assert set(counts.values())=={4}
    first = np.array([[logs[c]['runs'][0][a]['seconds'] for a in ARMS] for c in ids])
    reverse = np.array([[logs[c]['runs'][1][a]['seconds'] for a in ARMS] for c in repeated])
    def summary(t):
        values = dict(zip(ARMS,t.T))
        result = {}
        for key in KEYS:
            a,b = key.split('-')
            result[key] = float(np.median(100*(1-values[a]/values[b])))
        return result
    return dict(repeat_starts=counts,repeat_first=summary(first[::11][:16]),repeat_reverse=summary(reverse),
                repeat_mean=summary((reverse+first[::11][:16])/2),
                by_start={a:dict(n=len(ids[i::4]),saving=summary(first[i::4])) for i,a in enumerate(ARMS)})


def main(root,follow):
    if not __debug__:
        raise RuntimeError('Use Python without -O to preserve the audit checks.')
    assert root.resolve()==(ARCHIVE/'2026-12-16-stage0-light').resolve()
    start = monotonic()
    while follow and not (root/'protocol.json').is_file():
        if monotonic()-start>1800:
            raise RuntimeError('Missing protocol.json')
        sleep(2)
    manifest,meta,sources = check_setup(root)
    ids = manifest['splits']['val']
    groups,previous = check_groups(ids)
    print('Registered validation cohort, both weight files and protocol verified.',flush=True)
    logs,scores,checksums = {},{},{}
    max_error = 0.
    for i,c in enumerate(ids):
        ready = root/'scores'/(c+'.json')
        limit = monotonic()+600
        while follow and not ready.exists():
            if monotonic()>=limit:
                raise RuntimeError('Timed out waiting for '+str(ready))
            sleep(2)
        run = root/'runs'/(c+'.json')
        logs[c],scores[c] = read(run),read(ready)
        check_run(logs[c],c,i)
        error = check_score(root,c,manifest['cases'][c],scores[c],sources,previous[c])
        max_error = max(max_error,error)
        checksums.update({run:sha(run),ready:sha(ready)})
        if i==0 or (i+1)%25==0:
            print('Checked',i+1,c,flush=True)
    done = read(root/'complete.json')
    assert done['cases']==187 and done['timings']==812
    assert all(sha(p)==h for p,h in checksums.items())
    for folder in ('runs','scores'):
        assert {p.stem for p in (root/folder).glob('*.json')}==set(ids)
    for a in ARMS:
        assert {p.name[:-7] for p in (root/a).glob('*.nii.gz')}==set(ids)
    assert check_setup(root)[2]==sources
    assert sum(len(logs[c]['runs'])*4 for c in ids)==812
    assert sum(len(logs[c]['repeat_diff']) for c in ids)==64
    full = aggregate(ids,logs,scores)
    distinct = aggregate(groups['without_overlap'],logs,scores)
    changed = np.array([scores[c]['changes']['AI-A']['changed']-
                        scores[c]['changes']['AB-A']['changed'] for c in ids])
    fidelity = {'AB-AI':med(changed)}
    ai_saving = med(np.array([100*(1-logs[c]['runs'][0]['AI']['seconds']/
                                   logs[c]['runs'][0]['AB']['seconds']) for c in ids]))
    reduction = 100*(1-meta['A']['parameters']/meta['original']['parameters'])
    decisions,necessary,prefer_ai = assess(full,distinct,fidelity,reduction,ai_saving)
    history = {a:dict(max_abs={f:max(abs(scores[c]['history'][a]['delta'][f]) for c in ids)
                               for f in FIELDS}) for a in ('O','A')}
    history['O']['changed_cases'] = sum(scores[c]['history']['O']['changed']!=0 for c in ids)
    history['O']['changed_voxels'] = sum(scores[c]['history']['O']['changed'] for c in ids)
    history['A']['changed_ET_volume_cases'] = sum(scores[c]['history']['A']['ET_voxels_delta']!=0 for c in ids)
    prior = read(OLD/'protocol.json')
    history['O']['environment_matches'] = {k:meta[k]==prior[k] for k in
                                           ('gpu','uuid','python','driver','torch','cuda','cudnn','monai')}
    result = dict(all=full,distinct=distinct,fidelity=fidelity,criteria=decisions,
                  necessary=necessary,prefer_AI=prefer_ai,ai_vs_ab_saving=ai_saving,
                  history=history,parameter_reduction_percent=reduction,
                  n_timing=812,repeat_matches=64,n_hd95=2244,
                  max_hd95_error=max_error,scoring_max_error=max(s['max_hd95_error'] for s in scores.values()),
                  timing_details=timings(ids,logs),snapshot_values=sorted({
                      logs[c][key] for c in ids for key in ('before','after')}),
                  verified_masks=len(ids)*4,verified_changes=len(ids)*len(KEYS),
                  script=sha(Path(__file__)),registration=REG,checkpoint={'O':SHA,'A':LIGHT_SHA},manifest=SPLIT,
                  files_checked=len(meta['files']),score_sources=sources,groups_sha256=sha(HERE/'groups.json'),
                  records_sha256=hashlib.sha256(''.join(checksums.values()).encode()).hexdigest())
    dest = root/'audit.json'
    dest.write_text(json.dumps(result,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
    print('Audited 187 patients.',decisions,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path,nargs='?',default=ARCHIVE/'2026-12-16-stage0-light')
    parser.add_argument('--follow',action='store_true')
    args = parser.parse_args()
    main(args.root,args.follow)
