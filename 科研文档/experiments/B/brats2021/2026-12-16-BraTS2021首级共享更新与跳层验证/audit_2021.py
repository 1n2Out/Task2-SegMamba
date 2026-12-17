"""Independent validation-only audit from raw logs, labels and masks. Run in SegMamba."""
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
HIST = ARCHIVE/'2026-12-08-boundary-pilot/segmamba-baseline-val'
DATA = Path('../datasets/BraTS2021')
CACHE = Path('../datasets/cache/BraTS2021')
WEIGHT = Path('results/brats2021/segmamba-baseline/best.pth')
SPLIT = 'a27e07f4fb5a1290ee0c4542c21993249afc73d399cb43d67e83fdb648ac1def'
SHA = '56c3866c00d97f768d815fabbb9c87e82c5ab6088545dde0790ee865910a3882'
REG = '31312f807fc3424b6fa0f318d611b159da43b644e2efd41dc7fe0ef06073347e'
ARMS = ['G','P4','D4','I']
KEYS = ('P4-G','P4-D4','P4-I','D4-G','I-G','D4-I')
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
    assert ids==meta['cases']==meta['timed']==meta['val'] and meta['repeated']==ids[::12]
    assert meta['warmup']==1 and meta['threads']==4
    assert meta['grid']==[[z,x,y] for z in (0,27) for x in (0,64,112) for y in (0,64,112)]
    assert sha(HERE/'registration.txt')==REG==meta['registration']
    sources = {Path(path).resolve():h for path,h in meta['files'].items()}
    for path,h in sources.items():
        assert sha(path)==h, path
    assert HERE/'infer_2021.py' in sources and HERE/'registration.txt' in sources
    ck = meta['original']
    assert ck['epoch']==100 and ck['optimizer_updates']==0 and ck['parent_loaded_strictly']
    assert sha(WEIGHT)==ck['sha256']==SHA and Path(ck['path']).resolve()==WEIGHT.resolve()
    config = ck['config']
    assert config['manifest_sha256']==SPLIT and config['seed']==42 and not any(config['modules'].values())
    assert config['patch_size']==[128]*3 and config['batch_size']==1 and not config['smoke']
    assert ck['parameters']==67416196 and ck['state_bytes']==269664784
    for a in ARMS:
        count = 67416196-(62976 if a=='I' else 0)
        assert meta['variants'][a]==dict(parameters=count,state_bytes=4*count)
    assert meta['stage0_parameters']==dict(parameters=62976,state_bytes=251904)
    helpers = {'score_2021.py':HERE/'score_2021.py', 'data.py':Path('../common/brats2021/data.py'),
               'shared_data.py':Path('../common/brats2020/data.py'),
               'metrics.py':Path('../common/brats2020/metrics.py'), 'protocol.json':root/'protocol.json',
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
    assert groups['manifest']==SPLIT and groups['val']==ids and groups['repeated']==ids[::12]
    assert groups['overlap']==sorted(shared)
    assert groups['without_overlap']==[c for c in ids if c not in shared]
    assert len(positive)==181 and groups['positive']==positive
    assert groups['small']==sorted(small) and groups['low']==sorted(low)
    assert sorted(small)==sorted(read(ARCHIVE/'2026-12-05-lightweight-decoder2/val_statistics.json')['small_et_ids'])
    assert sorted(low)==sorted(read(ARCHIVE/'2026-12-11-tc-wt-margin/protocol.json')['low_tc'])
    return groups,previous


def check_run(log,c,i):
    first = [ARMS[(i+j)%4] for j in (0,1,3,2)]
    expected = [first,first[::-1]] if i%12==0 else [first]
    assert log['case']==c and log['orders']==expected and len(log['runs'])==len(expected)
    assert log['repeat_diff']==({a:0 for a in ARMS} if i%12==0 else {}),c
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
    old = mask(HIST/'predictions'/filename,historical['sha256'])
    assert np.count_nonzero(old!=preds['G'])==historical['changed']
    assert np.count_nonzero((old!=preds['G'])&(old==preds['P4']))==historical['shared_with_P4']
    active = gt>0
    for p in preds.values():
        active |= p>0
    loc = np.nonzero(active)
    box = tuple(slice(k.min(),k.max()+1) for k in loc)
    y = gt[box]
    x = {a:p[box] for a,p in preds.items()}
    max_error = 0.
    assert int(previous['orig_ET_target_voxels'])==np.count_nonzero(y==4)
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
        levels[a].update(empty=int((positive & (n==0)).sum()),
                         nonempty_zero=int((positive & (n>0) & (tp==0)).sum()),
                         fp_cases=int((~positive & (n>0)).sum()),fp_voxels=int(n[~positive].sum()),
                         median=float(np.median(seconds)),p90=float(np.quantile(seconds,.9)),
                         total=float(seconds.sum()),peak_gib=max(r['peak'] for r in raw)/2**30)
    for key in KEYS:
        a,b = key.split('-')
        diff = {f:col(a,f)-col(b,f) for f in FIELDS}
        p = {f:stats(v,f.endswith('dice')) for f,v in diff.items()}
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


def assess(full,distinct,fidelity):
    levels = full['levels']
    decisions = {}
    for a in ARMS[1:]:
        key = a+'-G'
        v,g = levels[a],levels['G']
        delta = full['pairs'][key]
        gates = dict(speed=delta['saving']['median']>=10,total=v['total']<g['total'],
                     p90=v['p90']<=g['p90'],peak=v['peak_gib']-g['peak_gib']<=.25)
        for r in ('macro',)+REGIONS:
            gates[r+'_dice'] = delta[r+'_dice']['mean']>=-.50
            gates[r+'_hd95'] = delta[r+'_hd95_mm']['mean']<=(.25 if r=='macro' else .5)
        for f in RISKS:
            gates[f] = v[f]<=g[f]
        decisions[key] = dict(passed=all(gates.values()),gates=gates,
                              old_hd95=delta['macro_hd95_mm']['mean']<=0)
    for k in ('I','D4'):
        key = 'P4-'+k
        p = full['pairs'][key]
        d,h = p['macro_dice'],p['macro_hd95_mm']
        sub = distinct['pairs'][key]
        safe = all(levels['P4'][f]<=levels[k][f] for f in RISKS)
        dice = (d['ci95'][0]>0 and h['mean']<=0 and safe and d['loo_range'][0]>=0
                and sub['macro_dice']['mean']>0)
        hd = (h['ci95'][1]<0 and d['mean']>=0 and safe and h['loo_range'][1]<=0
              and sub['macro_hd95_mm']['mean']<0)
        decisions[key] = dict(fewer_changes=fidelity[key]['ci95'][0]>0,et_safe=safe,
                              dice_advantage=dice,hd95_advantage=hd,quality_advantage=hd or dice)
    return decisions


def timings(ids,logs):
    repeated = ids[::12]
    first = np.array([[logs[c]['runs'][0][a]['seconds'] for a in ARMS] for c in ids])
    reverse = np.array([[logs[c]['runs'][1][a]['seconds'] for a in ARMS] for c in repeated])
    def summary(t):
        values = dict(zip(ARMS,t.T))
        result = {}
        for key in KEYS:
            a,b = key.split('-')
            result[key] = float(np.median(100*(1-values[a]/values[b])))
        return result
    return dict(repeat_first=summary(first[::12]),repeat_reverse=summary(reverse),
                repeat_mean=summary((reverse+first[::12])/2),
                by_start={a:dict(n=len(ids[i::4]),saving=summary(first[i::4])) for i,a in enumerate(ARMS)})


def main(root,follow):
    if not __debug__:
        raise RuntimeError('Use Python without -O to preserve the audit checks.')
    manifest,meta,sources = check_setup(root)
    ids = manifest['splits']['val']
    groups,previous = check_groups(ids)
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
    fidelity = {}
    for k in ('I','D4'):
        x = np.array([scores[c]['changes'][k+'-G']['changed']-
                      scores[c]['changes']['P4-G']['changed'] for c in ids])
        fidelity['P4-'+k] = med(x)
    decisions = assess(full,distinct,fidelity)
    result = dict(all=full,distinct=distinct,fidelity=fidelity,criteria=decisions,
                  n_timing=812,repeat_matches=64,n_hd95=2244,
                  max_hd95_error=max_error,scoring_max_error=max(s['max_hd95_error'] for s in scores.values()),
                  timing_details=timings(ids,logs),snapshot_values=sorted({
                      logs[c][key] for c in ids for key in ('before','after')}),
                  verified_masks=len(ids)*4,verified_changes=len(ids)*len(KEYS),
                  script=sha(Path(__file__)),registration=REG,checkpoint=SHA,manifest=SPLIT,
                  files_checked=len(meta['files']),score_sources=sources,groups_sha256=sha(HERE/'groups.json'),
                  records_sha256=hashlib.sha256(''.join(checksums.values()).encode()).hexdigest())
    dest = root/'audit.json'
    dest.write_text(json.dumps(result,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
    print('Audited 187 patients.',decisions,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--follow',action='store_true')
    args = parser.parse_args()
    main(args.root,args.follow)
