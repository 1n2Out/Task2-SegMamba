"""CPU audit for the four frozen covariance-compression arms on either development split.

Run from the SegMamba root after copying this file alongside registration.txt.
Use --follow --masks-only during scoring, then --summary-only after analyze.py.
No inference, calibration or selection of weights is performed here.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import monotonic, sleep

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
BASE = Path('科研文档/experiments/B')
B20 = BASE/'brats2020'
B21 = BASE/'brats2021'
GROUPS = {
    2020: B20/'2026-12-16-BraTS2020首级四分之一序列验证/paired.csv',
    2021: B21/'2026-12-16-BraTS2021首级共享更新与跳层验证/groups.json',
}
GROUP_HASH = {
    2020: 'd8bb0148396b889418d9bbf3552445b5b30f60a5a169b922fcccfda04358738a',
    2021: '3ebf99a549439f7dc85aab33d3e167bcde9093cafda6eddb0688fed51a8c3c51',
}
SPLIT = {
    2020: '947f8678605903ce2abf686cf93eddfb4a4357d9c6539ddd67f983fddd5d8ca7',
    2021: 'a27e07f4fb5a1290ee0c4542c21993249afc73d399cb43d67e83fdb648ac1def',
}
CHECKPOINT = {
    2020: 'c169a9a70ec315ef1ad2528b53e9da6422b0e46f4409f9d44766c61ec83d047d',
    2021: '56c3866c00d97f768d815fabbb9c87e82c5ab6088545dde0790ee865910a3882',
}
HISTORY = {
    2020: B20/'2026-12-16-BraTS2020原版权重迁移与组合验证/history.csv',
    2021: B21/'2026-12-16-BraTS2021首级共享更新与跳层验证/history.csv',
}
HISTORY_HASH = {
    2020: '0665bb6bfe3fa91448a95a67cb1fa299f81331256f4df7fd2e3a39a2d61876a1',
    2021: '3f98f808f8f576d2a3c9f037e63eeae71da6e1bf61ff84847df448557878ddee',
}
N = {2020:55, 2021:187}
REPEAT_STEP = {2020:7, 2021:11}
ARMS = ['O','V','VP4','VI']
PAIRS = ('V-O','VP4-V','VI-V','VP4-O','VI-O','VI-VP4')
SCREENS = PAIRS[:5]
REGIONS = ('WT','TC','ET')
METRICS = ('dice','hd95_mm')
FIELDS = [r+'_'+m for r in ('macro',)+REGIONS for m in METRICS]
EVENTS = ('empty','nonempty_zero','fp_cases')
SHAPE = (240,240,155)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    obj = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            obj.update(block)
    return obj.hexdigest()


def table(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def check(actual,expected):
    """Expected mappings may be strict subsets. Check all numerical quantities unrounded."""
    if isinstance(expected,dict):
        for k,v in expected.items():
            try:
                check(actual[k],v)
            except AssertionError as exc:
                raise AssertionError((k,exc)) from exc
    elif isinstance(expected,(list,str,int,bool,type(None))):
        assert actual==expected,(actual,expected)
    else:
        assert np.allclose(actual,expected,rtol=0,atol=1e-9),(actual,expected)


def checkpoint(year,orig):
    import torch
    torch.set_num_threads(1)
    expected = Path('results')/('brats'+str(year))/'segmamba-baseline/best.pth'
    assert Path(orig['path']).resolve()==expected.resolve()
    assert sha(expected)==orig['sha256']==CHECKPOINT[year]
    ck = torch.load(expected,map_location='cpu',weights_only=True)
    assert ck['epoch']==orig['epoch']==100 and ck['config']['manifest_sha256']==SPLIT[year]
    state = ck['model']
    assert all(x.dtype==torch.float32 for x in state.values())
    parent = sum(t.numel() for t in state.values())
    compressed = parent
    # The two bias-free Conv3d layers become rank-r spatial and 1x1x1 convolutions.
    for j,rank in enumerate((96,112),1):
        w = state['encoder5.layer.conv%d.conv.weight'%j]
        out_channels = w.shape[0]
        flattened = w[0].numel()
        compressed += rank*(flattened+out_channels)-w.numel()
    assert (parent,compressed)==(67416196,47005828)
    return {k:parent if k=='O' else compressed for k in ARMS}


def mask(path,affine,expected):
    assert sha(path)==expected,path
    img = nib.load(path)
    assert img.shape==SHAPE and tuple(img.header.get_zooms())==(1,1,1)
    assert img.header.get_xyzt_units()[0]=='mm' and np.allclose(img.affine,affine)
    assert np.allclose(img.affine[:3,:3].T @ img.affine[:3,:3],np.eye(3),atol=1e-5)
    return np.asarray(img.dataobj)


def surface(x):
    # Voxel centers adjacent to any foreground-background transition on one axis.
    shell = np.zeros_like(x)
    for axis in range(3):
        edges = np.diff(x,axis=axis,prepend=False,append=False)
        a,b = [slice(None)]*3,[slice(None)]*3
        a[axis],b[axis] = slice(None,-1),slice(1,None)
        shell |= edges[tuple(a)] | edges[tuple(b)]
    return np.argwhere(x & shell)


def boundary(gt,pred):
    if not len(gt) or not len(pred):
        return (0.,None) if len(gt)==len(pred) else (float(np.linalg.norm(SHAPE)),0.)
    # All image geometries checked as orthonormal, in mm. Pool before taking Q95.
    d = np.r_[cKDTree(gt).query(pred)[0],cKDTree(pred).query(gt)[0]]
    return float(np.quantile(d,.95)),100.*np.count_nonzero(d<=2)/len(d)


def binary(x,r):
    if r=='TC':
        return (x==1) | (x==4)
    return (x!=0) if r=='WT' else (x==4)


def verify_masks(root,c,label,rec,year,old):
    folder = Path('../datasets/cache')/('BraTS'+str(year))/c
    info = read(folder/'metadata.json')
    assert info['case_id']==c and info['modalities']==['t1','t1ce','t2','flair']
    key = 'cache_image_sha' if year==2020 else 'cache_image_sha256'
    raw_key = 'label_sha' if year==2020 else 'raw_gt_sha256'
    assert sha(folder/'image.npy')==old[key]
    assert sha(folder/'label.npy')==rec['gt_sha256']
    y = mask(label,info['affine'],old[raw_key])
    assert np.array_equal(y,np.load(folder/'label.npy',mmap_mode='r').transpose(1,2,0))
    name = c+'.nii.gz'
    masks = {a:mask(root/a/name,info['affine'],rec['masks_sha256'][a]) for a in ARMS}
    # All changes and all six-connected surfaces lie within this union.
    active = y!=0
    for p in masks.values():
        active |= p!=0
    box = tuple(slice(t.min(),t.max()+1) for t in np.nonzero(active))
    y = np.ascontiguousarray(y[box])
    masks = {a:np.ascontiguousarray(x[box]) for a,x in masks.items()}
    for x in (y,*masks.values()):
        assert set(np.unique(x))<={0,1,2,4}
    for pair in PAIRS:
        a,b = [masks[k] for k in pair.split('-')]
        ix = a!=b
        n = np.count_nonzero(ix)
        good = np.count_nonzero(a[ix]==y[ix])
        bad = np.count_nonzero(b[ix]==y[ix])
        assert rec['changes'][pair]==dict(changed=n,corrected=good,damaged=bad,both_wrong=n-good-bad)
    max_hd = 0.
    for r in REGIONS:
        truth = binary(y,r)
        t = int(np.count_nonzero(truth))
        gt_surface = surface(truth)
        for a,p in masks.items():
            pred = binary(p,r)
            n = int(np.count_nonzero(pred))
            tp = int(np.count_nonzero(pred & truth))
            s = rec['scores'][a]
            assert (n,t,tp)==tuple(s[r+'_'+f] for f in ('voxels','target','tp'))
            check(s[r+'_dice'],200.*tp/(t+n) if t+n else 100.)
            hd,sd = boundary(gt_surface,surface(pred))
            check(rec['surfaces'][a+'_'+r],sd)
            error = abs(hd-s[r+'_hd95_mm'])
            assert error<1.e-7,(c,a,r,error)
            max_hd = max(max_hd,error)
    for a in ARMS:
        s = rec['scores'][a]
        assert s['target']==s['ET_target']
        for m in METRICS:
            check(s['macro_'+m],sum(s[r+'_'+m] for r in REGIONS)/3)
    return max_hd


def ci(x,stat=np.mean):
    sample = np.random.default_rng(42).choice(x,(10000,len(x)),replace=True)
    return np.quantile(stat(sample,axis=1),[.025,.975])


def effect(x,dice):
    good = x if dice else -x
    loo = [x[np.arange(len(x))!=i].mean() for i in range(len(x))]
    return dict(mean=x.mean(),median=np.median(x),ci95=ci(x),loo_range=np.array([min(loo),max(loo)]),
                better=int((good>0).sum()),tied=int((good==0).sum()),worse=int((good<0).sum()))


def quality(ids,records,summary,full=False):
    def col(k,f):
        return np.array([records[c]['scores'][k][f] for c in ids])

    def who(index):
        return [c for c,v in zip(ids,index) if v]

    truth = col('O','ET_target')
    positive = truth>0
    check(summary,dict(n=len(ids),positive=int(sum(positive))))
    levels,delta = {},{}
    for k in ARMS:
        tp,n = col(k,'ET_tp'),col(k,'ET_voxels')
        assert np.array_equal(col(k,'ET_target'),truth)
        level = {f:col(k,f).mean() for f in FIELDS}
        level.update(empty=who(positive & (n==0)),nonempty_zero=who(positive & (n>0) & (tp==0)),
                     fp_cases=who(~positive & (n>0)),fp_voxels=int(n[~positive].sum()),
                     recall=100.*np.mean(tp[positive]/truth[positive]) if any(positive) else None)
        check(summary['levels'][k],level)
        levels[k] = level
    for pair in PAIRS:
        a,b = pair.split('-')
        x = {f:col(a,f)-col(b,f) for f in FIELDS}
        stat = {f:effect(v,f.endswith('_dice')) for f,v in x.items()}
        stat.update(drops=who(x['macro_dice']< -1),gains=who(x['macro_dice']>1))
        delta[pair] = {f:float(v.mean()) for f,v in x.items()}
        if full:
            stat['common'] = {}
            for r in REGIONS:
                va,vb = col(a,r+'_voxels')>0,col(b,r+'_voxels')>0
                keep = (col(a,r+'_target')>0)&va&vb
                common = dict(n=int(keep.sum()),lost=who(vb&~va),new=who(va&~vb))
                assert keep.sum()>1
                common.update({m:effect(x[r+'_'+m][keep],m=='dice') for m in METRICS})
                stat['common'][r] = common
        check(summary['pairs'][pair],stat)
    return levels,delta


def median_stats(x):
    return dict(median=float(np.median(x)),ci95=ci(x,np.median),
                positive=int((x>0).sum()),zero=int((x==0).sum()),negative=int((x<0).sum()))


def timings(ids,runs,rounds,summary):
    check(summary,dict(n=len(ids)))
    times,levels,saved,relative = {},{},{},{}
    for k in ARMS:
        raw = [[runs[c]['runs'][j][k] for j in rounds] for c in ids]
        times[k] = t = np.array([sum(z['seconds'] for z in row)/len(row) for row in raw])
        levels[k] = dict(median=float(np.median(t)),p90=float(np.quantile(t,.9)),total=float(t.sum()),
                         peak_gib=max(z['peak'] for row in raw for z in row)/2**30)
    check(summary['levels'],levels)
    for pair in PAIRS:
        a,b = pair.split('-')
        x,y = times[a],times[b]
        seconds = saved[pair] = y-x
        gain = relative[pair] = 100.*seconds/y
        check(summary['pairs'][pair],dict(median_stats(gain),total_gain=100.*seconds.sum()/y.sum(),
                                           seconds_saved=median_stats(seconds)))
    return levels,{pair:float(np.median(v)) for pair,v in relative.items()}


def decisions(params,levels,delta,time,gain):
    result = {}
    for key in SCREENS:
        a,b = key.split('-')
        d = delta[key]
        gates = {f:len(levels[a][f])<=len(levels[b][f]) for f in EVENTS}
        for r in ('macro',)+REGIONS:
            gates[r+'_dice'] = d[r+'_dice']>=-.50
            gates[r+'_hd95'] = d[r+'_hd95_mm']<=(.25 if r=='macro' else .5)
        gates['peak'] = time[a]['peak_gib']-time[b]['peak_gib']<=.25
        overall = b=='O'
        if overall:
            gates['parameters'] = params[a]*10<=params[b]*7
        if a in ('VP4','VI'):
            gates.update(speed=gain[key]>=(20 if overall else 10),
                         p90=time[a]['p90']<=time[b]['p90'],total=time[a]['total']<time[b]['total'])
        result[key] = dict(passed=all(gates.values()),gates=gates)
    return result


def fixed_groups(year,ids,records):
    positive = [c for c in ids if records[c]['scores']['O']['ET_target']>0]
    assert len(positive)==(50 if year==2020 else 181)
    if year==2020:
        rows = table(GROUPS[year])
        assert [x['case'] for x in rows]==ids
        groups = {f:[x['case'] for x in rows if int(x[f])] for f in ('small','low')}
        groups['positive'] = positive
        assert len(groups['small'])==25 and len(groups['low'])==11
    else:
        cfg = read(GROUPS[year])
        assert cfg['val']==ids and cfg['manifest']==SPLIT[year]
        assert positive==cfg['positive']
        groups = {key:cfg[key] for key in ('small','low','positive','without_overlap')}
        assert len(groups['small'])==90 and len(groups['low'])==37
        assert len(groups['without_overlap'])==180
        assert groups['without_overlap']==[c for c in ids if c not in cfg['overlap']]
    small = sorted(positive,key=lambda c:records[c]['scores']['O']['ET_target'])[:len(positive)//2]
    assert sorted(small)==groups['small']
    for members in groups.values():
        assert members==[c for c in ids if c in members]
    return groups


def check_tables(root,ids,runs,records,summary,year):
    groups = fixed_groups(year,ids,records)
    for label,members in groups.items():
        quality(members,records,summary[label])
    for name in ('paired','changes','surfaces'):
        rows = table(root/(name+'.csv'))
        assert [r['case'] for r in rows]==ids
        for row,c in zip(rows,ids):
            record = records[c]
            if name=='paired':
                assert all(int(row[k])==int(c in groups[k]) for k in ('small','low'))
                if year==2021 and 'overlap' in row:
                    assert int(row['overlap'])==int(c not in groups['without_overlap'])
                values = {k+'_'+f:v for k,s in record['scores'].items() for f,v in s.items()}
            elif name=='changes':
                values = {k+'_'+f:v for k,s in record['changes'].items() for f,v in s.items()}
            else:
                values = dict(record['surfaces'],max_error=record['max_hd95_error'])
            for f,v in values.items():
                assert row[f]=='' if v is None else float(row[f])==v,(c,f,row[f],v)
    deltas = table(root/'deltas.csv')
    assert [row['case'] for row in deltas]==ids
    for row,c in zip(deltas,ids):
        vals,first = records[c]['scores'],runs[c]['runs'][0]
        for pair in PAIRS:
            a,b = pair.split('-')
            v = {f:vals[a][f]-vals[b][f] for f in FIELDS}
            v['seconds_saved'] = first[b]['seconds']-first[a]['seconds']
            v['percent_saved'] = 100.*v['seconds_saved']/first[b]['seconds']
            for f,t in v.items():
                check(float(row[pair+'_'+f]),t)
    logs = table(root/'timing.csv')
    expected = [(c,j,k,i,t) for c in ids for j,r in enumerate(runs[c]['runs'],1)
                for i,(k,t) in enumerate(r.items(),1)]
    assert len(logs)==len(expected)==4*(len(ids)+len(ids[::REPEAT_STEP[year]]))
    for row,(c,j,k,i,t) in zip(logs,expected):
        assert (row['case'],int(row['round']),row['method'],int(row['position']))==(c,j,k,i)
        assert all(float(row[f])==t[f] for f in ('seconds','peak','reserved'))


def setup(root,meta):
    year = meta['year']
    assert year in N and meta.get('split','val')=='val'
    data = Path('../datasets')/('BraTS'+str(year))
    manifest = read(data/'split_seed42.json')
    assert manifest.pop('sha256')==SPLIT[year]==hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    ids = manifest['splits']['val']
    assert ids==sorted(set(ids)) and len(ids)==N[year] and manifest['seed']==42
    assert meta['manifest']==SPLIT[year] and meta['methods']==ARMS
    assert ids==meta['cases'] and meta['repeated']==ids[::REPEAT_STEP[year]]
    assert meta['grid']==[[z,x,y] for z in (0,27) for x in (0,64,112) for y in (0,64,112)]
    assert meta['threads']==4 and meta['registration']==sha(HERE/'registration.txt')
    assert sum(int(x.split(',')[1].split()[0]) for x in meta['initial'].splitlines())<1024
    assert sha(GROUPS[year])==GROUP_HASH[year]
    assert sha(HISTORY[year])==HISTORY_HASH[year]
    history = {row['case']:row for row in table(HISTORY[year])}
    assert list(history)==ids
    assert meta['files']
    for path,value in meta['files'].items():
        assert sha(Path(path))==value,path
    params = checkpoint(year,meta['original'])
    for a,count in params.items():
        assert meta['variants'][a]==dict(parameters=count,state_bytes=count*4)
    labels = {c:data/manifest['cases'][c]['label'] for c in ids}
    return year,ids,params,labels,history


def check_sources(root,year,sources):
    # Scorer records basenames. Bind the shared scorer and the per-year data module.
    helper = B20/'2026-12-16-BraTS2020首级序列压缩与残差验证'
    shared = Path('../common/brats2020')
    paths = [root/'protocol.json',HERE/'design.py',helper/'score_residual.py',
             helper/'check_surfaces.py',shared/'metrics.py',Path('../common')/('brats'+str(year))/'data.py']
    expected = {p.name:p for p in paths}
    assert set(expected)<=set(sources)
    for name,digest in sources.items():
        path = expected.get(name,HERE/name)
        assert sha(path)==digest,path
    assert any(k.startswith('score') and k.endswith('.py') and k!='score_residual.py' for k in sources)


def run_record(meta,r,i,c):
    first = [ARMS[(j+i)%4] for j in (0,1,3,2)]
    repeat = i%REPEAT_STEP[meta['year']]==0
    assert r['case']==c and r['orders']==([first,first[::-1]] if repeat else [first])
    assert len(r['runs'])==len(r['orders'])
    assert r['repeat_diff']==({k:0 for k in ARMS} if repeat else {}),(c,r['repeat_diff'])
    for trial,order in zip(r['runs'],r['orders']):
        assert list(trial)==order
        for item in trial.values():
            assert 0<item['seconds']<np.inf and 0<item['peak']<=item['reserved']
    allowed = {int(row.split(',')[0]) for row in meta['initial'].splitlines()}|{meta['pid']}
    for stage in ('before','after'):
        assert {int(row.split(',')[0]) for row in r[stage].splitlines()}<=allowed


def wait(path,follow):
    deadline = monotonic()+(1200 if follow else 0)
    while not path.is_file():
        if monotonic()>=deadline:
            raise TimeoutError(str(path))
        sleep(2)
    return read(path)


def write_new(path,obj):
    body = json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+chr(10)
    with path.open('x') as stream:
        stream.write(body)


def validation(root,follow,masks,summary_check):
    if not __debug__:
        raise RuntimeError('Use python without -O.')
    raw = root/'mask_audit.json'
    out = root/'audit.json'
    if (masks and raw.exists()) or (summary_check and out.exists()):
        raise FileExistsError('Use an unused output or --summary-only after the mask audit.')
    script = sha(Path(__file__))
    meta = wait(root/'protocol.json',follow)
    year,ids,params,labels,history = setup(root,meta)
    n = len(ids)
    repeated = ids[::REPEAT_STEP[year]]
    total = (n+len(repeated))*len(ARMS)
    assert total=={2020:252,2021:816}[year]
    runs,records,hashes = {},{},{}
    maximum = 0.
    for i,c in enumerate(ids):
        log = root/'runs'/(c+'.json')
        score = root/'scores'/(c+'.json')
        records[c] = obj = wait(score,follow)
        runs[c] = read(log)
        hashes.update({log:sha(log),score:sha(score)})
        run_record(meta,runs[c],i,c)
        if i==0:
            sources = obj['sources']
            check_sources(root,year,sources)
        assert obj['sources']==sources and obj['case']==c and 0<=obj['max_hd95_error']<1e-7
        assert set(obj['scores'])==set(ARMS) and set(obj['changes'])==set(PAIRS)
        assert not runs[c].get('replay')
        if masks:
            error = verify_masks(root,c,labels[c],obj,year,history[c])
            maximum = max(maximum,error)
            print('Masks audited',year,i+1,c,error,flush=True)
    check(wait(root/'complete.json',follow),dict(cases=n,timings=total))
    for folder in ('runs','scores'):
        assert {p.stem for p in (root/folder).glob('*.json')}==set(ids)
    for k in ARMS:
        assert {p.name[:-7] for p in (root/k).glob('*.nii.gz')}==set(ids)
        assert all(sha(root/k/(c+'.nii.gz'))==records[c]['masks_sha256'][k] for c in ids)
    assert all(sha(path)==v for path,v in hashes.items())
    assert script==sha(Path(__file__))
    check_sources(root,year,sources)
    snapshots = sorted({runs[c][field] for c in ids for field in ('before','after')})
    binding = dict(year=year,n=n,registration=meta['registration'],script=script,
                   checkpoint=CHECKPOINT[year],manifest=SPLIT[year],parameters=params,
                   n_timing=total,repeat_matches=4*len(repeated),snapshots=snapshots,raw_label_matches=n,
                   verified_masks=n*len(ARMS),verified_changes=n*len(PAIRS),
                   n_hd95=n*len(ARMS)*3,n_dice=n*len(ARMS)*3,
                   groups_sha256=GROUP_HASH[year],input_history_sha256=HISTORY_HASH[year],score_sources=sources,
                   records_sha256=hashlib.sha256(''.join(hashes.values()).encode()).hexdigest())
    if masks:
        write_new(raw,dict(binding,max_hd95_error=maximum))
        print('Patient and mask checks complete',year,n,maximum,flush=True)
    if not summary_check:
        return
    saved = wait(raw,follow)
    assert saved==dict(binding,max_hd95_error=saved['max_hd95_error'])
    assert 0<=saved['max_hd95_error']<1e-7
    summary = wait(root/'summary.json',follow)
    analysis_sha = sha(HERE/'analyze.py')
    assert summary.get('script',summary.get('sources',{}).get('script'))==analysis_sha
    check_tables(root,ids,runs,records,summary,year)
    levels,delta = quality(ids,records,summary['all'],full=True)
    time = summary['time']
    tim,gain = timings(ids,runs,[0],time['first'])
    for key,rounds in [('repeat_first',[0]),('repeat_reverse',[1]),('repeated_mean',[0,1])]:
        timings(repeated,runs,rounds,time[key])
    check(time,dict(snapshots=snapshots,repeated=4*len(repeated)))
    assert not time['repeat_diff'] and not time.get('replay_diff') and not time.get('replayed')
    criteria = decisions(params,levels,delta,tim,gain)
    assert summary['criteria']==criteria,(criteria,summary['criteria'])
    files = ('mask_audit.json','protocol.json','complete.json','summary.json','timing.csv','paired.csv',
             'changes.csv','surfaces.csv','deltas.csv')
    result = dict(saved,criteria=criteria,quality_delta=delta,median_savings_percent=gain,
                  analysis_sha256=analysis_sha,artifacts={name:sha(root/name) for name in files})
    write_new(out,result)
    print('Audited',year,n,{k:v['passed'] for k,v in criteria.items()},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--follow',action='store_true',help='Wait for a new score or summary for up to 1200 seconds each.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--masks-only',action='store_true',help='Verify raw labels, masks, logs and scores.')
    mode.add_argument('--summary-only',action='store_true',help='Verify primary tables, estimates and decisions after --masks-only.')
    args = parser.parse_args()
    validation(args.root,args.follow,not args.summary_only,not args.masks_only)
