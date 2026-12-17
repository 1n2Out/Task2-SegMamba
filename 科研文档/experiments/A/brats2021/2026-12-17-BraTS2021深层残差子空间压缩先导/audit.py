"""Independent CPU audit of six BraTS2021 original-decoder arms. Run at the SegMamba root, after or alongside scoring."""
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
from design import PRIOR, REG_SHA
GROUPS = PRIOR/'groups.json'
OLD = Path('results/brats2021/analysis/2026-12-16-stage0-transfer')
DATA = Path('../datasets/BraTS2021')
CACHE = Path('../datasets/cache/BraTS2021')
WEIGHT = Path('results/brats2021/segmamba-baseline/best.pth')
SPLIT = 'a27e07f4fb5a1290ee0c4542c21993249afc73d399cb43d67e83fdb648ac1def'
CHECKPOINT = '56c3866c00d97f768d815fabbb9c87e82c5ab6088545dde0790ee865910a3882'
ARMS = ['O','E','W','V','C','CI']
PAIRS = ('E-O','W-O','V-O','C-O','CI-O','CI-C','C-E','C-W','C-V','V-W','V-E')
SCREENS = PAIRS[:6]
REPLAY = {}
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


def checkpoint():
    # The original checkpoint has two more main-path tensors than its projection.
    import torch
    assert sha(WEIGHT)==CHECKPOINT
    ck = torch.load(WEIGHT,map_location='cpu',weights_only=True)
    assert ck['epoch']==100 and ck['config']['manifest_sha256']==SPLIT
    state = ck['model']
    removed = {'encoder5.layer.conv1.conv.weight','encoder5.layer.conv2.conv.weight'}
    assert len(state)==291 and removed<set(state)
    assert all(v.dtype==torch.float32 for v in state.values())
    params = sum(v.numel() for v in state.values())
    delta = sum(state[k].numel() for k in removed)
    assert (params,delta)==(67416196,23887872)
    stage = sum(v.numel() for k,v in state.items() if k.startswith('vit.stages.0.'))
    assert stage==62976
    factor=sum(r*(27*f+768) for r,f in [(96,384),(112,768)])
    assert params-delta+factor==47005828
    return {k:params if k=='O' else params-delta+(0 if k=='E' else factor) for k in ARMS},stage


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


def verify_masks(root,c,label,rec):
    old = read(OLD/'scores'/(c+'.json'))
    assert old['case']==c and old['gt_sha256']==rec['gt_sha256']
    folder = CACHE/c
    info = read(folder/'metadata.json')
    assert info['case_id']==c and info['modalities']==['t1','t1ce','t2','flair']
    assert sha(folder/'image.npy')==old['cache_image_sha256']
    assert sha(folder/'label.npy')==rec['gt_sha256']
    y = mask(label,info['affine'],old['raw_gt_sha256'])
    assert np.array_equal(y,np.load(folder/'label.npy',mmap_mode='r').transpose(1,2,0))
    name = c+'.nii.gz'
    masks = {a:mask(root/a/name,info['affine'],rec['masks_sha256'][a]) for a in ARMS}
    replay = {}
    for a,b in REPLAY.items():
        hist = mask(OLD/b/name,info['affine'],old['masks_sha256'][b])
        replay[a] = int(np.count_nonzero(masks[a]!=hist))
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
    return replay,max_hd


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
        if a=='CI':
            gates.update(speed=gain[key]>=(20 if overall else 10),
                         p90=time[a]['p90']<=time[b]['p90'],total=time[a]['total']<time[b]['total'])
        result[key] = dict(passed=all(gates.values()),gates=gates,old_hd95=d['macro_hd95_mm']<=0)
    return result


def main(root):
    import torch
    from components import check_events
    from subspace import split
    meta=read(root/'protocol.json')
    p=read(DATA/'split_seed42.json')
    assert p.pop('sha256')==SPLIT==hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()
    assert meta['manifest']==SPLIT and meta['calibration']==p['splits']['train'][::110]
    val=p['splits']['val']
    groups=read(GROUPS)
    ids=sorted(list(set(val)-set(groups['positive']))+groups['positive'][::12])
    assert ids==meta['cases'] and len(ids)==22 and meta['repeated']==ids[::7]
    assert meta['registration']==sha(HERE/'registration.txt')==REG_SHA
    for src,h in meta['files'].items():assert sha(Path(src))==h,src
    params,stage=checkpoint()
    for k,n in params.items():
        assert meta['variants'][k]==dict(parameters=n,state_bytes=4*n)
    assert meta['moments_sha']==sha(root/'moments.npz')
    grams=np.load(root/'moments.npz')
    ck=torch.load(WEIGHT,map_location='cpu',weights_only=True)['model']
    errors={}
    for kind in ['W','V','C']:
        for j,(rank,channels) in enumerate([(96,384),(112,768)],1):
            name='conv'+str(j)
            g=torch.from_numpy(grams[name])
            assert torch.allclose(g,g.T)
            conv=torch.nn.Conv3d(channels,768,3,padding=1,bias=False)
            w=ck['encoder5.layer.'+name+'.conv.weight']
            conv.weight.data.copy_(w)
            mod,rec=split(conv,g,rank,1e-5,kind)
            check(meta['fit'][kind][j-1],rec)
            for sub,v in mod.state_dict().items():
                assert meta['factor_sha'][kind][name+'.'+sub]==hashlib.sha256(v.numpy().tobytes()).hexdigest()
            # Independent trace evaluation of retained energy after factorization.
            d=(g.diagonal()+1e-5).rsqrt() if kind=='C' else torch.ones(768,dtype=torch.float64)
            out=mod[1].weight.detach().double().view(768,rank)
            u=out*d[:,None]
            assert torch.allclose(u.T@u,torch.eye(rank,dtype=torch.float64),atol=1e-6)
            obj=w.flatten(1).double()@w.flatten(1).double().T if kind=='W' else g*d[:,None]*d[None,:]
            retained=float(torch.trace(u.T@obj@u)/torch.trace(obj))
            assert abs(retained-rec['objective_retained'])<1e-6
            errors[kind+str(j)]=retained-rec['objective_retained']
    s=read(root/'summary.json')
    assert s['script']==sha(HERE/'analyze.py')
    runs,records={},{}
    max_error=0
    for i,c in enumerate(ids):
        rec=records[c]=read(root/'scores'/(c+'.json'))
        _,err=verify_masks(root,c,DATA/p['cases'][c]['label'],rec)
        max_error=max(max_error,err)
        z=runs[c]=read(root/'runs'/(c+'.json'))
        seq=[ARMS[(v+i)%6] for v in (0,1,5,2,4,3)]
        assert z['orders']==([seq,seq[::-1]] if i%7==0 else [seq])
        assert z['repeat_diff']==({k:0 for k in ARMS} if i%7==0 else {})
        assert [list(t) for t in z['runs']]==z['orders']
    levels,deltas=quality(ids,records,s['all'],True)
    for key in ['small','low','positive']:
        quality([c for c in ids if c in groups[key]],records,s[key])
    times,gain=timings(ids,runs,[0],s['time']['first'])
    for key,rounds in [('repeat_first',[0]),('repeat_reverse',[1]),('repeated_mean',[0,1])]:
        timings(ids[::7],runs,rounds,s['time'][key])
    tests=decisions(params,levels,deltas,times,gain)
    for key,z in tests.items():
        assert z['gates']==s['criteria'][key]['gates'] and z['passed']==s['criteria'][key]['passed']
    for k in ('W','V','E'):
        delta=np.array([records[c]['changes'][k+'-O']['changed']-records[c]['changes']['C-O']['changed'] for c in ids])
        check(s['reduction'][k],median_stats(delta))
    checked=check_events(root,ids)
    samples=set()
    monitor=Path(str(root)+'.pmon.log')
    for line in monitor.read_text().splitlines():
        x=line.split()
        if x[1]=='#':continue
        samples.add(float(x[0]))
        assert x[3]=='G' or x[2]=='-' or int(x[2])==meta['pid']
    assert read(root/'complete.json')['timings']==156 and len(samples)>150
    result=dict(script=sha(Path(__file__)),sha256={t.name:sha(t) for t in root.iterdir() if t.is_file()},
        n_masks=132,n_regions=396,max_hd95_error=max_error,components=checked,
        criteria=tests,n_samples=len(samples),pmon_sha256=sha(monitor),factor_error=errors)
    with (root/'audit.json').open('x') as f:json.dump(result,f,indent=2)
    print('OK',max_error,checked,len(samples))

if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]))
