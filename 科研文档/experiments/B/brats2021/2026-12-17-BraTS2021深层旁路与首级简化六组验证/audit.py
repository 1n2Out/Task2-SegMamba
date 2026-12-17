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
PRIOR = HERE.parent/'2026-12-16-BraTS2021首级共享更新与跳层验证'
BRATS20 = HERE.parent.parent/'brats2020'
GROUPS = PRIOR/'groups.json'
OLD = Path('results/brats2021/analysis/2026-12-16-stage0-transfer')
DATA = Path('../datasets/BraTS2021')
CACHE = Path('../datasets/cache/BraTS2021')
WEIGHT = Path('results/brats2021/segmamba-baseline/best.pth')
SPLIT = 'a27e07f4fb5a1290ee0c4542c21993249afc73d399cb43d67e83fdb648ac1def'
CHECKPOINT = '56c3866c00d97f768d815fabbb9c87e82c5ab6088545dde0790ee865910a3882'
ARMS = ['O','P4','I','E','EP4','EI']
PAIRS = ('P4-O','I-O','EP4-E','EI-E','I-P4','EI-EP4','EP4-O','EI-O','E-O')
SCREENS = ('P4-O','I-O','EP4-E','EI-E','EP4-O','EI-O','E-O')
REPLAY = {'O':'G','P4':'P4','I':'I'}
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
    return {k:params-(delta if k in ('E','EP4','EI') else 0) for k in ARMS},stage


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
    for f in FIELDS:
        d = (col('EI',f)-col('E',f))-(col('I',f)-col('O',f))
        check(summary['interaction'][f],effect(d,f.endswith('_dice')))
        check(summary['interaction'][f]['mean'],delta['EI-E'][f]-delta['I-O'][f])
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
    check(summary['interaction_pp'],median_stats(relative['EI-E']-relative['I-O']))
    check(summary['interaction_seconds_saved'],median_stats(saved['EI-E']-saved['I-O']))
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
        overall = key in ('EP4-O','EI-O','E-O')
        if overall:
            gates['parameters'] = params[a]*10<=params[b]*7
        if key!='E-O':
            gates.update(speed=gain[key]>=(20 if overall else 10),
                         p90=time[a]['p90']<=time[b]['p90'],total=time[a]['total']<time[b]['total'])
        result[key] = dict(passed=all(gates.values()),gates=gates,old_hd95=d['macro_hd95_mm']<=0)
    return result


def check_tables(root,ids,runs,records,summary):
    cfg = read(GROUPS)
    assert cfg['val']==ids and cfg['manifest']==SPLIT
    for name,h in cfg['files'].items():
        assert sha(Path(name))==h,name
    rows = table(OLD.parent/'2026-12-15-window-budget/paired_patients.csv')
    assert [r['patient_id'] for r in rows]==ids
    low = {r['patient_id'] for r in sorted(rows,key=lambda r:float(r['orig_TC_dice']))[:37]}
    pos = [c for c in ids if records[c]['scores']['O']['ET_target']]
    small = set(sorted(pos,key=lambda c:records[c]['scores']['O']['ET_target'])[:90])
    overlap = read(BRATS20/'2026-12-15-BraTS2020预测熵跨年复核/overlap/summary.json')
    shared = {c for _,c in overlap['exact_cases']}
    assert sorted(shared)==cfg['overlap'] and len(shared)==7
    groups = dict(without_overlap=set(ids)-shared,small=small,low=low,positive=set(pos))
    assert [len(g) for g in groups.values()]==[180,90,37,181]
    for label,group in groups.items():
        assert [c for c in ids if c in group]==cfg[label]
        quality(cfg[label],records,summary[label])
    for name in ('paired','changes','surfaces'):
        rows = table(root/(name+'.csv'))
        assert [r['case'] for r in rows]==ids
        for row,c in zip(rows,ids):
            record = records[c]
            if name=='paired':
                assert all(int(row[k])==int(c in groups[k]) for k in ('small','low'))
                assert int(row['overlap'])==int(c in shared)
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
        for f in FIELDS+['seconds_saved','percent_saved']:
            check(float(row['interaction_'+f]),float(row['EI-E_'+f])-float(row['I-O_'+f]))
    for label in ('01435','01551','01435_01551'):
        keep = [records[c]['scores'] for c in ids if c[-5:] not in label.split('_')]
        for pair in PAIRS:
            a,b = pair.split('-')
            check(summary['sensitivity'][label][pair],
                  {f:sum(x[a][f]-x[b][f] for x in keep)/len(keep) for f in FIELDS})
    logs = table(root/'timing.csv')
    expected = [(c,j,k,i,t) for c in ids for j,r in enumerate(runs[c]['runs'],1)
                for i,(k,t) in enumerate(r.items(),1)]
    assert len(logs)==len(expected)==1224
    for row,(c,j,k,i,t) in zip(logs,expected):
        assert (row['case'],int(row['round']),row['method'],int(row['position']))==(c,j,k,i)
        assert all(float(row[f])==t[f] for f in ('seconds','peak','reserved'))


def setup(root,meta):
    manifest = read(DATA/'split_seed42.json')
    assert manifest.pop('sha256')==SPLIT==hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    ids = manifest['splits']['val']
    assert ids==sorted(set(ids)) and len(ids)==187 and manifest['seed']==42
    assert meta['manifest']==SPLIT and meta['methods']==ARMS and meta['split']=='val'
    assert ids==meta['cases']==meta['val']==meta['timed'] and meta['repeated']==ids[::11]
    assert meta['grid']==[[z,x,y] for z in (0,27) for x in (0,64,112) for y in (0,64,112)]
    assert meta['warmup']==1 and meta['threads']==4 and meta['util']==0
    assert sum(int(x.split(',')[1].split()[0]) for x in meta['initial'].splitlines())<1024
    assert meta['registration']==sha(HERE/'registration.txt')=='5b2611139685c5d012a38276f47a65a7e4ee9e820053b00e7497f618100ddc3b'
    assert sha(GROUPS)=='3ebf99a549439f7dc85aab33d3e167bcde9093cafda6eddb0688fed51a8c3c51'
    for path,value in meta['files'].items():
        assert sha(Path(path))==value,path
    for name in ('registration.txt','infer_skip.py','design.py','idle.py','guard.py'):
        assert str(HERE/name) in meta['files']
    assert sha(OLD/'verified.json')=='03ecf99b16bc630ce4ab7e567ab3e5c367b4501b4fde8351d9f77b4cc9e1feb1'
    verified = read(OLD/'verified.json')
    assert all(sha(OLD/f)==verified['artifacts'][f] for f in ('audit.json','protocol.json'))
    previous = read(OLD/'audit.json')
    assert previous['groups_sha256']==sha(GROUPS)
    old = read(OLD/'protocol.json')
    assert all(old[k]==meta[k] for k in ('cases','manifest','original','split','grid','threads','warmup','scope'))
    records = ''.join(sha(OLD/f/(c+'.json')) for c in ids for f in ('runs','scores'))
    assert hashlib.sha256(records.encode()).hexdigest()==previous['records_sha256']
    params,stage = checkpoint()
    assert meta['stage0_parameters']==dict(parameters=stage,state_bytes=4*stage)
    assert set(meta['pruned'])=={'I','EI'} and set(meta['variants'])==set(ARMS)
    for k in ('I','EI'):
        active = params[k]-stage
        assert meta['pruned'][k]==dict(parameters=active,state_bytes=4*active)
    for a,count in params.items():
        assert meta['variants'][a]==dict(parameters=count,state_bytes=count*4)
    for k,a in [('original','O'),('E','E')]:
        model = meta[k]
        check(model,dict(meta['variants'][a],sha256=CHECKPOINT,epoch=100,parent_loaded_strictly=True,
                         optimizer_updates=0))
        cfg = model['config']
        assert cfg['seed']==42 and cfg['manifest_sha256']==SPLIT
        assert cfg['patch_size']==[128]*3 and cfg['batch_size']==1 and not cfg['smoke']
        assert {k for k,v in cfg['modules'].items() if v}==({'encoder5_projection_bypass'} if a=='E' else set())
    assert meta['original']['surgery'] is None
    check(meta['E']['surgery'],dict(parent_loaded_strictly=True,optimizer_updates=0,
          parameters_before=params['O'],parameters_after=params['E'],retained_state_keys_exact=289,
          removed_state_keys=['encoder5.layer.conv1.conv.weight','encoder5.layer.conv2.conv.weight']))
    helper = BRATS20/'2026-12-16-BraTS2020首级序列压缩与残差验证'
    paths = (root/'protocol.json',HERE/'score_projection.py',HERE/'design.py',helper/'score_residual.py',
             helper/'check_surfaces.py',Path('../common/brats2020/metrics.py'),Path('../common/brats2021/data.py'))
    return manifest,ids,params,{p.name:sha(p) for p in paths}


def run_record(meta,r,i,c):
    first = [ARMS[(j+i)%6] for j in (0,1,5,2,4,3)]
    repeat = i%11==0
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
    manifest,ids,params,sources = setup(root,meta)
    runs,records,hashes,replay = {},{},{},{}
    maximum = 0.
    for i,c in enumerate(ids):
        log = root/'runs'/(c+'.json')
        score = root/'scores'/(c+'.json')
        records[c] = obj = wait(score,follow)
        runs[c] = read(log)
        hashes.update({log:sha(log),score:sha(score)})
        run_record(meta,runs[c],i,c)
        assert obj['sources']==sources and obj['case']==c and 0<=obj['max_hd95_error']<1e-7
        assert set(obj['scores'])==set(ARMS) and set(obj['changes'])==set(PAIRS)
        assert set(runs[c]['replay'])==set(REPLAY)
        if masks:
            replay[c],error = verify_masks(root,c,DATA/manifest['cases'][c]['label'],obj)
            maximum = max(maximum,error)
            assert runs[c]['replay']==replay[c]
            print('Masks audited',i+1,c,replay[c],flush=True)
        else:
            replay[c] = runs[c]['replay']
    check(wait(root/'complete.json',follow),dict(cases=187,timings=1224))
    for folder in ('runs','scores'):
        assert {p.stem for p in (root/folder).glob('*.json')}==set(ids)
    for k in ARMS:
        assert {p.name[:-7] for p in (root/k).glob('*.nii.gz')}==set(ids)
        assert all(sha(root/k/(c+'.nii.gz'))==records[c]['masks_sha256'][k] for c in ids)
    assert all(sha(path)==v for path,v in hashes.items())
    assert script==sha(Path(__file__))
    history_diff = {c+'_'+k:n for c,v in replay.items() for k,n in v.items() if n}
    snapshots = sorted({runs[c][field] for c in ids for field in ('before','after')})
    binding = dict(n=len(ids),prior_audit_sha256=sha(OLD/'audit.json'),registration=meta['registration'],
                   script=script,checkpoint=CHECKPOINT,manifest=SPLIT,parameters=params,pruned=meta['pruned'],
                   n_timing=1224,repeat_matches=102,snapshots=snapshots,raw_label_matches=len(ids),
                   verified_masks=len(ids)*len(ARMS),verified_changes=len(ids)*len(PAIRS),
                   n_hd95=len(ids)*len(ARMS)*3,n_dice=len(ids)*len(ARMS)*3,
                   groups_sha256=sha(GROUPS),replay_matches=len(ids)*len(REPLAY)-len(history_diff),
                   replay_diff=history_diff,score_sources=sources,
                   records_sha256=hashlib.sha256(''.join(hashes.values()).encode()).hexdigest())
    if masks:
        write_new(raw,dict(binding,max_hd95_error=maximum))
        print('Audited 1122 masks, 3366 HD95 values and 1683 changes.',flush=True)
    if not summary_check:
        return
    saved = wait(raw,follow)
    assert saved==dict(binding,max_hd95_error=saved['max_hd95_error'])
    assert 0<=saved['max_hd95_error']<1e-7
    summary = wait(root/'summary.json',follow)
    check(summary['sources'],dict(sources,script=sha(HERE/'analyze.py'),
          group_input=sha(GROUPS),helpers=sha(BRATS20/'2026-12-16-BraTS2020首级序列压缩与残差验证/summarize_residual.py')))
    check_tables(root,ids,runs,records,summary)
    levels,delta = quality(ids,records,summary['all'],full=True)
    time = summary['time']
    tim,gain = timings(ids,runs,[0],time['first'])
    for key,rounds in [('repeat_first',[0]),('repeat_reverse',[1]),('repeated_mean',[0,1])]:
        timings(ids[::11],runs,rounds,time[key])
    check(time,dict(snapshots=snapshots,repeated=102,replayed=561))
    assert not time['repeat_diff'] and time['replay_diff']==history_diff
    criteria = decisions(params,levels,delta,tim,gain)
    assert summary['criteria']==criteria,(criteria,summary['criteria'])
    files = ('mask_audit.json','protocol.json','complete.json','summary.json','timing.csv','paired.csv',
             'changes.csv','surfaces.csv','deltas.csv')
    result = dict(saved,criteria=criteria,quality_delta=delta,median_savings_percent=gain,
                  artifacts={name:sha(root/name) for name in files})
    write_new(out,result)
    print('187 patients audited.',{k:v['passed'] for k,v in criteria.items()},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--follow',action='store_true',help='Wait for a new score or summary for up to 1200 seconds each.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--masks-only',action='store_true',help='Verify raw labels, masks, logs and scores.')
    mode.add_argument('--summary-only',action='store_true',help='Verify primary tables, estimates and decisions after --masks-only.')
    args = parser.parse_args()
    validation(args.root,args.follow,not args.summary_only,not args.masks_only)
