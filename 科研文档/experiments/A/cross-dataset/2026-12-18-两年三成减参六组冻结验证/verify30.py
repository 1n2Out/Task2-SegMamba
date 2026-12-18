"""Independent checks of the CSVs, registered decisions, order, timing and components."""
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import median
from multiprocessing import Pool

import numpy as np
import nibabel as nib
from scipy.ndimage import label, distance_transform_edt, minimum
from study import B,V,HERE,REG,read,rows,sha,verify
import audit as old

NAMES = ['O','E','W','P-L1','V-Fixed','V-Auto']
CONTRASTS = [(x,'O') for x in NAMES[1:]]+[('V-Auto',x) for x in ['V-Fixed','W','P-L1']]
FIELDS = [r+'_'+m for r in ('macro','WT','TC','ET') for m in ['dice','hd95_mm']]
EVENTS = ['empty','nonempty_zero','fp_cases']


def close(a,b):
    if not np.allclose(a,b,rtol=0,atol=1e-9):
        raise ValueError((a,b))


def recheck_components(args):
    root,y,c,events,items,names = args
    gt = np.load(Path('../datasets/cache')/('BraTS'+str(y))/c/'label.npy',mmap_mode='r').transpose(1,2,0)
    preds = {k:np.asarray(nib.load(root/k/(c+'.nii.gz')).dataobj) for k in names}
    support = gt>0
    for p in preds.values():
        support |= p>0
    roi = tuple(slice(x.min(),x.max()+1) for x in np.nonzero(support))
    count = 0
    for r,values in [('WT',[1,2,4]),('TC',[1,4]),('ET',[4])]:
        target = np.isin(gt[roi],values)
        dist = distance_transform_edt(~target) if target.any() else None
        for k,p in preds.items():
            mask = np.isin(p[roi],values)
            e, = [row for row in events if row['region']==r and row['method']==k]
            a,b,h = (int(e[f]) for f in ('target','pred','tp'))
            assert (a,b,h)==(target.sum(),mask.sum(),np.count_nonzero(target&mask))
            assert int(e['positive_empty'])==int(a>0 and not b)
            assert int(e['positive_zero_nonempty'])==int(a>0 and b>0 and not h)
            assert int(e['negative_fp'])==(0 if a else b)
            cc,n = label(mask,np.ones((3,3,3),bool))
            isolated = np.setdiff1d(np.arange(1,n+1),cc[target])
            sizes = np.bincount(cc.ravel(),minlength=n+1)[isolated]
            far = np.zeros(len(isolated),bool)
            matches = [x for x in items if x['method']==k and x['region']==r]
            assert len(matches)==int(e['disjoint'])==len(isolated)
            assert list(zip(isolated,sizes))==[(int(x['component']),int(x['voxels'])) for x in matches]
            if dist is not None and len(isolated):
                d = minimum(dist,cc,isolated)
                close(d,[float(x['min_mm']) for x in matches])
                far = d>20
            assert np.array_equal(far,[int(x['remote']) for x in matches])
            assert sizes[far].sum()==int(e['remote_voxels']) and far.sum()==int(e['remote'])
            count+=len(isolated)
    assert count==len(items)
    return count


def get_monitor(root,m):
    path = Path(str(root)+'.pmon.log')
    lines = path.read_text().splitlines()
    assert lines[-1].startswith('duration_seconds ')
    formal = m['mode']=='formal'
    whitelist = {x.split(',')[0]:x.split(',')[1].split()[0] for x in m['initial'].splitlines()}
    samples,other,own,board = set(),set(),set(),set()
    for line in lines[:-1]:
        f = line.split()
        if len(f)<2 or f[1]=='#':
            continue
        stamp,idx,pid,kind = f[:4]
        board.add(idx)
        samples.add(float(stamp))
        if kind=='G' or pid=='-':
            continue
        if pid==str(m['pid']):
            own.add(float(stamp))
        elif formal:
            assert pid in whitelist and whitelist[pid]==f[10] and int(f[10])<=512
            assert all(x in ['-','0'] for x in f[4:6])
        else:
            other.add(pid)
    assert len(board)==1 and len(own)>len(m['cases']) and max(own)<=max(samples)
    assert max(own)>=float(lines[-1].split()[-1])-12
    return dict(device=next(iter(board)),samples=len(samples),own_samples=len(own),others=len(other),
                max_interval_s=float(max(np.diff(sorted(samples)))),duration_s=float(lines[-1].split()[-1]),
                monitor_sha256=sha(path))


def timing(root,m,report,out,names=NAMES,contrasts=CONTRASTS):
    formal = m['mode']=='formal'
    p = out/('timing.csv' if formal else 'memory.csv')
    data = rows(p)
    records = {}
    index,unequal = 0,0
    for i,c in enumerate(m['cases']):
        run = read(root/'runs'/(c+'.json'))
        steps = [0,1,-1,2,-2,3] if len(names)==6 else [0,1,-1,2]
        first = [names[(i+j)%len(names)] for j in steps]
        rev = formal and i%(7 if m['year']==2020 else 11)==0
        assert run['orders']==([first,list(reversed(first))] if rev else [first])
        assert set(run['repeat_diff'])==(set(names) if rev else set())
        unequal+=sum(v!=0 for v in run['repeat_diff'].values())
        for j,seq in enumerate(run['orders']):
            assert list(run['runs'][j])==seq
            for pos,k in enumerate(seq):
                line = data[index]
                assert (line['case'],line['method'],int(line['round']),int(line['position']))==(c,k,j+1,pos+1)
                obj = records[c,k,j] = run['runs'][j][k]
                for key,value in obj.items():
                    assert float(line[key])==value and value>0
                assert ('seconds' in obj)==formal
                if j:
                    assert int(line['repeat_diff'])==run['repeat_diff'][k]
                index+=1
        if formal:
            for field in ['before','after']:
                allowed = {int(x.split(',')[0]) for x in m['initial'].splitlines()}|{int(m['pid'])}
                assert {int(x.split(',')[0]) for x in run[field].splitlines()}<=allowed
    assert index==len(data)==(len(m['cases'])+len(m['repeated']))*len(names)
    if formal:
        assert index==(63 if m['year']==2020 else 204)*len(names)
    for s,stats in report.items():
        ids = m['cases'] if s=='first' else m['repeated']
        rr = [0,1] if s=='repeat_mean' else [int(s=='repeat_reverse')]
        ts = {}
        assert stats['n']==len(ids)
        for k in names:
            level = stats['levels'][k]
            close(level['peak_gib'],max(records[c,k,j]['peak'] for c in ids for j in rr)/2**30)
            if formal:
                t = ts[k] = [sum(records[c,k,j]['seconds'] for j in rr)/len(rr) for c in ids]
                z = sorted(t)
                rank = (len(z)-1)*.9
                q = z[int(rank)]+(rank-int(rank))*(z[math.ceil(rank)]-z[int(rank)])
                close([level['total'],level['p90'],level['median']],[math.fsum(t),q,median(t)])
        if formal:
            for a,b in contrasts:
                gain = [100*(y-x)/y for x,y in zip(ts[a],ts[b])]
                d = stats['pairs'][a+'-'+b]
                close(d['median'],median(gain))
                close(d['ci95'],old.ci(np.array(gain),np.median))
                close(d['total_gain'],100*(1-sum(ts[a])/sum(ts[b])))
        else:
            assert not stats['pairs']
    return dict(records=index,timings=index if formal else 0,repeat_different_masks=unequal)


def compare_quality(summary,groups,records,names=NAMES,contrasts=CONTRASTS,family=6):
    count = 0
    for tag,ids in groups.items():
        g = summary[tag]
        assert g['n']==len(ids)
        def col(k,f):
            return np.array([records[c]['scores'][k][f] for c in ids])
        target = col('O','ET_target')
        pos = target>0
        assert sum(pos)==g['positive']
        for k in names:
            level = g['levels'][k]
            for f in FIELDS:
                close(level[f],math.fsum(col(k,f))/len(ids))
            n,h = col(k,'ET_voxels'),col(k,'ET_tp')
            for event,mask in zip(EVENTS,[pos&(n==0),pos&(n>0)&(h==0),~pos&(n>0)]):
                assert level[event]==[c for c,flag in zip(ids,mask) if flag]
            assert level['fp_voxels']==n[~pos].sum()
            close(level['recall'],100*np.mean(h[pos]/target[pos]))
        for a,b in contrasts:
            d = g['pairs'][a+'-'+b]
            for f in FIELDS+['recall']:
                if f=='recall':
                    x = (col(a,'ET_tp')[pos]-col(b,'ET_tp')[pos])/target[pos]*100.
                else:
                    x = col(a,f)-col(b,f)
                item = d[f]
                close([item['mean'],item['median']],[math.fsum(x)/len(x),median(x)])
                close(item['ci95'],old.ci(x))
                count+=1
                if tag=='all' and f=='macro_dice' and b!='O':
                    boot = np.random.default_rng(42).choice(x,(10000,len(ids))).mean(axis=1)
                    close(item['ci_family'+str(family)],np.percentile(boot,[2.5/family,100-2.5/family]))
                if f!='recall':
                    signed = -x if f.endswith('mm') else x
                    assert (item['better'],item['tied'],item['worse'])==tuple(map(int,[sum(signed>0),sum(signed==0),sum(signed<0)]))
            assert d['drops']==[c for c,x in zip(ids,col(a,'macro_dice')-col(b,'macro_dice')) if x< -1]
            if tag=='all':
                for r in ['WT','TC','ET']:
                    common = d['common'][r]
                    va,vb = col(a,r+'_voxels'),col(b,r+'_voxels')
                    selected = (col(a,r+'_target')>0)&(va>0)&(vb>0)
                    assert selected.sum()==common['n']
                    for f in ['dice','hd95_mm']:
                        field = r+'_'+f
                        x = col(a,field)-col(b,field)
                        close(sum(common[f+'_contribution'].values()),x.mean())
                        if selected.any():
                            close(common[f]['mean'],np.mean(x[selected]))
                            close(common[f]['ci95'],old.ci(x[selected]))
    return count


def decisions(m,doc,names=NAMES,budget=30):
    t = doc['timing']['first']['levels']
    q = doc['quality']['all']['levels']
    params = {k:v['parameters'] for k,v in m['variants'].items()}
    status = {}
    for k in names[1:]:
        checks = {f:q[k][f]>=q['O'][f]-.5 if f.endswith('dice') else
                  q[k][f]<=q['O'][f]+(.25 if f.startswith('macro') else .5) for f in FIELDS}
        checks.update({e:len(q[k][e])<=len(q['O'][e]) for e in EVENTS})
        assert all(checks.values())==doc['gates'][k]['quality']
        checks.update(parameters=(1-params[k]/params['O']>=budget/100),
                      peak_gib=t[k]['peak_gib']<=t['O']['peak_gib']+.25)
        assert doc['gates'][k]['tests']==checks
        status[k] = all(checks.values()) if m['mode']=='formal' else None
        assert doc['gates'][k]['passed']==status[k]
    return status


def audit(out,save=True):
    doc = read(out/'summary.json')
    root,y = Path(doc['root']),doc['year']
    m = read(root/'protocol.json')
    prior = verify(y)
    if m.get('budget',30)==30:
        names,contrasts,budget,family = NAMES,CONTRASTS,30,6
        assert m['registration']==REG
    else:
        names,budget,family = ['O','V-Auto','W','P-L1'],m['budget'],8
        contrasts = [('V-Auto','O'),('W','O'),('P-L1','O'),('V-Auto','W'),('V-Auto','P-L1')]
        assert budget in (40,50) and m['registration']=='faeae86102e151a1c11eff644555592ee0c43b26e78f54fd2b2be62240fb91a5'
    assert m['methods']==names and doc['budget']==budget
    ids = m['cases']
    assert ids==prior['cases']
    assert sha(root/'protocol.json')==sha(out/'protocol.json')
    for items in [m['files'],doc['analysis'],doc['sources']]:
        for file,digest in items.items():
            assert sha(Path(file))==digest,file
    assert sha(Path(m['original']['path']))==old.CHECKPOINT[y]==m['original']['sha256']
    assert sha(old.GROUPS[y])==old.GROUP_HASH[y]
    records = {c:read(root/'scores'/(c+'.json')) for c in ids}
    hm = read(B/str(y)/'hashes.json')
    for k in names:
        if k in ('O','E'):
            continue
        tag = k if k=='V-Fixed' else k+'-'+str(budget)
        assert m['variants'][k]['tensors_sha256']==hashlib.sha256(json.dumps(hm[tag],sort_keys=True).encode()).hexdigest()
    paired = rows(out/'paired.csv')
    assert [r['case'] for r in paired]==ids
    for row in paired:
        c = row['case']
        for k in names:
            assert sha(root/k/(c+'.nii.gz'))==records[c]['masks_sha256'][k]
            for f,v in records[c]['scores'][k].items():
                assert float(row[k+'_'+f])==v
    groups = old.fixed_groups(y,ids,records)
    groups['all'] = ids
    if y==2021:
        pilot = read(Path('results/brats2021/analysis/2026-12-17-residual-subspace/protocol.json'))
        assert len(pilot['cases'])==22
        groups['without_pilot'] = [c for c in ids if c not in pilot['cases']]
    assert groups==read(out/'groups.json')
    intervals = compare_quality(doc['quality'],groups,records,names,contrasts,family)
    monitor = get_monitor(root,m)
    times = timing(root,m,doc['timing'],out,names,contrasts)
    gates = decisions(m,doc,names,budget)
    events,parts = rows(out/'regions.csv'),rows(out/'components.csv')
    assert len(events)==len(ids)*3*len(names)
    with Pool(4) as pool:
        checked = sum(pool.imap(recheck_components,[(root,y,c,[e for e in events if e['case']==c],
                                      [x for x in parts if x['case']==c],names) for c in ids]))
    assert checked==len(parts)
    replay = rows(out/'replay.csv')
    assert len(replay)==(3 if budget==30 else 1)*len(ids)
    for e in replay:
        assert sha(Path(e['path']))==e['sha256']
    checks = [read(root/'checked'/(c+'.json')) for c in ids]
    result = dict(year=y,run=root.name,monitor=monitor,**times,
        intervals=intervals,raw_labels=len(ids),masks=len(ids)*len(names),regions=len(events),
        components=checked,max_hd95_error=max(x['max_error'] for x in checks),
        prior_masks=len(replay),prior_differences=sum(int(r['different_voxels'])>0 for r in replay),
        prior_voxel_differences=sum(int(r['different_voxels']) for r in replay),decisions=gates,
        verifier=sha(Path(__file__)),summary=sha(out/'summary.json'))
    if save:
        with (out/'audit.json').open('x') as f:
            json.dump(result,f,indent=2)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    audit(Path(sys.argv[1]),'--verify' not in sys.argv)
