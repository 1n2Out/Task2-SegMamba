"""Offline equal-budget replay and separate five-fold threshold transfer."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path('../common').resolve()))
from brats2020.data import write_json
from brats2021 import data

ROOT=Path('results/brats2021/analysis')
BASE=ROOT/'2026-12-15-window-budget'
METHODS=('R1','R2','R3','R4')
BUDGETS=(9,18,37)
KEYS=[r+'_'+m for m in ('dice','hd95_mm') for r in ('macro','WT','TC','ET')]


def read(p):
    return json.loads(p.read_text())


def write_table(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def fold_choices(scores):
    n=len(scores)
    folds=np.empty(n,dtype=int)
    thresholds=[]
    flagged=np.zeros(n,dtype=bool)
    for f,test in enumerate(np.array_split(np.random.default_rng(42).permutation(n),5)):
        folds[test]=f
        other=np.delete(scores,test)
        cutoff=np.sort(other)[-(len(other)//10)]
        thresholds.append(float(cutoff))
        flagged[test]=scores[test]>=cutoff
    return folds,thresholds,flagged


def risk_first(out,ids):
    rows=[read(out/'scores'/f'{c}.json') for c in ids]
    assert all(r['case']==c and r['equal'] and r['windows']==8 for c,r in zip(ids,rows))
    cutoffs={}
    scores={}
    for key in METHODS:
        a=np.array([r[key] for r in rows],dtype=np.float64)
        assert np.isfinite(a).all()
        scores[key]=-a if key=='R1' else a
        folds,cutoffs[key],flags=fold_choices(scores[key])
        order=np.argsort(-scores[key],kind='stable')
        for rank,i in enumerate(order,1):
            rows[i].update({'fold':int(folds[i]),key+'_rank':rank,key+'_trigger':int(flags[i])})
    write_table(out/'risks.csv',rows)
    write_json(out/'cutoffs.json',cutoffs)
    return rows,scores


def metrics(rows,indices,ids,low,small):
    a=set(map(int,indices))
    def v(key):
        return np.array([float(r[('orig_' if i in a else 'E2_')+key]) for i,r in enumerate(rows)])
    result={k:float(v(k).mean()*(100 if 'dice' in k else 1)) for k in KEYS}
    et=v('ET_target_voxels')
    pred=v('ET_prediction_voxels')
    pos=et>0
    fp=~pos & (pred>0)
    result.update(et_fp_n=int(fp.sum()),et_fp_voxels=int(pred[fp].sum()),et_fp_ids=ids[fp].tolist(),
        et_blank=int((pos & (pred==0)).sum()), et_nonempty_zero=int((pos & (pred>0) & (v('ET_dice')==0)).sum()),
        et_positive_dice=float(v('ET_dice')[pos].mean()*100),small_et_dice=float(v('ET_dice')[small].mean()*100),
        low_tc_dice=float(v('TC_dice')[low].mean()*100))
    return result


def interval(values):
    return np.percentile(values,[2.5,97.5]).tolist()


def main(out):
    ids=data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')['splits']['val']
    assert ids==sorted(ids)==read(out/'protocol.json')['cases'] and len(set(ids))==187
    n=len(ids)
    risks,signals=risk_first(out,ids)
    with (BASE/'paired_patients.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert [r['patient_id'] for r in rows]==ids
    assert all(int(r['E2_ET_prediction_voxels'])==s['R1'] and int(r['E2_WT_prediction_voxels'])==s['WT'] for r,s in zip(rows,risks))
    ids=np.asarray(ids)
    small=np.isin(ids,read(ROOT/'2026-12-05-lightweight-decoder2/val_statistics.json')['small_et_ids'])
    low=np.isin(ids,read(ROOT/'2026-12-11-tc-wt-margin/protocol.json')['low_tc'])
    assert small.sum()==90 and low.sum()==37
    def levels(ix):
        return metrics(rows,ix,ids,low,small)
    diff=np.array([[float(r['orig_'+key])-float(r['E2_'+key]) for key in KEYS] for r in rows])
    diff[:,:4]*=100
    d=diff[:,0]
    h=diff[:,4]
    assert abs(d.mean()-.21436091151567635)<1e-9
    keep=ids!='BraTS2021_01435'
    assert keep.sum()==186 and (d>1).sum()==15
    def result(ix):
        k=len(ix)
        mask=np.isin(np.arange(n),ix)
        net=(diff[mask].sum(0)/n).tolist()
        return dict(n=k,mean_windows=8+18*k/n,improve=int((d[ix]>0).sum()),worse=int((d[ix]<0).sum()),
            hit_over_1=int((d[ix]>1).sum()), without_01435=float(d[mask&keep].sum()/186),
            delta_vs_E2=dict(zip(KEYS,net)),levels=levels(ix))
    selections=[]
    policy={}
    for key,score in list(signals.items())+[('oracle',d)]:
        order=np.argsort(-score,kind='stable')
        policy[key]={}
        for k in BUDGETS:
            ix=order[:k]
            policy[key][str(k)]=result(ix)
        if key!='oracle':
            ix=np.flatnonzero([s[key+'_trigger'] for s in risks])
            policy[key]['fold']=result(ix)
            policy[key]['fold']['same_n_R1_gain']=float(d[np.argsort(-signals['R1'],kind='stable')[:len(ix)]].sum()/n)
            policy[key]['fold']['same_n_random_gain']=float(d.mean()*len(ix)/n)
    for i,c in enumerate(ids):
        selections.append(dict(case=c,delta_dice_pp=float(d[i]),delta_hd95_mm=float(h[i]),
            **{k+'_rank':risks[i][k+'_rank'] for k in METHODS},
            **{k+'_trigger':risks[i][k+'_trigger'] for k in METHODS}))
    write_table(out/'paired.csv',selections)
    # Resample patients jointly, repeating the quota-based selection for each draw.
    samples=np.random.default_rng(42).integers(0,n,size=(10000,n))
    boot={}
    for key,score in signals.items():
        # Stable ties use original case ID, also when an ID is drawn twice.
        rank=np.argsort(np.argsort(-score,kind='stable'),kind='stable')
        take=np.take_along_axis(samples,np.argsort(rank[samples],axis=1)[:,:18],axis=1)
        boot[key]=d[take].sum(1)/n
    random=d[samples].mean(1)*18/n
    for key in signals:
        r=policy[key]['18']
        r.update(gain_ci95=interval(boot[key]),vs_R1_ci95=interval(boot[key]-boot['R1']),
                 vs_random_ci95=interval(boot[key]-random))
    policy['R0']={str(k):dict(dice_gain_pp=float(d.mean()*k/n),hd95_change_mm=float(h.mean()*k/n),
                         hit_over_1=float((d>1).sum()*k/n),without_01435=float(d[keep].mean()*k/n)) for k in BUDGETS}
    summary=dict(n=n,epoch=100,split='val',units='Dice levels %, Dice changes pp, HD95 mm',
        main_budget=18,bootstrap='10000 paired draws with reranking, seed 42',
        risk_sha256=hashlib.sha256((out/'risks.csv').read_bytes()).hexdigest(),
        E2=levels([]),original=levels(range(n)),policies=policy)
    write_json(out/'summary.json',summary)
    for key in METHODS:
        for k,m in policy[key].items():
            print(key,k,m['n'],m['delta_vs_E2']['macro_dice'],m['delta_vs_E2']['macro_hd95_mm'],
                  m['improve'],m['hit_over_1'],m['without_01435'],m['levels']['et_fp_n'])


if __name__=='__main__':
    main(Path(sys.argv[1]))
