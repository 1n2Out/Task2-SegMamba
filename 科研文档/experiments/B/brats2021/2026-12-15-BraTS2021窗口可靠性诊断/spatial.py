"""Compare voxel ranking inside E2 WT. Does not assume another window repairs a voxel."""
import csv
import json
from pathlib import Path
import sys
import time

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt

sys.path.insert(0,str(Path('../common').resolve()))
from brats2020.data import write_json
from brats2020.compare import paired_interval
from brats2021 import data

BASE=Path('results/brats2021/analysis')
REF=BASE/'2026-12-08-boundary-pilot/segmamba-baseline-val/predictions'
E2=BASE/'2026-12-15-window-budget/E2'
SIGNALS=('R2','R3','R4','edge','uniform')


def mass(values, good, bad):
    # Fractional equal allocation at the cut produces exactly 10% mass even with ties.
    k=len(values)/10
    cut=np.partition(values,-int(np.ceil(k)))[-int(np.ceil(k))]
    chosen=values>cut
    tied=values==cut
    f=(k-chosen.sum())/tied.sum()
    assert -1e-9<=f<=1+1e-9
    return [float(chosen[event].sum()+f*tied[event].sum()) for event in (good,bad)]


def case_row(out,case):
    score=json.loads((out/'scores'/f'{case}.json').read_text())
    pred=np.asanyarray(nib.load(E2/f'{case}.nii.gz').dataobj)
    x,u,y,v=score['box']
    vol=pred[x:u,y:v].transpose(2,0,1)
    wt=vol!=0
    loc=np.nonzero(wt)
    with np.load(out/'maps'/f'{case}.npz') as a:
        assert tuple(a['shape'])==wt.shape
        assert np.array_equal(a['flat'],np.flatnonzero(wt))
        signals={k:a[k] for k in ('R2','R3','R4')}
        assert all(abs(scores.mean(dtype=np.float64)-score[k])<1e-9 for k,scores in signals.items())
        assert (a['count']>=1).all() and (a['count']<=8).all()
        assert (a['R3'][a['count']==1]==0).all()
    # Simple control: shortest distance from each predicted class to any other label.
    roi=tuple(slice(max(0,int(c.min())-1),int(c.max())+2) for c in loc)
    box=vol[roi]
    edge=np.zeros(box.shape,dtype=np.float32)
    for label in (1,2,4):
        mask=box==label
        if mask.any():
            edge[mask]=-distance_transform_edt(np.pad(mask,1))[1:-1,1:-1,1:-1][mask]
    signals['edge']=edge[box>0]
    signals['uniform']=np.zeros(score['WT'],dtype=np.float32)
    # Offline evaluation begins here. Neither GT nor original model defined the ROI.
    ref=np.asanyarray(nib.load(REF/f'{case}.nii.gz').dataobj)
    gt=np.load(data.DEFAULT_CACHE_DIR/case/'label.npy',mmap_mode='r').transpose(1,2,0)
    right=ref==gt
    hit=pred==gt
    gain=right & ~hit
    loss=hit & ~right
    key=(loc[1]+x,loc[2]+y,loc[0])
    good,bad=gain[key],loss[key]
    row=dict(case=case,n=score['WT'],single=score['single'],all_good=int(gain.sum()),all_bad=int(loss.sum()),
             good=int(good.sum()),bad=int(bad.sum()))
    assert len(good)==score['WT'] and len(signals['edge'])==score['WT']
    for name,signal in signals.items():
        a,b=mass(signal,good,bad)
        row[name+'_good']=a
        row[name+'_bad']=b
        row[name+'_net_pp']=100*(a-b)/(len(good)*.1)
    return row


def report(out,rows):
    with (out/'spatial.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    result={k:sum(r[k] for r in rows) for k in ('n','single','good','bad','all_good','all_bad')}
    result['patients_single']=sum(r['single']>0 for r in rows)
    result['patients']=len(rows)
    for s in SIGNALS:
        a=sum(r[s+'_good'] for r in rows)
        b=sum(r[s+'_bad'] for r in rows)
        result[s]=dict(good=a,bad=b,pooled_good_recall=a/result['good'],pooled_bad_recall=b/result['bad'],
            net_per_100=paired_interval([r[s+'_net_pp'] for r in rows],10000,42),
            net_minus_edge=paired_interval([r[s+'_net_pp']-r['edge_net_pp'] for r in rows],10000,42),
            net_minus_uniform=paired_interval([r[s+'_net_pp']-r['uniform_net_pp'] for r in rows],10000,42))
    result['R3_minus_R2_net']=paired_interval([r['R3_net_pp']-r['R2_net_pp'] for r in rows],10000,42)
    write_json(out/'spatial.json',result)


if __name__=='__main__':
    out=Path(sys.argv[1])
    ids=data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')['splits']['val']
    assert len(ids)==187 and json.loads((out/'protocol.json').read_text())['cases']==ids
    rows=[]
    for case in ids:
        deadline=time.monotonic()+150
        while not (out/'scores'/f'{case}.json').is_file():
            if '--wait' not in sys.argv or time.monotonic()>deadline:
                raise FileNotFoundError(case)
            time.sleep(2)
        rows.append(case_row(out,case))
        print(len(rows),case,flush=True)
    report(out,rows)
