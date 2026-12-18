"""补充复算。用矩阵迹核对既有 W 和 V 的两类相对平方误差，不改变秩或产生新权重。"""
from pathlib import Path
import sys

import numpy as np
import torch

from spec_d import B,D,ROOT,read,rows,sha,verify
from aggregate import dump,export

A=B.parent/'2026-12-18-高参数卷积响应谱与压缩上限审计'


def project(matrix,base):
    """返回按 base 的正交特征向量从大到小排列的相对能量尾和。"""
    variance=np.einsum('ij,ij->j',base,matrix@base)
    assert np.isclose(variance.sum(),np.trace(matrix),atol=1e-10,rtol=1e-12)
    return 1.-np.cumsum(variance[::-1])/np.trace(matrix)


def year_check(y):
    prior=verify(y)
    folder=B/str(y)
    stats=read(folder/'checks.json')['models']
    proto=read(folder/'protocol.json')
    parent=ROOT/f'results/brats{y}/segmamba-baseline/best.pth'
    run=read(A/str(y)/'audit.json')['run']
    data=ROOT/f'results/brats{y}/analysis'/run/'moments.npz'
    assert sha(data)==proto['moments']
    assert sha(parent)==proto['parent']==prior['original']['sha256']
    state=torch.load(parent,map_location='cpu',weights_only=True)['model']
    plans=read(folder/'allocation.json')
    traces={}
    with np.load(data,allow_pickle=False) as grams:
        for layer in sorted(grams.files):
            kernel=state[layer+'.weight'].numpy().astype(np.float64)
            w=kernel.reshape(kernel.shape[0],-1)
            m={'weight':w@w.T,'variance':grams[layer].astype(np.float64)}
            assert m['weight'].shape==m['variance'].shape
            traces[layer]={}
            for obj,g in m.items():
                values,base=np.linalg.eigh(g)
                assert values[0]>=-1e-7*values[-1]
                traces[layer][obj]={loss:project(q,base) for loss,q in m.items()}
    assert len(traces)==8
    raw,means=[],[]
    for b in (30,40,50):
        capacity,=[r for r in rows(D/'capacity.csv') if int(r['year'])==y and int(r['budget'])==b]
        for method in ['V-Auto','W']+(['V-Fixed'] if b==30 else []):
            fixed=method=='V-Fixed'
            diag=stats[method if fixed else f'{method}-{b}']['diagnostics']
            obj='weight' if method=='W' else 'variance'
            plan=plans['fixed'] if fixed else plans['budgets'][str(b)]
            group=[]
            for layer,t in traces.items():
                rank=plan['ranks'].get(layer)
                assert (rank is not None)==(layer in diag)
                if rank is not None:
                    assert rank==diag[layer]['rank']
                numbers={}
                for basis in ['weight','variance']:
                    v=t[obj][basis][rank-1] if rank is not None else 0.
                    old=diag[layer][basis+'_error'] if rank is not None else 0.
                    assert 0.<=v<=1. and abs(v-old)<1e-9
                    numbers[basis+'_pct']=100*v
                    numbers[basis+'_abs_error']=abs(v-old)
                group.append(dict(year=y,budget=b,method=method,layer=layer,rank=rank,**numbers))
            raw.extend(group)
            row=dict(year=y,budget=b,method=method,changed_layers=len(diag),
                     **{f:np.mean([r[f] for r in group]) for f in ('weight_pct','variance_pct')})
            key={'V-Auto':'calibration_auto_pct','W':'calibration_weight_pct','V-Fixed':'fixed_pct'}[method]
            assert abs(row['variance_pct']-float(capacity[key]))<1.e-8
            means.append(row)
    return raw,means,dict(grams=proto['moments'],parent=proto['parent'],plans=sha(folder/'allocation.json'),
                          checks=sha(folder/'checks.json'))


if __name__=='__main__':
    assert __debug__ and not torch.cuda.is_initialized() and Path.cwd()==ROOT
    torch.set_num_threads(4)
    output=Path(sys.argv[1])
    assert not output.exists()
    layers,table,inputs=[],[],{}
    for year in [2020,2021]:
        records,means,inputs[year]=year_check(year)
        layers.extend(records)
        table.extend(means)
    assert len(layers)==112 and len(table)==14 and not torch.cuda.is_initialized()
    output.mkdir(parents=True,exist_ok=False)
    export(output/'layers.csv',layers)
    export(output/'errors.csv',table)
    dump(output/'check.json',dict(inputs=inputs,cpu_only=True,torch=torch.__version__,numpy=np.__version__,
        code=sha(Path(__file__)),capacity=sha(D/'capacity.csv'),outputs={p.name:sha(p) for p in output.glob('*.csv')},
        max_absolute_error=max(r[f] for r in layers for f in ('variance_abs_error','weight_abs_error'))))
