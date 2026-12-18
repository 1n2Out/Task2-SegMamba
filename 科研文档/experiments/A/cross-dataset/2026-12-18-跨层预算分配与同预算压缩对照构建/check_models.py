"""Instantiate and check actual compressed modules, using CPU synthetic inputs only."""
import argparse
from time import perf_counter

import torch

from budget import BUDGETS, BLOCKS, KEYS, TOTAL, bounds
from build_plans import location, save, check_lock
from compression import VSCAN, HERE, read, count, sha, hashes, load_parent, transform


def verify_forward(net, x):
    shapes = {}
    for block in BLOCKS:
        y = net.get_submodule(block)(x[block])
        assert tuple(y.shape)==(1,net.get_submodule(block).conv3.conv.out_channels,*x[block].shape[2:])
        assert torch.isfinite(y).all()
        shapes[block] = list(y.shape)
    return shapes


def verify_surgery(net,parent,kind,plan,grams,diagnostics):
    excluded = set()
    for k in KEYS:
        block,slot,_ = k.rsplit('.',2)
        src = parent.get_submodule(k)
        if kind=='P-L1':
            idx = plan['keep'][block]
            modified = net.get_submodule(k)
            axis = 0 if slot=='conv1' else 1
            assert torch.equal(src.weight.index_select(axis,torch.tensor(idx)),modified.weight)
            assert len(idx)==net.get_submodule(block).norm1.num_features
        else:
            r = plan['ranks'][k]
            if r is None:
                continue
            a,b = net.get_submodule(block+'.'+slot)
            assert a.weight.shape==(r,src.in_channels,3,3,3)
            assert b.weight.shape==(src.out_channels,r,1,1,1)
            u = b.weight.double().flatten(1)
            assert (u.T@u-torch.eye(r)).abs().max().item()<1e-5
            # Compare the stored FP32 factors with the original projected kernel.
            err = torch.linalg.norm(a.weight.double().flatten(1)-u.T@src.weight.double().flatten(1))
            assert err < 1e-5*torch.linalg.norm(src.weight.double())
            g = grams[k]
            loss = 1.0 - float(torch.trace(u.T@g@u)/torch.trace(g))
            assert abs(loss-diagnostics[k]['variance_error']) < 1e-5
            if kind=='V-Auto':
                assert abs(plan['loss'][k]-diagnostics[k]['variance_error'])<1e-9
        excluded.add(k+'.weight')
    state = net.state_dict()
    source = parent.state_dict()
    for key,tensor in source.items():
        if key not in excluded:
            assert torch.equal(tensor,state[key]),key
    assert all(torch.isfinite(x).all() for x in state.values())
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    return len(source)-len(excluded)


@torch.no_grad()
def run_checks(year,run):
    start=perf_counter()
    out=location(year,run)
    a,p=read(out/'allocation.json'),read(out/'pruning.json')
    parent,grams=load_parent(year)
    orig=hashes(parent)
    gen=torch.Generator().manual_seed(42)
    sides=dict(zip(BLOCKS,(32,16,16,8)))
    x={k:torch.randn(1,parent.get_submodule(k).conv1.conv.in_channels,*([sides[k]]*3),generator=gen)
       for k in BLOCKS}
    ref=verify_forward(parent,x)
    assert count(parent)==TOTAL
    cases=[('V-Fixed',None,a['fixed'])]
    for b in BUDGETS:
        for kind in ('V-Auto','W','P-L1'):
            cases.append((kind,b,(p if kind=='P-L1' else a)['budgets'][str(b)]))
    records,signatures={},{}
    for kind,budget,plan in cases:
        name=kind if budget is None else f'{kind}-{budget}'
        net,diag=transform(parent,grams,kind,plan)
        identical=verify_surgery(net,parent,kind,plan,grams,diag)
        actual=count(net)
        if budget is None:
            assert actual==47005828
            assert hashes(net.encoder5.layer)==read(VSCAN/str(year)/'protocol.json')['factor_sha']
        else:
            lo,hi=bounds(budget)
            assert lo<=TOTAL-actual<=hi
        assert verify_forward(net,x)==ref
        signatures[name]=hashes(net)
        records[name]=dict(actual_parameters=actual,fp32_parameter_bytes=4*actual,unchanged_tensors=identical,
                           output_shapes=ref,finite=True,diagnostics=diag)
        del net
        print(year,name,actual,'checked',round(perf_counter()-start,1),'s',flush=True)
    assert hashes(parent)==orig
    assert all(records[f'V-Auto-{b}']['actual_parameters']==records[f'W-{b}']['actual_parameters'] for b in BUDGETS)
    save(out/'hashes.json',signatures)
    save(out/'checks.json',dict(year=year,seconds=perf_counter()-start,check_code=sha(HERE/'check_models.py'),
            lock=sha(out/'plans.sha256'),original_unchanged=True,legacy_factors_match=True,
            forward_scope='four real residual blocks, synthetic CPU float32 inputs, no Mamba execution',
            inputs={k:list(v.shape) for k,v in x.items()},models=records))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run')
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    assert __debug__ and not torch.cuda.is_initialized()
    for y in (2020,2021):
        check_lock(location(y,args.run))
    for y in (2020,2021):
        run_checks(y,args.run)
    assert not torch.cuda.is_initialized()
