"""Rebuild locked four-arm models, binding each tensor to P0-1b."""
import hashlib
import json
import time

from spec_d import B,METHODS,locked
import torch
import compression as comp


@torch.no_grad()
def build(y,b):
    assert torch.get_num_threads()==4
    prior,plans = locked(y,b)
    torch.manual_seed(42)
    original,grams = comp.load_parent(y)
    expected = comp.read(B/str(y)/'hashes.json')
    nets,meta = {},{}
    for k in METHODS:
        plan = plans[k]
        start = time.perf_counter()
        net = original if k=='O' else comp.transform(original,grams,k,plan)[0]
        elapsed = time.perf_counter()-start
        hashes = comp.hashes(net)
        if k!='O':
            assert hashes==expected[f'{k}-{b}']
        state = hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
        assert comp.count(net)==(67416196 if k=='O' else plan['parameters'])
        assert len(net.vit.stages[0])==2 and comp.count(net.vit.stages[0])==62976
        assert not net.training and all(not t.requires_grad for t in net.parameters())
        meta[k] = dict(parameters=comp.count(net),state_bytes=sum(t.numel()*t.element_size() for t in net.state_dict().values()),
            plan=plan,tensors_sha256=state,cpu_build_s=elapsed)
        nets[k] = net
        print(y,b,k,meta[k]['parameters'],state,flush=True)
    return prior,nets,meta


if __name__=='__main__':
    from spec_d import JOBS
    from costs import costs
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    for year,budget in JOBS:
        _,nets,meta = build(year,budget)
        total,layers,blocks = costs(dict(methods=METHODS,year=year,variants=meta))
        assert len(layers)==32 and len(blocks)==16
        del nets
    assert not torch.cuda.is_initialized()
