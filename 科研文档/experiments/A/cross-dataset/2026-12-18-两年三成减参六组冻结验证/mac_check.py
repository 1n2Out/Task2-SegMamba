"""Supplementary accounting. Directly count executed Conv3d kernels in four CPU blocks.

The partial MAC totals only cover the eight compressible paths and their new
projections. Unchanged shortcuts, activation functions, norms and Mamba are excluded.
"""
from pathlib import Path
import sys
import torch

from study import B,HERE,REG,read,sha
from prepare import prepare,v
from costs import costs
from aggregate import dump,export


@torch.inference_mode()
def run(y):
    _,_,nets,meta = prepare(y)
    ref,expected,_ = costs(meta)
    dims = read(B/str(y)/'checks.json')['inputs']
    output_shapes = read(B/str(y)/'checks.json')['models']['V-Fixed']['output_shapes']
    gen = torch.Generator().manual_seed(42)
    x = {k:torch.randn(*shape,generator=gen) for k,shape in dims.items()}
    seen = []
    for k,net in nets.items():
        for block in dims:
            module = net.get_submodule(block)
            def capture(path):
                def visit(op,args,out):
                    assert len(args)==1 and op.bias is None and op.groups==1
                    assert args[0].shape[0]==1 and tuple(out.shape[2:])==tuple(x[block].shape[2:])
                    params = op.weight.numel()
                    count = out.numel()*op.weight[0].numel()
                    seen.append(dict(year=y,method=k,block=block,path=path,parameters=params,
                        shape='x'.join(map(str,out.shape)),kernel=op.kernel_size[0],macs=count))
                return visit
            hooks = [op.register_forward_hook(capture(name)) for name,op in module.named_modules()
                     if name.startswith(('conv1.','conv2.')) and isinstance(op,torch.nn.Conv3d)]
            out = module(x[block])
            assert list(out.shape)==output_shapes[block] and torch.isfinite(out).all()
            for h in hooks:
                h.remove()
        executed = [r for r in seen if r['method']==k]
        for row in [r for r in expected if r['method']==k]:
            block,path,_ = row['layer'].rsplit('.',2)
            subset = [r for r in executed if r['block']==block and r['path'].split('.')[0]==path]
            assert sum(r['macs'] for r in subset)==row['macs']
            assert sum(r['parameters'] for r in subset)==row['parameters']
        assert sum(r['macs'] for r in executed)==round(1e9*ref[k]['eight_layer_gmacs'])
        print('Executed',y,k,len(executed),ref[k]['eight_layer_gmacs'],flush=True)
    return seen,[dict(year=y,method=k,**{f:v for f,v in r.items() if f!='cpu_build_s'}) for k,r in ref.items()]


if __name__=='__main__':
    output = Path(sys.argv[1])
    assert __debug__ and not torch.cuda.is_initialized()
    with v.prev.configure_cpu_threads(4):
        raw,summary = [],[]
        for y in [2020,2021]:
            a,b = run(y)
            raw.extend(a)
            summary.extend(b)
    assert not torch.cuda.is_initialized()
    output.mkdir(parents=True,exist_ok=False)
    export(output/'executed.csv',raw)
    export(output/'counts.csv',summary)
    dump(output/'check.json',dict(registration=REG,blocks=48,calls=len(raw),seed=42,
         sources={name:sha(HERE/name) for name in ['prepare.py','mac_check.py','costs.py','study.py']},
         outputs={name:sha(output/name) for name in ['executed.csv','counts.csv']}))
