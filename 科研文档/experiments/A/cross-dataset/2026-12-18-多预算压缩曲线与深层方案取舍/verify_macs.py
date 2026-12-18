"""核验 40% 和 50% 预算在八条可改卷积路径的乘加量。只用合成输入，CPU 四线程。"""
from pathlib import Path
import sys

import torch

from spec_d import B,C,D,JOBS,METHODS,REG,read,rows,sha
from models_d import build
from aggregate import export,dump
from costs import costs


def hook_factory(details,block_name,op_name):
    def hook(module,inputs,output):
        assert module.bias is None and module.groups==1 and len(inputs)==1
        assert output.shape[0]==1 and inputs[0].shape[2:]==output.shape[2:]
        details.append(dict(block=block_name,path=op_name,parameters=module.weight.numel(),
                            shape='x'.join(map(str,output.shape)),kernel=module.kernel_size[0],
                            macs=output.numel()*module.weight[0].numel()))
    return hook


@torch.inference_mode()
def inspect(y,b):
    prior,nets,states=build(y,b)
    assert len(prior['grid'])==18
    old=read(B/str(y)/'checks.json')
    input_shapes=old['inputs']
    output_shapes=old['models']['V-Fixed']['output_shapes']
    totals,layers,_=costs(dict(year=y,methods=METHODS,variants=states))
    generator=torch.Generator().manual_seed(42)
    xs={k:torch.randn(*shape,generator=generator) for k,shape in input_shapes.items()}
    results,log=[],[]
    direct={}
    for name,net in nets.items():
        events=[]
        for block,x in xs.items():
            module=net.get_submodule(block)
            handles=[op.register_forward_hook(hook_factory(events,block,key))
                     for key,op in module.named_modules()
                     if key.startswith(('conv1.','conv2.')) and isinstance(op,torch.nn.Conv3d)]
            try:
                out=module(x)
                assert list(out.shape)==output_shapes[block] and torch.isfinite(out).all()
            finally:
                for h in handles:
                    h.remove()
        assert len(events)==len(set((t['block'],t['path']) for t in events))
        direct[name]=events
        for layer in (r for r in layers if r['method']==name):
            group,conv,_=layer['layer'].rsplit('.',2)
            part=[r for r in events if r['block']==group and r['path'].split('.')[0]==conv]
            assert [r['kernel'] for r in part]==([3,1] if layer['op']=='rank' else [3])
            for col in ['parameters','macs']:
                assert sum(r[col] for r in part)==layer[col]
        raw_bytes=sum(t.numel()*t.element_size() for t in net.state_dict().values())
        t=totals[name]
        assert raw_bytes==t['state_bytes']==4*t['parameters']
        raw_macs=sum(row['macs'] for row in events)
        assert raw_macs==round(1e9*t['eight_layer_gmacs'])
        assert sum(row['macs'] for row in direct['O'])-raw_macs==round(1e9*t['saved_gmacs_per_patch'])
        assert (sum(row['parameters'] for row in direct['O'])-sum(row['parameters'] for row in events)
                ==t['saved'])
        assert len(events)==8+(t['changed_layers'] if name in ('V-Auto','W') else 0)
        log.extend(dict(year=y,budget=b,method=name,**r) for r in events)
        results.append(dict(year=y,budget=b,method=name,conv_calls=len(events),
                     **{k:v for k,v in t.items() if k!='cpu_build_s'}))
    assert direct['W']==direct['V-Auto']
    baseline=[r for r in rows(C/'macs'/'executed.csv') if r['method']=='O' and int(r['year'])==y]
    assert len(baseline)==8
    for row,event in zip(baseline,direct['O']):
        assert all(row[k]==str(v) for k,v in event.items())
    return results,log


def main(folder):
    assert __debug__ and not torch.cuda.is_initialized() and not folder.exists()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    summary,raw=[],[]
    for y,b in JOBS:
        s,l=inspect(y,b)
        summary.extend(s)
        raw.extend(l)
    assert not torch.cuda.is_initialized() and len(summary)==16
    folder.mkdir(parents=True,exist_ok=False)
    export(folder/'counts.csv',summary)
    export(folder/'executed.csv',raw)
    dump(folder/'check.json',dict(registration=REG,seed=42,blocks=len(summary)*4,calls=len(raw),
        cpu_only=True,sha256={f.name:sha(f) for f in (Path(__file__),D/'spec_d.py',D/'models_d.py',
        C/'costs.py',B/'review.sha256',C/'macs'/'executed.csv')},
        outputs={p.name:sha(p) for p in folder.glob('*.csv')}))


if __name__=='__main__':
    main(Path(sys.argv[1]))
