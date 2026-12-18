"""Audit changed convolutions only. One multiply-accumulate is one MAC."""
from study import B,read,rows

SPECTRA = B.parent/'2026-12-18-高参数卷积响应谱与压缩上限审计'


def costs(meta):
    y = meta['year']
    folder = SPECTRA/str(y)
    levels = rows(folder/'summary.csv')
    windows = read(folder/'complete.json')['windows']
    assert windows==144 and len(levels)==8
    shape = {r['layer']:r for r in rows(folder/'layers.csv')}
    arms = meta['methods']
    result,by_layer,by_block = {},[],[]
    parent = meta['variants']['O']['parameters']
    for k in arms:
        variant = meta['variants'][k]
        plan = variant['plan']
        total = parent-variant['parameters']
        part = []
        for r in levels:
            layer = r['layer']
            block,name,_ = layer.rsplit('.',2)
            n_in,n_out = int(r['cin']),int(r['cout'])
            location = int(r['positions'])//windows
            size = list(map(int,shape[layer]['output'].split('x')))
            assert size[:2]==[1,n_out] and size[2]*size[3]*size[4]==location
            assert int(r['parameters'])==n_in*n_out*27
            orig = int(r['parameters'])
            new,rank,op = orig,None,'intact'
            if k=='E' and layer.startswith('encoder5.'):
                new,op = 0,'bypass'
            elif k=='P-L1':
                rank,op = len(plan['keep'][block]),'keep_channels'
                n = n_in if name=='conv1' else n_out
                new = n*27*rank
            elif k in ['W','V-Fixed','V-Auto'] and plan['ranks'][layer] is not None:
                rank,op = plan['ranks'][layer],'rank'
                new = rank*(27*n_in+n_out)
            saved = orig-new
            assert saved>=0
            if k in ['W','V-Auto']:
                assert saved==plan['by_layer'][layer]
            part.append(dict(year=y,method=k,layer=layer,op=op,rank_or_kept=rank,
                original=orig,parameters=new,saved=saved,share_pct=100*saved/total if total else 0.,
                positions=location,macs=new*location,saved_macs=saved*location))
        assert sum(x['saved'] for x in part)==total and variant['state_bytes']==4*variant['parameters']
        by_layer.extend(part)
        blocks = {}
        for x in part:
            block = x['layer'].split('.')[0]
            blocks[block] = blocks.get(block,0)+x['saved']
        for block,v in blocks.items():
            by_block.append(dict(year=y,method=k,block=block,saved=v,share_pct=100*v/total if total else 0.,
                                 rank=1+sum(u>v for u in blocks.values()) if total else None))
        result[k] = dict(parameters=variant['parameters'],state_bytes=variant['state_bytes'],
                         saved=total,reduction_pct=100*total/parent,
                         changed_layers=sum(x['saved']>0 for x in part),cpu_build_s=variant['cpu_build_s'],
                         eight_layer_gmacs=sum(x['macs'] for x in part)/1e9,
                         saved_gmacs_per_patch=sum(x['saved_macs'] for x in part)/1e9,
                         saved_gmacs_per_volume=18*sum(x['saved_macs'] for x in part)/1e9)
    assert result['W']['parameters']==result['V-Auto']['parameters']
    return result,by_layer,by_block
