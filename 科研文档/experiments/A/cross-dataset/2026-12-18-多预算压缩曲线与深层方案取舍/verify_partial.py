"""核对 2020 年 40% 档共享卡中断前缀与正式场，仅比较已有预测，不估计分割质量和速度。"""
from pathlib import Path

import nibabel as nib
import numpy as np

from spec_d import ROOT,D,REG,METHODS,verify,sha,rows,read
from aggregate import export,dump


def main():
    assert __debug__ and Path.cwd()==ROOT
    folders=[D/'interrupted-2020-b40', D/'2020-b40']
    records=[read(f/'protocol.json') for f in folders]
    assert [m['mode'] for m in records]==['quality','formal']
    q,r=records
    assert q['registration']==r['registration']==sha(D/'registration.txt')==REG
    assert q['methods']==r['methods']==METHODS
    assert q['year']==r['year']==2020 and q['budget']==r['budget']==40
    assert q['split']==r['split']=='val'
    assert q['cases']==r['cases']==verify(2020)['cases']
    for k in METHODS:
        for field in ('parameters','tensors_sha256'):
            assert q['variants'][k][field]==r['variants'][k][field]
    roots=[ROOT/'results/brats2020/analysis'/m['run'] for m in records]
    assert not (roots[0]/'complete.json').exists()
    assert read(roots[1]/'complete.json')['cases']==55
    artifact=read(folders[0]/'interrupted.json')
    assert artifact['completed']==20 and artifact['eligible_for_primary_analysis'] is False
    prefix=[x['case'] for x in rows(folders[0]/'completed.csv')]
    assert prefix==q['cases'][:20]
    checks=[]
    for root,folder in zip(roots,folders):
        assert sha(root/'protocol.json')==sha(folder/'protocol.json')
        checks.append({name:h for h,name in (z.split('  ',1) for z in (folder/'outputs.sha256').read_text().splitlines())})
    data=[]
    for case in prefix:
        for k in METHODS:
            key=f'{k}/{case}.nii.gz'
            masks=[]
            for hashes,root in zip(checks,roots):
                assert sha(root/key)==hashes[key]
                mask=nib.load(root/key)
                assert mask.shape==(240,240,155)
                masks.append(np.asarray(mask.dataobj))
            diffs=np.where(masks[0]!=masks[1])
            left,right=(a[diffs] for a in masks)
            def delta(labels):
                return int(np.sum(np.isin(left,labels)!=np.isin(right,labels)))
            data.append(dict(case=case,method=k,changed=len(left),WT=delta([1,2,4]),
                TC=delta([1,4]),ET=delta([4])))
    assert len(data)==80
    meta=dict(post_hoc=True,used_for_primary_analysis=False,script=sha(Path(__file__)),
        counts={k:{'masks':20,'different':sum(row['changed']>0 for row in data if row['method']==k),
        'voxels':sum(row['changed'] for row in data if row['method']==k)} for k in METHODS},
        files={f.name:{n:sha(f/n) for n in ('outputs.sha256','protocol.json')} for f in folders})
    export(D/'partial_replay.csv',data)
    meta['output']=sha(D/'partial_replay.csv')
    dump(D/'partial_replay.json',meta)
    print(meta['counts'])


if __name__=='__main__':
    main()
