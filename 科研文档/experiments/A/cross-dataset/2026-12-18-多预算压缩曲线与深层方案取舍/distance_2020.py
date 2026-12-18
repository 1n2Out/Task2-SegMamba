"""事后核查 2020 年 40% 档剪枝的远处 ET 计数突降。只读三个完整正式场，不改预登记指标。

仅在 50 名 ET 阳性者上定义到真值的距离。同时报告整分量与逐体素两种计数。
在引发本次核查的 148 上，用第二种距离算法验证各分量的最小距离和近远分布。
"""
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
from scipy.ndimage import label,distance_transform_edt
from scipy.spatial import cKDTree

from spec_d import ROOT,D,METHODS,read,rows,sha,verify
from frontier import directory
from aggregate import dump,export

FOCUS='BraTS20_Training_148'


def prepare(b):
    folder=directory(2020,b,True)
    report=read(folder/'summary.json')
    assert sha(folder/'summary.json')==read(folder/'audit.json')['summary']
    m=read(folder/'protocol.json')
    assert m['split']=='val' and m['mode']=='formal' and m['cases']==verify(2020)['cases']
    root=Path(report['root'])
    assert read(root/'complete.json')['protocol_sha256']==sha(folder/'protocol.json')
    hashes={f:h for h,f in (x.split('  ',1) for x in (folder/'outputs.sha256').read_text().splitlines())}
    data={(x['case'],x['method']):x for x in rows(folder/'regions.csv') if x['region']=='ET'}
    detail={(x['method'],int(x['component'])):x for x in rows(folder/'components.csv')
            if x['case']==FOCUS and x['region']=='ET'}
    return root,hashes,data,detail


def measure(case,scenes):
    masks,reference,details={}, {}, {}
    label_file=ROOT.parent/'datasets/cache/BraTS2020'/case/'label.npy'
    label_hash=sha(label_file)
    for b,(root,digests,records,cc) in scenes.items():
        score=root/'scores'/(case+'.json')
        assert sha(score)==digests[str(score.relative_to(root))]
        assert read(score)['gt_sha256']==label_hash
        for k in METHODS:
            file=root/k/(case+'.nii.gz')
            assert sha(file)==digests[str(file.relative_to(root))]
            nii=nib.load(file)
            assert nii.header.get_zooms()==(1.,1.,1.)
            masks[b,k]=np.asarray(nii.dataobj)==4
            reference[b,k]=records[case,k]
        if case==FOCUS:
            details[b]=cc
    gt=np.load(label_file,mmap_mode='r',allow_pickle=False).transpose(1,2,0)==4
    assert gt.any() and gt.shape==(240,240,155)
    support=gt.copy()
    for x in masks.values():
        support|=x
    roi=tuple(slice(t.min(),t.max()+1) for t in np.nonzero(support))
    gt=gt[roi]
    distance=distance_transform_edt(~gt)
    if case==FOCUS:
        tree=cKDTree(np.argwhere(gt))
    results,components,pruned=[],[],{}
    for (b,k),mask in masks.items():
        x=mask[roi]
        info=reference[b,k]
        assert [int(info[f]) for f in ['target','pred','tp']]==[gt.sum(),x.sum(),(gt&x).sum()]
        idx,n=label(x,np.ones((3,3,3),bool))
        hit=np.bincount(idx[gt],minlength=n+1)
        size=np.bincount(idx.ravel(),minlength=n+1)
        far=np.bincount(idx[distance>20.],minlength=n+1)
        unique=(hit==0)
        unique[0]=False
        remote=unique&(size==far)
        assert unique.sum()==int(info['disjoint']) and size[unique].sum()==int(info['disjoint_voxels'])
        assert remote.sum()==int(info['remote']) and size[remote].sum()==int(info['remote_voxels'])
        direct=far[1:].sum()
        assert direct==np.count_nonzero(x&(distance>20.))
        results.append(dict(case=case,budget=b,method=k,registered=int(size[remote].sum()),
            voxelwise=int(direct),other_disjoint=int(far[unique&~remote].sum()),
            in_overlapping_components=int(far[1:][hit[1:]>0].sum()),
            disjoint_total=int(size[unique].sum()),all_fp=int((x&~gt).sum()),hd95_mm=info['hd95']))
        r=results[-1]
        assert r['registered']+r['other_disjoint']+r['in_overlapping_components']==r['voxelwise']<=r['all_fp']
        if case==FOCUS:
            other=tree.query(np.argwhere(x))[0]
            np.testing.assert_allclose(other,distance[x],atol=1e-10,rtol=0)
            for i in range(1,n+1):
                shortest=float(other[idx[x]==i].min())
                if unique[i]:
                    checked=details[b][k,i]
                    assert int(checked['voxels'])==size[i] and abs(float(checked['min_mm'])-shortest)<1e-9
                components.append(dict(budget=b,method=k,component=i,voxels=int(size[i]),hits=int(hit[i]),
                    min_mm=shortest,far_voxels=int(far[i]),registered=int(remote[i])))
            if k=='P-L1':
                pruned[b]=idx
    related=[]
    if case==FOCUS:
        # Count every nonzero spatial intersection with the largest disjoint 40% component.
        focus=max((x for x in components if x['budget']==40 and x['method']=='P-L1' and x['hits']==0),
                  key=lambda x:x['voxels'])
        for b in [30,50]:
            labels=pruned[b][pruned[40]==focus['component']]
            assert labels.size==focus['voxels']
            for j,num in enumerate(np.bincount(labels)):
                if num:
                    related.append(dict(component40=focus['component'],size40=focus['voxels'],budget=b,
                        other_component=j,intersection=int(num)))
    return results,components,related


def main(folder):
    assert __debug__ and Path.cwd()==ROOT and not folder.exists()
    scenes={b:prepare(b) for b in [30,40,50]}
    ids=read(directory(2020,30,True)/'groups.json')['positive']
    assert len(ids)==50 and FOCUS in ids
    for b in scenes:
        assert ids==read(directory(2020,b,True)/'groups.json')['positive']
    results,details,cross=[],[],[]
    for case in ids:
        data,parts,intersections=measure(case,scenes)
        results.extend(data)
        details.extend(parts)
        cross.extend(intersections)
    assert len(results)==600 and cross
    totals=[]
    for b in scenes:
        for k in METHODS:
            records=[r for r in results if r['budget']==b and r['method']==k]
            focus,=[x for x in records if x['case']==FOCUS]
            assert len(records)==50
            sums={f:sum(x[f] for x in records)
                  for f in ('registered','voxelwise','other_disjoint','in_overlapping_components','all_fp')}
            risk,=[z for z in rows(directory(2020,b,True)/'risks.csv') if z['region']=='ET' and z['method']==k]
            assert int(risk['remote_voxels'])==sums['registered']
            totals.append(dict(budget=b,method=k,n_positive=len(records),**sums,
                focus_registered=focus['registered'],focus_voxelwise=focus['voxelwise'],
                focus_hd95=focus['hd95_mm'],registered_without_focus=sums['registered']-focus['registered']))
    folder.mkdir(parents=True,exist_ok=False)
    for name,data in [('positive',results),('summary',totals),('components_148',details),('overlap_148',cross)]:
        export(folder/(name+'.csv'),data)
    dump(folder/'audit.json',dict(post_hoc=True,only_et_positive=True,year=2020,case=FOCUS,
        rows=len(results),threshold_mm=20,connectivity=26,code=sha(Path(__file__)),
        inputs={str(b):{key:sha(directory(2020,b,True)/key) for key in
                ['outputs.sha256','groups.json','regions.csv','components.csv','risks.csv']} for b in scenes},
        outputs={p.name:sha(p) for p in folder.glob('*.csv')}))


if __name__=='__main__':
    main(Path(sys.argv[1]))
