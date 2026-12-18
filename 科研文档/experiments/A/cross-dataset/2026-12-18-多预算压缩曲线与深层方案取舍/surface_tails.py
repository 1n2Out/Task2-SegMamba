"""事后复核几例 HD95 跳变的来源。仅从已保存的正式验证掩膜重算，不移动、校正或删去任何分量。"""
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from spec_d import D,ROOT,METHODS,rows,read,sha,verify
from aggregate import dump,export
from frontier import directory

# Fixed for this retrospective check after both 40% runs. No case is used to reselect a model.
FOCUS={2020:{'BraTS20_Training_361':['WT']},
       2021:{'BraTS2021_01147':['WT'],'BraTS2021_01184':['WT'],
             'BraTS2021_01464':['WT','TC','ET'],'BraTS2021_01664':['ET']}}
CLASSES={'WT':[1,2,4],'TC':[1,4],'ET':[4]}


def surface(mask):
    assert mask.any()
    return np.argwhere(mask & ~binary_erosion(mask))


def measure(y,b):
    f=directory(y,b,True)
    q=read(f/'summary.json')
    m=read(f/'protocol.json')
    root=Path(q['root'])
    assert m['mode']=='formal' and m['split']=='val' and m['cases']==verify(y)['cases']
    assert m['year']==y and q['year']==y and q['budget']==b
    assert read(f/'audit.json')['summary']==sha(f/'summary.json')
    assert sha(f/'protocol.json')==sha(root/'protocol.json')==read(root/'complete.json')['protocol_sha256']
    inputs={n:sha(f/n) for n in ('regions.csv','protocol.json','summary.json','outputs.sha256')}
    files={n:h for h,n in (s.split('  ',1) for s in (f/'outputs.sha256').read_text().splitlines())}
    regions={(t['case'],t['method'],t['region']):t for t in rows(f/'regions.csv') if t['case'] in FOCUS[y]}
    brief,series=[],[]
    for case,selected in FOCUS[y].items():
        assert case in m['cases']
        path=root/'scores'/(case+'.json')
        assert sha(path)==files[str(path.relative_to(root))]
        score=read(path)
        label=ROOT.parent/'datasets/cache'/f'BraTS{y}'/case/'label.npy'
        assert sha(label)==score['gt_sha256']
        truth=np.load(label,mmap_mode='r',allow_pickle=False).transpose(1,2,0)
        pred={}
        for k in METHODS:
            p=root/k/(case+'.nii.gz')
            assert sha(p)==score['masks_sha256'][k]==files[str(p.relative_to(root))]
            nii=nib.load(p)
            assert nii.header.get_zooms()==(1.,1.,1.) and nii.shape==truth.shape
            pred[k]=np.asarray(nii.dataobj)
        # Work within the smallest rectangular box containing the union of all foreground.
        support=truth!=0
        for x in pred.values():
            support|=x!=0
        roi=tuple(slice(t.min(),t.max()+1) for t in np.nonzero(support))
        for reg in selected:
            gt=np.isin(truth[roi],CLASSES[reg])
            gs=surface(gt)
            tree=cKDTree(gs)
            for k,x in pred.items():
                row=regions[case,k,reg]
                v=np.isin(x[roi],CLASSES[reg])
                assert [gt.sum(),v.sum(),(gt&v).sum()]==[int(row[z]) for z in ('target','pred','tp')]
                ps=surface(v)
                forward=tree.query(ps)[0]
                backward=cKDTree(ps).query(gs)[0]
                distances=np.concatenate([forward,backward])
                points=np.arange(900,991)/10
                hd=np.percentile(distances,points)
                q95=hd[np.nonzero(points==95)[0].item()]
                assert abs(q95-float(row['hd95']))<1.e-9
                f20,g20=int((forward>20).sum()),int((backward>20).sum())
                size=len(distances)
                remote=int(row['remote_surface'])
                assert remote<=f20
                tag=dict(year=y,budget=b,case=case,region=reg,method=k)
                brief.append(dict(**tag,macro_dice=score['scores'][k]['macro_dice'],region_dice=row['dice'],
                    hd95_mm=q95,all_surface_points=size,pred_to_truth_gt20=f20,truth_to_pred_gt20=g20,
                    pct_gt20=100*(f20+g20)/size,remote_voxels=row['remote_voxels'],
                    remote_surface_points=remote,pct_remote_surface=100*remote/size))
                series.extend(dict(**tag,percentile=a,distance_mm=h) for a,h in zip(points,hd))
    return brief,series,inputs


def main():
    assert __debug__ and Path.cwd()==ROOT
    stats,series,inputs=[],[],{}
    for y in FOCUS:
        for b in (30,40,50):
            a,z,inputs[f'{y}-{b}']=measure(y,b)
            stats.extend(a)
            series.extend(z)
    assert len(stats)==84 and len(series)==84*91
    for y in FOCUS:
        for case,regs in FOCUS[y].items():
            for r in regs:
                orig=[t for t in stats if t['method']=='O' and t['case']==case and t['region']==r]
                assert len(orig)==3 and all({k:v for k,v in t.items() if k!='budget'}==
                    {k:v for k,v in orig[0].items() if k!='budget'} for t in orig)
    export(D/'surface_summary.csv',stats)
    export(D/'surface_quantiles.csv',series)
    dump(D/'surface_audit.json',dict(post_hoc=True,source=sha(Path(__file__)),inputs=inputs,focus=FOCUS,
         masks_by_region=len(stats),outputs={n:sha(D/n) for n in ['surface_summary.csv','surface_quantiles.csv']}))


if __name__=='__main__':
    main()
