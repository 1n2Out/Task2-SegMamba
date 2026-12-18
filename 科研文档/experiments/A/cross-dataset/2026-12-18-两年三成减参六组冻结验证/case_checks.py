"""Registered difficult cases and empty-region influences, reported without exclusion."""
import sys
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy.ndimage import binary_erosion,label
from scipy.spatial import cKDTree

from study import ARMS,PAIRS,read,rows,sha
from aggregate import export,dump

FOCUS = {2020:[('086','TC'),('281','ET'),('323','ET'),('361','ET')],
         2021:[('01435','ET'),('01551','ET'),('01664','ET'),('01147','WT'),('01366','ET')]}


def target_coverage(root,case,m):
    folder = Path('../datasets/cache')/('BraTS'+str(m['year']))/case
    record = read(root/'scores'/(case+'.json'))
    assert record['gt_sha256']==sha(folder/'label.npy')
    y = np.load(folder/'label.npy').transpose(1,2,0)>0
    idx,n = label(y,np.ones((3,3,3),bool))
    counts = np.bincount(idx.ravel())[1:].tolist()
    assert counts.count(1137)==1
    focus = counts.index(1137)
    def surface(z):
        return np.argwhere(z & ~binary_erosion(z))
    a = surface(y)
    tree = cKDTree(a)
    result = {}
    for k in m['methods']:
        path = root/k/(case+'.nii.gz')
        assert sha(path)==record['masks_sha256'][k]
        pred = np.asarray(nib.load(path).dataobj)>0
        tp = np.bincount(idx[pred],minlength=n+1)[1:].tolist()
        assert sum(tp)==record['scores'][k]['WT_tp']
        b = surface(pred)
        fp,fn = tree.query(b)[0],cKDTree(b).query(a)[0]
        d = np.r_[fp,fn]
        hd = float(np.percentile(d,95))
        assert abs(hd-record['scores'][k]['WT_hd95_mm'])<1e-8
        result[k] = dict(predicted_hits=tp,hits_1137=tp[focus],wt_hd95_mm=hd,total=len(d),
                         pred_to_gt_over20=int(sum(fp>20)),gt_to_pred_over20=int(sum(fn>20)),
                         pct_over20=100*float(np.mean(d>20)))
    return dict(case=case,region='WT',targets=counts,methods=result)


def main(out,arms=ARMS,pairs=PAIRS):
    data = read(out/'summary.json')
    assert sha(out/'summary.json')==read(out/'audit.json')['summary']
    root = Path(data['root'])
    y = data['year']
    m = read(out/'protocol.json')
    db = rows(out/'paired.csv')
    regs = {(r['case'],r['method'],r['region']):r for r in rows(out/'regions.csv')}
    focus,components = [],None
    if y==2021:
        components = target_coverage(root,'BraTS2021_01147',m)
        dump(out/'coverage_01147.json',components)
    for code,region in FOCUS[y]:
        case, = [c for c in m['cases'] if c.endswith('_'+code)]
        patient, = [r for r in db if r['case']==case]
        for k in arms:
            r = regs[case,k,region]
            focus.append(dict(case=case,region=region,method=k,truth=r['target'],pred=r['pred'],hits=r['tp'],
                wt_hits_1137=components['methods'][k]['hits_1137'] if code=='01147' else '',
                remote_voxels=r['remote_voxels'],dice=r['dice'],hd95_mm=r['hd95'],
                macro_delta=float(patient[k+'_macro_dice'])-float(patient['O_macro_dice'])))
    export(out/'focus.csv',focus)
    changes = []
    for a,b in pairs:
        for key in ['WT','TC','ET']:
            prefix = key+'_'
            for row in db:
                va,vb = [int(row[k+'_'+prefix+'voxels']) for k in (a,b)]
                if bool(va)==bool(vb):
                    continue
                def diff(f):
                    return float(row[a+'_'+f])-float(row[b+'_'+f])
                changes.append(dict(case=row['case'],candidate=a,reference=b,region=key,
                    target=row['O_'+prefix+'target'],candidate_voxels=va,reference_voxels=vb,
                    delta_dice=diff(prefix+'dice'),delta_hd95_mm=diff(prefix+'hd95_mm'),
                    contribution_macro_dice=diff(prefix+'dice')/3/len(db),
                    contribution_macro_hd95_mm=diff(prefix+'hd95_mm')/3/len(db)))
    dump(out/'switches.json',dict(count=len(changes),events=changes))
    print('Focus',len(focus),'rows, switches',len(changes))


if __name__=='__main__':
    main(Path(sys.argv[1]))
