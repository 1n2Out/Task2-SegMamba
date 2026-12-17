"""Post hoc influence of patients and location of WT changes, without model selection."""
from pathlib import Path
import sys
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from analyze import data, table, read, write_rows, digest


def surface_check(args):
    out,c = args
    gt = np.load(data.DEFAULT_CACHE_DIR/c/'label.npy',mmap_mode='r').transpose(1,2,0)>0
    masks = {k:np.asarray(nib.load(out/k/(c+'.nii.gz')).dataobj)>0 for k in 'GPT'}
    pos = np.where(gt | masks['G'] | masks['P'] | masks['T'])
    sl = tuple(slice(max(0,int(v.min())-1),int(v.max())+2) for v in pos)
    gt = gt[sl]
    g = masks['G'][sl]
    def surface(m):
        return m ^ binary_erosion(m)
    gs = surface(gt)
    dist = distance_transform_edt(~gs)
    rows = []
    for k in 'GPT':
        p = masks[k][sl]
        ps = surface(p)
        a,b = dist[ps],distance_transform_edt(~ps)[gs]
        rows.append(dict(case=c,method=k,hd95=np.percentile(np.r_[a,b],95),
            pred_to_gt95=np.percentile(a,95),gt_to_pred95=np.percentile(b,95),
            pred_surface=len(a),gt_surface=len(b),pred_far=int((a>2).sum()),gt_far=int((b>2).sum()),
            wt_add_true=int((p & ~g & gt).sum()),wt_add_false=int((p & ~g & ~gt).sum()),
            wt_lost_true=int((~p & g & gt).sum()),wt_lost_false=int((~p & g & ~gt).sum())))
    return rows


def main(out):
    from concurrent.futures import ProcessPoolExecutor
    db = table(out/'paired.csv')
    assert list(db)==read(out/'protocol.json')['cases']
    with ProcessPoolExecutor(6) as pool:
        rows = sum(pool.map(surface_check,[(out,c) for c in db]),[])
    for r in rows:
        assert abs(r['hd95']-float(db[r['case']][r['method']+'_WT_hd95_mm']))<1e-8
    write_rows(out/'wt_surface.csv',rows)
    influence = {}
    for k in 'IPNT':
        influence[k] = {}
        for metric in ('macro_dice','macro_hd95_mm','WT_hd95_mm','TC_hd95_mm','ET_hd95_mm'):
            values = np.array([float(r[k+'_'+metric])-float(r['G_'+metric]) for r in db.values()])
            influence[k][metric] = dict(mean=values.mean(),leave_one_out={c:np.delete(values,i).mean()
                for i,c in enumerate(db)})
    data.write_json(out/'sensitivity.json',dict(pairs=influence,script=digest(Path(__file__))))


if __name__=='__main__':
    main(Path(sys.argv[1]))
