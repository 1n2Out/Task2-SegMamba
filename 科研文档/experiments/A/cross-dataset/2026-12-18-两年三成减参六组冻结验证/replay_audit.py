"""Post hoc numerical reproducibility. Keep all main contrasts within their original run."""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import nibabel as nib

from study import read,sha,verify
from aggregate import dump,export
from effects import FIELDS,effect


def check(input_data):
    c,pairs = input_data
    series = {}
    def fetch(ref):
        base,key = ref
        if ref not in series:
            rec = read(base/'scores'/(c+'.json'))
            file = base/key/(c+'.nii.gz')
            assert rec['masks_sha256'][key]==sha(file)
            s = rec['scores'][key]
            series[ref] = (rec['gt_sha256'],s,np.asarray(nib.load(file).dataobj))
        return series[ref]
    results = []
    for name,(a,b) in pairs.items():
        ya,sa,va = fetch(a)
        yb,sb,vb = fetch(b)
        assert ya==yb and va.shape==vb.shape==(240,240,155)
        n = int(np.count_nonzero(va!=vb))
        if not n:
            assert all(abs(sa[f]-sb[f])<1e-10 for f in FIELDS)
        def event(s):
            if not s['ET_target']:
                return 'fp' if s['ET_voxels'] else 'empty'
            if not s['ET_voxels']:
                return 'miss'
            return 'hit' if s['ET_tp'] else 'zero'
        results.append(dict(case=c,pair=name,different_voxels=n,
             et_event_change=int(event(sa)!=event(sb)),
             **{r+'_switch':int(bool(sa[r+'_voxels'])!=bool(sb[r+'_voxels'])) for r in ['WT','TC','ET']},
             **{f:sa[f]-sb[f] for f in FIELDS}))
    return results


def compare(y,out,root=None):
    prior = verify(y)
    ids = prior['cases']
    folder = Path(f'results/brats{y}/analysis')
    suffix = '' if y==2020 else '-r2'
    v = folder/('2026-12-17-vscan'+suffix)
    e = folder/('2026-12-17-projection-skip'+suffix)
    pairs = {'historical_projection_O_minus_vscan_O':((e,'O'),(v,'O'))}
    if root is not None:
        pairs.update(O_minus_projection_O=((root,'O'),(e,'O')),
                     O_minus_vscan_O=((root,'O'),(v,'O')),
                     E_minus_projection_E=((root,'E'),(e,'E')),
                     fixed_minus_vscan_V=((root,'V-Fixed'),(v,'V')))
    bases = sorted({p for x in pairs.values() for p,k in x})
    sources = {}
    for p in bases:
        doc = read(p/'protocol.json')
        assert doc['cases']==ids and doc['split']=='val' and doc['grid']==prior['grid']
        assert doc['original']['sha256']==prior['original']['sha256']
        assert read(p/'complete.json')['cases']==len(ids)
        sources[p.name] = dict(protocol_sha256=sha(p/'protocol.json'),gpu=doc['gpu'],
                               driver=doc['driver'],torch=doc['torch'])
    with Pool(4) as pool:
        table = [row for batch in pool.imap(check,[(c,pairs) for c in ids]) for row in batch]
    results = {}
    for name in pairs:
        subset = [x for x in table if x['pair']==name]
        assert [r['case'] for r in subset]==ids
        vox = np.array([x['different_voxels'] for x in subset])
        results[name] = dict(n=len(ids),different_cases=int(sum(vox>0)),different_voxels=int(vox.sum()),
                             median=float(np.median(vox)),maximum=int(vox.max()),worst_voxels_case=ids[vox.argmax()],
                             **{f:sum(x[f] for x in subset) for f in ['et_event_change','ET_switch','WT_switch','TC_switch']},
                             **{f:effect([x[f] for x in subset],ids,f.endswith('dice')) for f in FIELDS})
        r = results[name]
        print(y,name,r['different_cases'],r['different_voxels'],r['maximum'],r['et_event_change'],
              r['macro_dice']['mean'],r['macro_hd95_mm']['mean'])
    export(out/'numeric_replay.csv',table)
    dump(out/'numeric_replay.json',dict(year=y,sources=sources,results=results,script=sha(Path(__file__))))


if __name__=='__main__':
    out = Path(sys.argv[1])
    if (out/'summary.json').is_file():
        doc = read(out/'summary.json')
        compare(doc['year'],out,Path(doc['root']))
    else:
        out.mkdir(parents=True,exist_ok=False)
        compare(int(sys.argv[2]),out)
