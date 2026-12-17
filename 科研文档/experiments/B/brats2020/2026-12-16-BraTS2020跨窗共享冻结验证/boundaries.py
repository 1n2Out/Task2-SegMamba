"""Summarize the separate profile and spatial changes, not used for inference."""
import sys
from pathlib import Path
import numpy as np
import nibabel as nib
from analyze import data, read, write_rows, digest, HERE


def zones(dest,grid):
    kernel = np.load(dest/'kernel.npy')
    weight = np.zeros((155,240,240),np.float32)
    edge = np.zeros_like(weight,dtype=bool)
    border = np.ones(kernel.shape,dtype=bool)
    border[16:-16,16:-16,16:-16] = False
    for loc in grid:
        idx = tuple(slice(i,i+128) for i in loc)
        higher = kernel>weight[idx]
        edge[idx][higher] = border[higher]
        np.maximum(weight[idx],kernel,out=weight[idx])
    assert weight.min()>0
    return edge.transpose(1,2,0)


def spatial(out,ids,edge,arms):
    rows = []
    for c in ids:
        gt = np.load(data.DEFAULT_CACHE_DIR/c/'label.npy',mmap_mode='r').transpose(1,2,0)
        masks = {k:np.asarray(nib.load(out/k/f'{c}.nii.gz').dataobj) for k in arms}
        ref = masks['G']
        for k,p in masks.items():
            if k=='G':
                continue
            changed = ref!=p
            for label,z in [('edge',edge),('inside',~edge)]:
                count = lambda x:int(np.count_nonzero(x & z))
                rows.append(dict(case=c,method=k,zone=label,voxels=int(z.sum()),target=count(gt!=0),
                    changed=count(changed),fixed=count(changed & (p==gt)),broken=count(changed & (ref==gt)),
                    target_changed=count(changed & (gt!=0))))
    write_rows(out/'changes.csv',rows)
    return {k:{label:{f:sum(r[f] for r in rows if r['method']==k and r['zone']==label)
            for f in list(rows[0])[3:]} for label in ('edge','inside')} for k in arms if k!='G'}


def main(out):
    dest = out/'diagnosis'
    meta = read(dest/'protocol.json')
    assert meta['script']==digest(HERE/'diagnose.py')
    change = spatial(out,meta['cases'],zones(dest,meta['grid']),'GED')
    profile,probes = [],[]
    for c in meta['timed'][:3]:
        rec = read(dest/f'{c}.json')
        for k in 'GED':
            v = rec[k]
            total = sum(map(sum,v.values()))
            profile.append(dict(case=c,arm=k,total_ms=total,stage0_ms=sum(v['stages.0']),
                stage0_percent=100*sum(v['stages.0'])/total,encoder_ms=sum(v['encoder1']),
                decoder_ms=sum(v['decoder1']),head_ms=sum(v['out'])))
        for r in rec['skip']:
            probes.append(dict(case=c,**r))
    write_rows(dest/'profile.csv',profile)
    write_rows(dest/'skip.csv',probes)
    skip = {f:np.mean([r[f] for r in probes]) for f in list(probes[0])[2:]}
    report = dict(profile=profile,skip=skip,changes=change,script=digest(Path(__file__)))
    data.write_json(dest/'summary.json',report)
    print(report)


if __name__=='__main__':
    main(Path(sys.argv[1]))
