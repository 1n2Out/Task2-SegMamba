"""Collect reproducible summaries only. Images and labels stay in their original locations."""
import sys
from pathlib import Path
from shutil import copyfile
import numpy as np
import nibabel as nib

from study import ARMS,read,sha,verify
from aggregate import export
from tables30 import make


def manifest(path,base,files):
    assert not path.exists()
    with path.open('x') as f:
        for source in sorted(files):
            if source.is_file() and source!=path:
                print(sha(source)+'  '+str(source.relative_to(base)),file=f)


def compare_quality_runs(root,out,m,tag,arms):
    rows = []
    for early in sorted(root.parent.glob('*-'+tag+'-quality*')):
        if not early.is_dir() or not (early/'protocol.json').is_file():
            continue
        prev = read(early/'protocol.json')
        assert prev['mode']=='quality' and prev['year']==m['year'] and prev['cases']==m['cases']
        assert prev['registration']==m['registration'] and m['mode']=='formal'
        for c in m['cases']:
            if not (early/'runs'/(c+'.json')).is_file():
                continue
            assert read(root/'runs'/(c+'.json'))['image_sha256']==read(early/'runs'/(c+'.json'))['image_sha256']
            for k in arms:
                assert m['variants'][k]['tensors_sha256']==prev['variants'][k]['tensors_sha256']
                paths = [folder/k/(c+'.nii.gz') for folder in (early,root)]
                digests = [sha(p) for p in paths]
                if digests[0]==digests[1]:
                    count = 0
                else:
                    x,z = [np.asarray(nib.load(p).dataobj) for p in paths]
                    count = int(np.count_nonzero(x!=z))
                rows.append(dict(case=c,method=k,quality_run=early.name,different_voxels=count,
                    quality_hash=digests[0],formal_hash=digests[1]))
    if rows:
        export(out/'quality_replay.csv',rows)
        print('Quality replay',len(rows),sum(r['different_voxels']>0 for r in rows),
              sum(r['different_voxels'] for r in rows))


def bundle(out,design=None):
    if design is None:
        arms,tag = ARMS,'p01c-budget30'
    else:
        arms = design.METHODS
        tag = 'p01d-frontier-b'+str(read(out/'protocol.json')['budget'])
    s = read(out/'summary.json')
    audit = read(out/'audit.json')
    root = Path(s['root'])
    m = read(out/'protocol.json')
    assert sha(out/'summary.json')==audit['summary'] and m['cases']==verify(m['year'])['cases']
    text = make(out) if design is None else make(out,arms,design.PAIRS)
    assert (out/'分项结果.md').read_text()==text
    files = list(root.rglob('*'))
    for p in [f for f in root.parent.glob(root.name+'.*.log') if f.name.startswith(root.name+'.')]:
        assert not (out/p.name).exists()
        copyfile(p,out/p.name)
    assert sha(out/(root.name+'.pmon.log'))==audit['monitor']['monitor_sha256']
    assert sum(p.name.endswith('.nii.gz') for p in files)==len(arms)*len(m['cases'])
    assert sum(p.suffix=='.json' for p in files)==3*len(m['cases'])+3
    manifest(out/'outputs.sha256',root,files)
    if m['mode']=='formal':
        compare_quality_runs(root,out,m,tag,arms)
    print('Sealed raw predictions and case records',root,flush=True)


if __name__=='__main__':
    bundle(Path(sys.argv[1]))
