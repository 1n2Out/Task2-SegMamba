"""CPU scoring, independent raw-label audit and disjoint-focus checks per completed volume."""
import os
import sys
import time
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import nibabel as nib

from study import ARMS,HERE,PAIRS,REG,V,read,rows,sha,verify
import score_projection as score
import diagnostics as diag
import audit as independent

assert Path(independent.__file__).resolve()==V/'audit.py'
score.ARMS,score.PAIRS=ARMS,PAIRS
diag.ARMS=ARMS
# verify_masks expects single-letter arm names for its changes loop.
# Check label changes here with explicit pairs, and keep all independent surface checks.
independent.ARMS,independent.PAIRS=ARMS,[]
root = Path(sys.argv[1])
meta = read(root/'protocol.json')
year = meta['year']
data = score.data
manifest = data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
assert sha(independent.HISTORY[year])==independent.HISTORY_HASH[year]
history = {x['case']:x for x in rows(independent.HISTORY[year])}
sources = {str(p.resolve()):sha(p) for p in
           [HERE/'study.py',HERE/'score30.py',V/'score_projection.py',V/'diagnostics.py',V/'audit.py',
            V/'design.py',score.PREV/'score_residual.py',score.PREV/'check_surfaces.py',
            Path(score.metrics.__file__),Path(data.__file__),root/'protocol.json',independent.HISTORY[year]]}


def replay(c,record):
    suffix = '' if year==2020 else '-r2'
    old = root.parent/('2026-12-17-vscan'+suffix)
    ep = root.parent/('2026-12-17-projection-skip'+suffix)
    previous = {'O':old/'O','V-Fixed':old/'V','E':ep/'E'}
    name = c+'.nii.gz'
    masks = {k:np.asarray(nib.load(root/k/name).dataobj) for k in ARMS}
    gt = np.load(data.DEFAULT_CACHE_DIR/c/'label.npy',mmap_mode='r').transpose(1,2,0)
    for a,b in PAIRS:
        different = masks[a]!=masks[b]
        alt,ref,t = masks[a][different],masks[b][different],gt[different]
        good,bad = int(np.count_nonzero(alt==t)),int(np.count_nonzero(ref==t))
        nb = len(t)
        assert record['changes'][a+'-'+b]==dict(changed=nb,corrected=good,damaged=bad,both_wrong=nb-good-bad)
    result = {}
    for k,path in previous.items():
        prior = np.asarray(nib.load(path/name).dataobj)
        assert prior.shape==gt.shape
        result[k]=dict(different_voxels=int(np.count_nonzero(prior!=masks[k])),path=str(path/name),sha256=sha(path/name))
    return result



def evaluate(c):
    run_file = root/'runs'/(c+'.json')
    scores = root/'scores'/(c+'.json')
    checked = root/'checked'/(c+'.json')
    run = read(run_file)
    assert run['case']==c and run['image_sha256']==sha(data.DEFAULT_CACHE_DIR/c/'image.npy')
    if scores.exists():
        rec = read(scores)
        assert rec['sources']==sources and rec['case']==c
    else:
        rec = score.score_case(root,c)
        rec['sources']=sources
        data.write_json(scores,rec)
    if checked.exists():
        obj = read(checked)
        assert obj['score_sha256']==sha(scores) and obj['run_sha256']==sha(run_file)
        return c,obj['max_error']
    label = data.DEFAULT_DATA_ROOT/manifest['cases'][c]['label']
    error = independent.verify_masks(root,c,label,rec,year,history[c])
    replayed = replay(c,rec)
    components,regions = diag.inspect(root,c)
    assert len(regions)==3*len(ARMS)
    result = dict(case=c,run_sha256=sha(run_file),score_sha256=sha(scores),
                  raw_label_sha256=sha(label),max_error=error,prior=replayed,regions=regions,components=components)
    data.write_json(checked,result)
    return c,error


def ready(ids,follow):
    for c in ids:
        p = root/'runs'/(c+'.json')
        deadline = time.monotonic()+900
        while not p.is_file():
            if (root/'interrupted.json').is_file():
                return
            trace = Path(str(root)+'.pmon.log')
            if trace.is_file() and time.time()-trace.stat().st_mtime>35:
                raise RuntimeError('GPU process ended before '+c)
            if not follow or time.monotonic()>=deadline:
                raise RuntimeError('Missing '+c)
            time.sleep(2)
        yield c


if __name__=='__main__':
    prior = verify(year)
    assert meta['cases']==prior['cases']==manifest['splits']['val']==list(history)
    assert meta['split']=='val' and meta['registration']==REG and meta['methods']==ARMS
    assert meta['manifest']==manifest['sha256']==prior['manifest']
    with Pool(3) as pool:
        for i,(case,err) in enumerate(pool.imap(evaluate,ready(meta['cases'],'--follow' in sys.argv)),1):
            print(i,case,'HD95 max error',err,flush=True)
