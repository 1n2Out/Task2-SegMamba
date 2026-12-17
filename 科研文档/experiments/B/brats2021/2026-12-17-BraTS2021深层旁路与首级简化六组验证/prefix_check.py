"""Audit interruption, without including the interrupted timings in the primary scene."""
from pathlib import Path
import json,hashlib,sys
import nibabel as nib
import numpy as np

def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(first,second):
    a,b=[load(folder/'protocol.json') for folder in (first,second)]
    for field in ('original','cases','registration','grid','files','manifest','methods','variants','repeated'):
        assert a[field]==b[field],field
    ids=a['cases'][:71]
    assert not (first/'complete.json').exists() and len(list((first/'runs').glob('*.json')))==71
    checks={}
    changed={}
    identical_files=0
    for c in ids:
        for folder in [first,second]:
            log=load(folder/'runs'/(c+'.json'))
            assert not any(log['repeat_diff'].values())
        for arm in a['methods']:
            paths=[folder/arm/(c+'.nii.gz') for folder in (first,second)]
            for path,folder in zip(paths,[first,second]):
                value=sha(path)
                assert value==load(folder/'scores'/(c+'.json'))['masks_sha256'][arm]
                checks[str(path)]=value
            identical_files+=checks[str(paths[0])]==checks[str(paths[1])]
            x,y=[nib.load(p) for p in paths]
            assert np.array_equal(x.affine,y.affine)
            diff=int(np.count_nonzero(np.asarray(x.dataobj)!=np.asarray(y.dataobj)))
            if diff:changed[c+':'+arm]=diff
    for path in (list(first.rglob('*'))+list(first.parent.glob(first.name+'.*.log'))):
        if path.is_file():checks[str(path)]=sha(path)
    monitor=Path(str(first)+'.pmon.log').read_text().splitlines()[-1]
    assert monitor.split()[2]=='113329'
    result=dict(n=71,pairs=426,exact_files=identical_files,changed=changed,trigger=monitor,
       original=a['uuid'],restart=b['uuid'],script=sha(Path(__file__)),prefix_read_only=True)
    print(result)
    with (second/'interrupted.sha256').open('x') as out:
        for p,h in sorted(checks.items()):print(h+'  '+p,file=out)
    with (second/'prefix.json').open('x') as out:json.dump(result,out,indent=2)

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
