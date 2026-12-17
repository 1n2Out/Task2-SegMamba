"""Create an immutable copy of the derived reports, code and raw result hashes."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def bundle(root,dest):
    if not dest.exists():
        dest.mkdir(parents=True)
    assert not (dest/'review.sha256').exists()
    ids=json.loads((root/'protocol.json').read_text())['cases']
    assert len(ids)==55 and (root/'verified.json').is_file()
    for f in ['history_cases','history_recheck']:
        assert digest(HERE/(f+'.py'))==json.loads((HERE/(f+'.json')).read_text())['script_sha256']
    files = [p for p in root.iterdir() if p.is_file()]
    files.extend(p for p in root.parent.glob(root.name+'.*.log'))
    hashes = [root/d/(c+ext) for c in ids for d,ext in
              [('runs','.json'),('scores','.json')]+[(k,'.nii.gz') for k in ('O','E','P4','EP4')]]
    assert len(hashes)==330
    for p in files:
        assert not (dest/p.name).exists(),p
        shutil.copyfile(p,dest/p.name)
    with (dest/'outputs.sha256').open('x') as f:
        for p in sorted(hashes):
            f.write(digest(p)+'  '+str(p.relative_to(root))+'\n')
    with (dest/'review.sha256').open('x') as f:
        for p in sorted(dest.iterdir()):
            if p.is_file() and p.name!='review.sha256':
                f.write(digest(p)+'  '+p.name+'\n')
    print('Bundle',digest(dest/'review.sha256'))


if __name__=='__main__':
    bundle(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else HERE)
