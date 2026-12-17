"""Keep calibration images out of the archive. Record local raw output hashes."""
import hashlib,sys,json,shutil
from pathlib import Path
dest=Path(__file__).resolve().parent

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for x in iter(lambda:stream.read(1<<20),b''):h.update(x)
    return h.hexdigest()

def collect(root):
    meta=json.loads((root/'protocol.json').read_text())
    y=str(meta['year'])
    folder=dest/y
    assert (root/'review.json').is_file() and not folder.exists()
    folder.mkdir()
    # The per-year report links to a local snapshot of its generator.
    shutil.copyfile(dest/'tables.py',folder/'tables.py')
    for p in list(root.iterdir())+list(root.parent.glob(root.name+'.*.log')):
        if p.is_file() and p.suffix!='.npz':shutil.copyfile(p,folder/p.name)
    files=[p for p in root.rglob('*') if p.is_file() and (p.parent!=root or p.suffix=='.npz')]
    assert len(files)==6*len(meta['cases'])+3*len(meta['scan'])+1
    with (folder/'outputs.sha256').open('x') as stream:
        for p in sorted(files):print(sha(p)+'  '+str(p.relative_to(root)),file=stream)

if __name__=='__main__':
    for p in sys.argv[1:]:collect(Path(p))
    with (dest/'review.sha256').open('x') as stream:
        for p in sorted(dest.rglob('*')):
            if p.is_file() and p.name!='review.sha256' and '__pycache__' not in str(p):
                print(sha(p)+'  '+str(p.relative_to(dest)),file=stream)
    print(sha(dest/'review.sha256'))
