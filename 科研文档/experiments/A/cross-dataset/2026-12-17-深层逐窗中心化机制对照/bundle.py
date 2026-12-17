from pathlib import Path
import sys,shutil,hashlib
folder=Path(__file__).resolve().parent
root=Path(sys.argv[1])
assert (root/'review.json').exists() and not (folder/'review.sha256').exists()
for f in [*root.glob('*.csv'),*root.glob('*.json'),*root.parent.glob(root.name+'.*.log')]:
    if f.name.startswith('BraTS'):continue
    assert not (folder/f.name).exists()
    shutil.copyfile(f,folder/f.name)

def record(p,files):
    with (folder/p).open('x') as dest:
        for f in sorted(files):
            print(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name,file=dest)

record('outputs.sha256',[f for f in root.iterdir() if f.is_file()])
record('review.sha256',[f for f in folder.iterdir() if f.is_file()])
print(hashlib.sha256((folder/'review.sha256').read_bytes()).hexdigest())
