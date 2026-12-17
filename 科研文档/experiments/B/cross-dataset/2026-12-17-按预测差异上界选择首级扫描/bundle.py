from pathlib import Path
import hashlib,sys,shutil,json
dest=Path(__file__).resolve().parent
root=Path(sys.argv[1])
assert not (dest/'review.sha256').exists() and (root/'audit.json').is_file()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for p in root.iterdir():
    assert p.is_file() and not (dest/p.name).exists()
    shutil.copyfile(p,dest/p.name)
with (dest/'review.sha256').open('x') as f:
    for p in sorted(dest.iterdir()):
        if p.is_file() and p.name!='review.sha256':
            print(sha(p)+'  '+p.name,file=f)
print(sha(dest/'review.sha256'))
