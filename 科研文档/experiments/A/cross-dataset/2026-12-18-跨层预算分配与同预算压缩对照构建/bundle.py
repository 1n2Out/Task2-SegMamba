"""Copy verified tables to a fresh report directory and seal the attachment."""
import argparse
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]


def seal(base, files, filename):
    with (base/filename).open('x') as f:
        for p in sorted(files):
            print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(base),sep='  ',file=f)


def bundle(year,run):
    src=ROOT/f'results/brats{year}/analysis'/run
    subprocess.run(['sha256sum','-c','--quiet','plans.sha256'],cwd=src,check=True)
    dst=HERE/str(year)
    assert not dst.exists()
    checks=json.loads((src/'checks.json').read_text())
    independent=json.loads((src/'independent.json').read_text())
    assert len(checks['models'])==13 and checks['lock']==independent['lock']
    assert all(v['matched'] for v in independent['review'].values())
    files=[p for p in src.iterdir() if p.is_file()]
    seal(src,files,'outputs.sha256')
    dst.mkdir()
    for p in files+[src/'outputs.sha256']:
        shutil.copyfile(p,dst/p.name)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('run')
    args=ap.parse_args()
    for year in (2020,2021):
        bundle(year,args.run)
    subprocess.run([sys.executable,'-B',str(HERE/'figure.py')],check=True)
    files=[p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    seal(HERE,files,'review.sha256')
