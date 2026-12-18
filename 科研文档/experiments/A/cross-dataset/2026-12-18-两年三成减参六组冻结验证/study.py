"""Frozen inputs and the six 30% arms. Run from SegMamba."""
import csv
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
B = HERE.parent/'2026-12-18-跨层预算分配与同预算压缩对照构建'
V = HERE.parents[2]/'B/cross-dataset/2026-12-17-深层特征分解与首级选择两年验证'
REG = '697ea431e36ca819d959b1e7d765ab85e08364f3f109265a4f0729517d9365f5'
HEAD = '667e654900391d0601041c947c1e07301630d6c0'
ARMS = ['O','E','W','P-L1','V-Fixed','V-Auto']
PAIRS = [(k,'O') for k in ARMS[1:]] + [('V-Auto',k) for k in ['V-Fixed','W','P-L1']]
COUNTS = {2020:[67416196,43528324,47189380,47183044,47005828,47189380],
          2021:[67416196,43528324,47173828,47167492,47005828,47173828]}
sys.path[:0] = list(map(str,[V,B,ROOT,ROOT.parent/'common']))


def read(p):
    return json.loads(p.read_text())


def rows(p):
    with p.open() as stream:
        return list(csv.DictReader(stream))


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):
            h.update(block)
    return h.hexdigest()


def order(i):
    return [ARMS[(j+i)%6] for j in [0,1,5,2,4,3]]


def verify(y):
    assert __debug__ and Path.cwd()==ROOT and y in COUNTS
    assert sha(HERE/'registration.txt')==REG
    doc = (HERE/'registration.txt').read_text()
    for path in (B,V):
        manifest = path/'review.sha256'
        assert sha(manifest) in doc
        for line in manifest.read_text().splitlines():
            expected,name = line.split('  ',1)
            assert sha(path/name)==expected,name
    for p in (B/str(y)/'plans.sha256',V/str(y)/'paired.csv',V/str(y)/'protocol.json'):
        assert sha(p) in doc
    prev = read(V/str(y)/'protocol.json')
    assert prev['year']==y and prev['split']=='val' and prev['original']['sha256'] in doc
    ids = prev['cases']
    assert len(set(ids))==len(ids)==(55 if y==2020 else 187)
    assert prev['repeated']==ids[::7 if y==2020 else 11]
    assert prev['manifest']==read(B/str(y)/'protocol.json')['manifest']
    sub = rows(V/str(y)/'paired.csv')
    assert [s['case'] for s in sub]==ids
    assert sum(int(s['small']) for s in sub)==(25 if y==2020 else 90)
    assert sum(int(s['low']) for s in sub)==(11 if y==2020 else 37)
    return prev
