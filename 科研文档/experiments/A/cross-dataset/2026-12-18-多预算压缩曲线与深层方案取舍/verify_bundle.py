"""Read-only verification from the SegMamba root. Optional --raw checks the six original validation runs."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

D=Path(__file__).resolve().parent
ROOT=D.parents[4]
C=D.parent/'2026-12-18-两年三成减参六组冻结验证'


def digest(path,decompress=False):
    h=hashlib.sha256()
    op=gzip.open if decompress else open
    with op(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def validate(checks,root):
    seen=set()
    for text in checks.read_text().splitlines():
        h,name=text.split('  ',1)
        p=(root/name).resolve()
        assert root.resolve() in p.parents and p not in seen and p.is_file(),p
        seen.add(p)
        assert digest(p)==h,p
    assert seen
    return len(seen)


def read(p):
    return json.loads(p.read_text())


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def main(raw):
    assert __debug__ and ROOT==Path.cwd()
    for folder in (C,D):
        for file in ('review.sha256','formal.sha256'):
            print(folder.name,file,validate(folder/file,folder))
    assert digest(C/'formal.sha256')=='82cb4fa5fb101e20cde13fc61661dfd7b4ab8613fa90bcb524c29502e990ebea'
    if raw:
        print('Registered inputs, parent weights, prior review',validate(D/'dependencies.sha256',ROOT))
    curve=read(D/'curve_audit.json')
    assert curve['formal'] and curve['totals']['times']==3738 and curve['totals']['masks']==3388
    assert curve['totals']['regions']==10164 and curve['totals']['retested_changed']==0
    assert len(rows(D/'paired_comparisons.csv'))==14
    assert len(rows(D/'timing_summary.csv'))==28
    assert len(rows(D/'agreement.csv'))==22
    assert len(rows(D/'omit_one.csv'))==242
    assert len(rows(D/'ranks.csv'))==64
    for file,h in curve['inputs'].items():
        assert digest(D/file)==h
    nraw=0
    for y,n,r in [(2020,55,8),(2021,187,17)]:
        protocol=read(C/str(y)/'protocol.json')
        for b in (30,40,50):
            folder=C/str(y) if b==30 else D/f'{y}-b{b}'
            run='2026-12-18-p01c-budget30' if b==30 else f'2026-12-18-p01d-frontier-b{b}'
            m=read(folder/'protocol.json')
            assert m['split']=='val' and m['mode']=='formal' and m['year']==y and m['run']==run
            assert m['registration']==digest(folder.parent/'registration.txt')
            assert m['cases']==protocol['cases'] and len(set(m['cases']))==n
            assert m['repeated']==m['cases'][::7 if y==2020 else 11] and len(m['repeated'])==r
            assert m['original']==protocol['original'] and m['optimizer_steps']==0
            assert m['variants']['O']['tensors_sha256']==protocol['variants']['O']['tensors_sha256']
            a=read(folder/'audit.json')
            assert a['summary']==digest(folder/'summary.json')
            assert a['monitor']['others']==0 and a['repeat_different_masks']==0
            assert a['monitor']['monitor_sha256']==digest(folder/(run+'.pmon.log.gz'),decompress=True)
            assert a['max_hd95_error']==0 and a['masks']==n*len(m['methods'])
            assert a['timings']==(n+r)*len(m['methods'])
            if b!=30:
                assert a['prior_masks']==n and a['prior_voxel_differences']==0
            if raw:
                origin=ROOT/f'results/brats{y}/analysis'/run
                assert digest(origin/'protocol.json')==digest(folder/'protocol.json')
                assert digest(origin/'complete.json')==digest(folder/'complete.json')
                nraw+=validate(folder/'outputs.sha256',origin)
                if y==2021 and b==40:
                    assert validate(D/'score-2021-b40-before-restart.sha256',origin)==68
    if raw:
        assert nraw==5584
        print('Formal raw files',nraw)
    print('Six validation runs checked',curve['totals'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',action='store_true')
    main(parser.parse_args().raw)
