"""Fixed inputs for four independent arm-by-budget validations."""
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
C = D.parent/'2026-12-18-两年三成减参六组冻结验证'
sys.path.insert(0,str(C))
from study import B,ROOT,V,HEAD,read,rows,sha,verify,REG as PRIOR_REG

REG = 'faeae86102e151a1c11eff644555592ee0c43b26e78f54fd2b2be62240fb91a5'
METHODS = ['O','V-Auto','W','P-L1']
PAIRS = [(k,'O') for k in METHODS[1:]]+[('V-Auto','W'),('V-Auto','P-L1')]
JOBS = [(y,b) for y in (2020,2021) for b in (40,50)]


def order(i):
    return [METHODS[(i+j)%4] for j in [0,1,3,2]]


def locked(y,b):
    assert __debug__ and (y,b) in JOBS and Path.cwd()==ROOT
    assert sha(D/'registration.txt')==REG and PRIOR_REG in (D/'registration.txt').read_text()
    ref = verify(y)
    folder = B/str(y)
    a,p = [read(folder/file)['budgets'][str(b)] for file in ('allocation.json','pruning.json')]
    plans = {'O':None,'V-Auto':a,'W':a,'P-L1':p}
    reference, = [r for r in rows(folder/'summary.csv') if int(r['budget'])==b]
    for k in METHODS[1:]:
        n = plans[k]['parameters']
        assert int(reference['pruned' if k=='P-L1' else 'auto_and_w'])==n
        assert b<=100*(1-n/67416196)<=b+.5
    return ref,plans


def run_id(root):
    y = int(root.parts[-3][-4:])
    b = int(root.name.split('p01d-frontier-b')[1][:2])
    assert (y,b) in JOBS
    assert root.resolve().parent==ROOT/f'results/brats{y}/analysis'
    return y,b


def anchor(y,formal):
    folder = C/str(y) if formal else C/('quality-'+str(y))
    doc = read(folder/'summary.json')
    assert read(folder/'audit.json')['summary']==sha(folder/'summary.json')
    assert doc['year']==y and doc['mode']==('formal' if formal else 'quality')
    assert read(folder/'protocol.json')['registration']==PRIOR_REG
    return folder,Path(doc['root'])
