from pathlib import Path

HERE = Path(__file__).resolve().parent
QUARTER = HERE.parent / '2026-12-16-BraTS2020首级四分之一序列验证'
OLD = Path('results/brats2020/analysis/2026-12-16-stage0-quarter')
ARMS = ['O','A','B','AB','D','AD']
REPLAY = dict(A='G', AB='P4', AD='D4')
PARENTS = {'O': ('O','B','D'), 'A': ('A','AB','AD')}
PAIRS = [('B','O'), ('AB','A'), ('A','O'), ('AB','O'), ('AB','B'),
         ('B','D'), ('AB','AD'), ('D','O'), ('AD','A')]


def order(i):
    return [ARMS[(j+i) % 6] for j in (0,1,5,2,4,3)]
