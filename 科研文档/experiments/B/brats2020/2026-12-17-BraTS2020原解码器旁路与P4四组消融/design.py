from pathlib import Path

HERE = Path(__file__).resolve().parent
QUARTER = HERE.parent / '2026-12-16-BraTS2020首级四分之一序列验证'
OLD = Path('results/brats2020/analysis/2026-12-16-stage0-transfer')
ARMS = ['O','E','P4','EP4']
PAIRS = [('E','O'),('P4','O'),('EP4','E'),('EP4','P4'),('EP4','O')]
REPLAY = dict(O='O', P4='B')
REG_SHA = '8d114726999923e48b2df4c709cc45be04e62cc614575063548803524240ae42'
CK_SHA = 'c169a9a70ec315ef1ad2528b53e9da6422b0e46f4409f9d44766c61ec83d047d'
SPLIT_SHA = '947f8678605903ce2abf686cf93eddfb4a4357d9c6539ddd67f983fddd5d8ca7'


def order(i):
    return [ARMS[(j+i)%4] for j in (0,1,3,2)]
