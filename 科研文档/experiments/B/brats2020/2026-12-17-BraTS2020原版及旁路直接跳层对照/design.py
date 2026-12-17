from pathlib import Path

HERE = Path(__file__).resolve().parent
QUARTER = HERE.parent / '2026-12-16-BraTS2020首级四分之一序列验证'
OLD = Path('results/brats2020/analysis/2026-12-17-projection-p4')
ARMS = ['O','P4','I','E','EP4','EI']
PAIRS = [('P4','O'),('I','O'),('EP4','E'),('EI','E'),('I','P4'),('EI','EP4'),('EP4','O'),('EI','O')]
REPLAY = {k:k for k in ['O','P4','E','EP4']}
REG_SHA = 'be5dff58344ee5c0d24ce8f95a106c0651ede0939c7dd4d8c8ae9d667a9cf63a'
CK_SHA = 'c169a9a70ec315ef1ad2528b53e9da6422b0e46f4409f9d44766c61ec83d047d'
SPLIT_SHA = '947f8678605903ce2abf686cf93eddfb4a4357d9c6539ddd67f983fddd5d8ca7'


def order(i):
    return [ARMS[(j+i)%6] for j in (0,1,5,2,4,3)]
