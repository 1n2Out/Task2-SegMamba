from pathlib import Path

HERE = Path(__file__).resolve().parent
QUARTER = HERE.parent.parent / 'brats2020' / '2026-12-16-BraTS2020首级四分之一序列验证'
OLD = Path('results/brats2021/analysis/2026-12-16-stage0-transfer')
ARMS = ['O','P4','I','E','EP4','EI']
PAIRS = [('P4','O'),('I','O'),('EP4','E'),('EI','E'),('I','P4'),('EI','EP4'),('EP4','O'),('EI','O'),('E','O')]
PRIOR = HERE.parent / '2026-12-16-BraTS2021首级共享更新与跳层验证'
REPLAY = dict(O='G',P4='P4',I='I')
REG_SHA = '5b2611139685c5d012a38276f47a65a7e4ee9e820053b00e7497f618100ddc3b'
CK_SHA = '56c3866c00d97f768d815fabbb9c87e82c5ab6088545dde0790ee865910a3882'
SPLIT_SHA = 'a27e07f4fb5a1290ee0c4542c21993249afc73d399cb43d67e83fdb648ac1def'


def order(i):
    return [ARMS[(j+i)%6] for j in (0,1,5,2,4,3)]
