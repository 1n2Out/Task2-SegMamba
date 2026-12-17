from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parent.parent
PILOT=BASE.parent/'A'/'brats2021'/'2026-12-17-BraTS2021深层残差子空间压缩先导'
PRIOR=BASE/'brats2021'/'2026-12-16-BraTS2021首级共享更新与跳层验证'
ORIG20=BASE/'brats2020'/'2026-12-17-BraTS2020原版及旁路直接跳层对照'
RULE=HERE.parent/'2026-12-17-按预测差异上界选择首级扫描'
ARMS=['O','V','VP4','VI']
PAIRS=[('V','O'),('VP4','V'),('VI','V'),('VP4','O'),('VI','O'),('VI','VP4')]
REG_SHA='1dfdf6475bde1d12ada9a964018bb4fe9c4d2a8fe3a79dde1ef816004f0e4600'
def order(i):
    return [ARMS[(j+i)%4] for j in (0,1,3,2)]
