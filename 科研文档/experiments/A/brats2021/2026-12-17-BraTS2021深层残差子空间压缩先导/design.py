from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[2]/'B'
PRIOR=BASE/'brats2021'/'2026-12-16-BraTS2021首级共享更新与跳层验证'
SOURCE=BASE/'brats2021'/'2026-12-17-BraTS2021深层旁路与首级简化六组验证'
ARMS=['O','E','W','V','C','CI']
PAIRS=[(a,'O') for a in ARMS[1:]]+[('CI','C'),('C','E'),('C','W'),('C','V'),('V','W'),('V','E')]
REG_SHA='a60e82357ee2945a3956c19bfbdbe385a5fb00b8bbba80d6a801338b2e593d18'
def order(i):
    return [ARMS[(j+i)%6] for j in (0,1,5,2,4,3)]
