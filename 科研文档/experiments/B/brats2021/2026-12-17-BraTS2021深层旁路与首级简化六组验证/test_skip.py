from pathlib import Path
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze import ARMS, selection, interaction, order


def test_rotation():
    for j in range(6):
        assert sorted(Counter(order(i)[j] for i in range(187)).values())==[31,31,31,31,31,32]
    assert interaction(dict(O=2,P4=22,I=4,E=3,EP4=33,EI=8).get)==3


def test_decisions():
    tests,times,pairs,levels,changes = {},{},{},{},{}
    for arm in ARMS:
        levels[arm]=dict(empty=[],nonempty_zero=[],fp_cases=[])
    for ref,p,i in [('O','P4','I'),('E','EP4','EI')]:
        for k in [p,i]:
            tests[k+'-'+ref]=dict(passed=True,gates={'speed':True,'macro_dice':True})
            changes[k+'-'+ref]={'changed':10 if k==p else 21}
        changes[i+'-'+p]={'changed':11}
        times[i+'-'+p]=dict(median=2)
        pairs[i+'-'+p]=dict(macro_dice=dict(mean=0,ci95=[-1,1],loo_range=[-1,1]),
                            macro_hd95_mm=dict(mean=0,ci95=[-1,1],loo_range=[-1,1]))
    report={'without_overlap':dict(pairs=pairs),'all':dict(levels=levels,pairs=pairs),'time':dict(first=dict(pairs=times)),'criteria':tests}
    def x():
        return selection(report,{'a':changes,'b':changes},['a','b'])['O']
    assert x()['preference']=='I' and x()['fewer_changes'] and not x()['accuracy_advantage']
    tests['I-O']=dict(passed=False,gates={'speed':False,'macro_dice':True})
    assert x()['preference']=='undetermined' and not x()['required']
    tests['I-O']['gates']['macro_dice']=False
    assert x()['preference']=='P4' and x()['required']
    tests['P4-O']['passed']=False
    assert x()['preference']=='O'
    pairs['I-P4']['macro_dice']=dict(mean=-1,ci95=[-2,-.1],loo_range=[-2,0])
    assert x()['accuracy_advantage']
    levels['P4']['fp_cases']=['a']
    assert not x()['accuracy_advantage']


def test_separate_screening():
    from analyze import check, FIELDS
    levels={arm:dict(peak_gib=2,total=10,p90=1) for arm in ['E','O']}
    t=dict(levels=levels,pairs={'E-O':{'median':0}})
    for field,limit,worse in [('ET_dice',-.5,-.501),('macro_hd95_mm',.25,.251),('TC_hd95_mm',.5,.501)]:
        stats={f:dict(mean=0.) for f in FIELDS}
        stats[field]['mean']=limit
        q=dict(levels={a:dict(empty=[],nonempty_zero=[],fp_cases=[]) for a in levels},pairs={'E-O':stats})
        assert all(check(q,t,'E','O',None).values())
        assert not all(check(q,t,'E','O',10).values())
        stats[field]['mean']=worse
        assert not all(check(q,t,'E','O',None).values())
        stats[field]['mean']=0
        q['levels']['E']['fp_cases']=['a']
        assert not all(check(q,t,'E','O',None).values())
