"""Boundary tests for the frozen screening rules. No images or GPU required."""
import numpy as np
import pytest
from analyze_light import (ARMS, EVENTS, FIELDS, advantage, decision, fidelity, get_groups,
                           group, read, HERE, screen)


def example():
    levels = {k:{f:[] for f in EVENTS} for k in ARMS}
    keys = ['AB-A','AB-O','AI-A','AI-O']
    diffs = {k:{f:dict(mean=0.) for f in FIELDS} for k in keys}
    times = {k:dict(total=10 if k in ('A','O') else 8,peak_gib=1.25 if k in ('AB','AI') else 1,
                    p90=2) for k in ARMS}
    s = {k:dict(median=10 if k.endswith('-A') else 20) for k in keys}
    s['AI-AB'] = dict(median=5)
    return dict(levels=levels,pairs=diffs),dict(levels=times,pairs=s)


def evaluate(q,t):
    return {a+'-'+b:screen(q,t,a,b,35) for a in ['AB','AI'] for b in ['A','O']}


def test_groups():
    q = get_groups()
    assert q==read(HERE/'groups.json')
    assert len(q['val'])==187 and len(q['without_overlap'])==180
    assert [len(set(q['repeated'])&set(q['val'][i::4])) for i in range(4)]==[4]*4


@pytest.mark.parametrize('f,threshold',[(f,-.5 if f.endswith('dice') else
                                       (.25 if f.startswith('macro') else .5)) for f in FIELDS])
def test_limits(f,threshold):
    q,t = example()
    r = q['pairs']['AI-A'][f]
    r['mean'] = threshold
    assert screen(q,t,'AI','A',35)['passed']
    r['mean'] += .00001 if threshold>0 else -.00001
    c = evaluate(q,t)
    assert decision(c,t)==dict(necessary=True,prefer_AI=False)
    assert c['AI-O']['passed'] and not c['AI-A']['passed']


@pytest.mark.parametrize('f',EVENTS)
def test_risk_including_inherited(f):
    q,t = example()
    q['levels']['AI'][f] = ['c']
    assert decision(evaluate(q,t),t)['necessary']
    q['levels']['AB'][f] = ['c']
    assert not any(decision(evaluate(q,t),t).values())
    q['levels']['A'][f] = ['c']
    c = evaluate(q,t)
    assert c['AB-A']['passed'] and not c['AB-O']['passed']
    assert decision(c,t)==dict(necessary=False,prefer_AI=True)


@pytest.mark.parametrize('f,bad',[('peak_gib',1.251),('total',10),('p90',2.1)])
def test_cost_failure_not_necessary(f,bad):
    q,t = example()
    t['levels']['AI'][f] = bad
    c = evaluate(q,t)
    assert not c['AI-A']['passed'] and not any(decision(c,t).values())


def test_separate_denominators():
    q,t = example()
    assert all(v['passed'] for v in evaluate(q,t).values())
    assert screen(q,t,'AB','O',30)['passed'] and not screen(q,t,'AB','O',29.99)['passed']
    t['pairs']['AB-O']['median'] = 19.999
    t['pairs']['AI-AB']['median'] = -5
    c = evaluate(q,t)
    assert c['AB-A']['passed'] and not c['AB-O']['passed']
    assert not any(decision(c,t).values())
    t['pairs']['AB-A']['median'] = 9.999
    assert decision(evaluate(q,t),t)['prefer_AI']


def test_direction_and_independent_claims():
    def pair(d,h):
        return {key:dict(mean=v,loo_range=[v-.05,v+.05],ci95=[v-.1,v+.1])
                for key,v in [('macro_dice',d),('macro_hd95_mm',h)]}
    def check(d,h,sub=None,safe=True):
        return advantage(pair(d,h),sub or pair(d,h),safe,{'saved':{'ci95':[1,10]}})
    assert check(1,0)['dice_advantage'] and check(0,-1)['hd95_advantage']
    assert not check(.1,0)['quality_advantage'] and check(.1,0)['fewer_changes']
    assert not check(1,.00001)['quality_advantage']
    assert not check(-.01,-1)['quality_advantage']
    assert not check(1,0,pair(0,0))['quality_advantage']
    assert not check(1,0,safe=False)['quality_advantage']
    a = pair(1,0)
    a['macro_dice']['loo_range'][0] = 0
    assert advantage(a,a,True,{'saved':{'ci95':[0,10]}})['quality_advantage']
    a['macro_dice']['loo_range'][0] = -.01
    assert not advantage(a,a,True,{'saved':{'ci95':[0,10]}})['quality_advantage']


def test_event_counts_and_masks():
    records = {}
    for i,(n,v,tp) in enumerate([(11,0,0),(20,1,0),(100,5,1),(10,5,1),(0,1,0),(0,0,0)]):
        row = dict.fromkeys(FIELDS,0.)
        row.update(target=n,ET_target=n,ET_voxels=v,ET_tp=tp)
        for r in ('WT','TC'):
            row[r+'_target']=row[r+'_voxels']=10
        scores = {k:row.copy() for k in ARMS}
        scores['AI']['macro_dice'] = -1 if i==1 else (-1.001 if i==2 else 0)
        if i==0:
            scores['AI']['ET_voxels'] = 1
        records[i] = dict(scores=scores,surfaces={k+'_'+r:4. for k in ARMS for r in ('WT','TC','ET')})
    q = group(records,list(records),True)
    x = q['levels']['A']
    assert x['empty']==[0] and x['nonempty_zero']==[1] and x['fp_cases']==[4]
    assert x['below10']==[0,1,2] and x['below1']==[0,1]
    assert q['pairs']['AI-A']['drops']==[2]
    assert q['pairs']['AI-A']['common']['ET']['new']==[0]
    assert q['pairs']['AI-A']['common']['ET']['n']==3


def test_fidelity_pair_order():
    x = {i:dict(changes={k:dict(changed=v,corrected=v,damaged=0,both_wrong=0)
                        for k,v in [('AB-A',p),('AI-A',s)]})
         for i,(p,s) in enumerate([(2,0),(3,9),(1,4)])}
    r = fidelity(x,list(x))['savings']['AB-AI']
    assert r['saved']['median']==3 and r['denominator']==2
