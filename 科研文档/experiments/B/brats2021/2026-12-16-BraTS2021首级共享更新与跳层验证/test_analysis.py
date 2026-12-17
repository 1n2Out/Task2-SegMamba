"""Synthetic checks of patient screening and label-change conventions."""
import numpy as np
import pytest

from analyze_2021 import (advantage, ARMS, EVENTS, FIELDS, fidelity, group, PAIRS,
                          safety, screen)


def demo():
    levels = {k:{f:[] for f in EVENTS} for k in ARMS}
    m = {f:{'mean':0.} for f in FIELDS}
    timing = dict(levels=dict(G=dict(total=10,p90=2,peak_gib=2),
                              P4=dict(total=9,p90=2,peak_gib=2.25)),
                  pairs={'P4-G':{'median':10}})
    return dict(levels=levels,pairs={'P4-G':m}),timing


@pytest.mark.parametrize('field,value,accept',[
    ('macro_hd95_mm',.25,True),('macro_hd95_mm',.250001,False),('WT_hd95_mm',.5,True),
    ('TC_dice',-.5,True),('ET_dice',-.501,False),('ET_hd95_mm',.502,False)])
def test_tolerances(field,value,accept):
    q,t = demo()
    q['pairs']['P4-G'][field]['mean'] = value
    assert screen(q,t,'P4')['passed']==accept
    t['levels']['P4']['total'] = 10
    assert not screen(q,t,'P4')['passed']


@pytest.mark.parametrize('event',EVENTS)
def test_et_is_separate(event):
    q,t = demo()
    assert all(safety(q,'P4','G').values())
    q['levels']['P4'][event].append('bad')
    assert not screen(q,t,'P4')['passed']


def test_advantage_checks_sensitivity_and_opposing_metric():
    saved = {'saved':{'ci95':[3,9]}}
    def metrics(x,y):
        return {f:dict(mean=v,ci95=[v-.1,v+.1],loo_range=[v-.05,v+.05])
                for f,v in [('macro_dice',x),('macro_hd95_mm',y)]}
    def compare(d,h):
        return advantage(metrics(d,h),metrics(1,-1),True,saved)
    assert compare(1,0)['dice_advantage']
    assert compare(0,-1)['hd95_advantage']
    assert not compare(1,.0001)['quality_advantage']
    assert not compare(-.01,-1)['quality_advantage']
    z = metrics(.5,0)
    assert not advantage(z,metrics(-1,0),True,saved)['quality_advantage']
    assert not advantage(z,z,False,saved)['quality_advantage']
    z['macro_dice']['loo_range'][0]=0.
    assert advantage(z,z,True,saved)['quality_advantage']
    z['macro_dice']['loo_range'][0]=-.001
    assert not advantage(z,z,True,saved)['quality_advantage']


def test_zero_denom_and_change_direction():
    records = {}
    for c,nums in enumerate([(1,3,0),(0,5,5),(1,0,7)]):
        records[c] = dict(changes={k+'-G':dict(changed=v,corrected=v,damaged=0,both_wrong=0)
                                   for k,v in zip(ARMS[1:],nums)})
    r = fidelity(records,list(records))['savings']
    assert r['P4-I']['saved']['median']==5 and r['P4-I']['denominator']==2
    assert r['P4-D4']['saved']['median']==2 and r['P4-D4']['denominator']==2


def test_mask_transitions_and_strict_drop():
    records = {}
    for i,(t,n,tp) in enumerate([(10,0,0),(10,5,0),(10,5,3),(10,6,3),(0,10,0)]):
        row = dict.fromkeys(FIELDS,0.)
        row.update(target=t,ET_target=t,ET_voxels=n,ET_tp=tp)
        for r in ('TC','WT'):
            row[r+'_target']=row[r+'_voxels']=12
        scores = {k:row.copy() for k in ARMS}
        scores['I']['ET_voxels']=3
        scores['G']['macro_dice'] = 1 if i==1 else 1.01 if i==2 else 0
        records[i] = dict(scores=scores,surfaces={k+'_'+r:90 for k in ARMS for r in ('WT','TC','ET')})
    q = group(records,list(records),True)
    assert q['levels']['G']['empty']==[0] and q['levels']['G']['nonempty_zero']==[1]
    assert q['levels']['G']['fp_cases']==[4]
    assert q['pairs']['P4-G']['drops']==[2]
    assert q['pairs']['I-G']['common']['ET']['n']==3
    assert q['pairs']['I-G']['common']['ET']['new']==[0]
