"""Unit checks on synthetic data only."""
from collections import Counter
import numpy as np
import pytest

from analyze_transfer import ARMS, FIELDS, REGIONS, check, fidelity, group, interaction, order


def test_order_balances_predecessors_and_position():
    block = [order(i) for i in range(6)]
    assert all(set(p)==set(ARMS) for p in zip(*block))
    c = Counter((x,y) for seq in block for x,y in zip(seq,seq[1:]))
    assert len(c)==30 and set(c.values())=={1}
    assert order(54)==order(0)


def test_patient_interaction_sign():
    x = {'O':[4,1],'B':[5,2],'A':[2,7],'AB':[3,6]}
    np.testing.assert_array_equal(interaction(lambda k:np.array(x[k])),[0,-2])


def test_relative_fidelity_omits_zero_denom_only():
    changes = {i:{k:dict(changed=n,corrected=n,damaged=0,both_wrong=0)
                  for k,n in zip(('B-O','D-O','AB-A','AD-A'),row)}
               for i,row in enumerate([(1,0,2,6),(3,9,0,0),(2,6,1,7)])}
    f = fidelity(changes,list(changes))
    assert f['O']['saved']['median']==4 and f['A']['saved']['median']==4
    assert f['O']['valid']==2 and f['O']['saved']['negative']==1
    assert f['A']['AB']['corrected']==3


def fixture():
    cases = ['empty','missed','wrong','match']
    db = {}
    for c,n,p,tp in zip(cases,[0,10,8,6],[0,0,2,6],[0,0,0,6]):
        db[c] = {}
        for k in ARMS:
            rec = db[c][k] = dict.fromkeys(FIELDS,0.)
            rec.update(target=n,ET_target=n,ET_voxels=p,ET_tp=tp)
            for r in ('TC','WT'):
                rec[r+'_target']=rec[r+'_voxels']=12
    return db,cases


def test_empty_zero_overlap_and_drop_threshold():
    db,cases = fixture()
    db['empty']['B']['ET_voxels']=2
    db['match']['B']['macro_dice']=-1
    db['wrong']['B']['macro_dice']=-1.01
    g = group(db,cases,True)
    d = g['levels']['B']
    assert d['fp_cases']==['empty'] and d['fp_voxels']==2
    assert d['nonempty_zero']==['wrong'] and d['empty']==['missed']
    p = g['pairs']['B-O']
    assert p['common']['ET']['n']==2 and p['common']['ET']['new']==['empty']
    assert p['drops']==['wrong']


@pytest.mark.parametrize('key,value,passed', [
    ('macro_dice',-.50,True),('macro_dice',-.501,False),('TC_dice',-.501,False),
    ('WT_hd95_mm',.50,True),('ET_hd95_mm',.501,False),('macro_hd95_mm',.251,False)])
def test_gate_endpoints(key,value,passed):
    q = dict(pairs={'B-O':{k:dict(mean=value if k==key else 0.) for k in FIELDS}},
             levels={k:dict(empty=[],nonempty_zero=[],fp_cases=[]) for k in ('O','B')})
    t = dict(levels=dict(B=dict(total=90,p90=1,peak_gib=2.25),O=dict(total=100,p90=1,peak_gib=2)),
             pairs={'B-O':dict(median=10.)})
    assert all(check(q,t,'B','O',10).values())==passed
    q['levels']['B']['empty'].append('missed')
    assert not check(q,t,'B','O',10)['empty']
