import sys
from pathlib import Path
import numpy as np
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from design import PAIRS,ARMS,order
from analyze import assess, interaction, group, FIELDS
from diagnostics import components

def test_rotation():
    for j in range(4):
        assert sorted(Counter(order(i)[j] for i in range(55)).values())==[13,14,14,14]
        assert Counter(order(i)[j] for i in range(0,55,7))==Counter({k:2 for k in ARMS})

def test_contrasts():
    assert interaction(dict(O=1,E=3,P4=8,EP4=15).get)==5
    assert interaction(dict(O=1,E=3,P4=8,EP4=10).get)==0

def test_screen():
    # Values on every inclusive boundary, except the strict total-time test.
    lev = {k:dict(empty=[],fp_cases=[],nonempty_zero=[]) for k in ARMS}
    q = dict(levels=lev,pairs={a+'-'+b:{f:dict(mean=-.5 if f.endswith('dice') else
            .25 if f.startswith('macro') else .5) for f in FIELDS} for a,b in PAIRS})
    tl = {k:dict(total=v,peak_gib=1+.25*(k=='EP4'),p90=2) for k,v in zip(ARMS,[10,11,9,9])}
    t = dict(levels=tl,pairs={k:dict(median=v) for k,v in zip(['P4-O','EP4-E','EP4-O'],[10,10,20])})
    meta = dict(variants={k:dict(parameters=v) for k,v in zip(ARMS,[100,70,100,70])})
    def gates():
        return assess(dict(all=q,time=dict(first=t)),meta)
    assert all(x['passed'] for x in gates().values())
    for e in lev['EP4']:
        lev['EP4'][e]=['a']
        assert not gates()['EP4-O']['passed']
        lev['EP4'][e]=[]
    for f in FIELDS:
        v=q['pairs']['EP4-O'][f]
        v['mean']+=-1e-7 if f.endswith('dice') else 1e-7
        assert not gates()['EP4-O']['passed']
        v['mean']=-.5 if f.endswith('dice') else .25 if f.startswith('macro') else .5
    t['pairs']['EP4-O']['median']=19.99999
    assert not gates()['EP4-O']['passed'] and gates()['EP4-E']['passed']
    tl['P4']['total']=10
    assert not gates()['P4-O']['passed']
    meta['variants']['E']['parameters']=71
    assert not gates()['E-O']['passed']

def test_remote_boundary():
    g=np.zeros((2,2,25),bool)
    p=g.copy()
    g[0,0,0]=True
    p[0,0,20]=p[1,1,21]=True
    assert components(g,p)==[dict(component=1,voxels=2,surface=2,min_mm=20.,remote=0)]
    p[0,0,20]=False
    assert components(g,p)[0]['remote']==1
    assert components(~np.ones_like(g),p)[0]['min_mm'] is None
    assert components(g,g)==[]
