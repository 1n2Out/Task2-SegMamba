"""Verify calibration from saved masks by discrete optimization and audit disjoint components."""
from pathlib import Path
import sys,hashlib,json,math
import numpy as np
from design import RULE, HERE, ARMS
from components import check_events
from score_projection import data, read, digest
sys.path.insert(0,str(RULE))
from hwh_dice_check import exact

def main(root):
    p=read(root/'protocol.json')
    m=data.load_manifest(data.DEFAULT_DATA_ROOT/'split_seed42.json')
    train=m['splits']['train']
    deep=train[::math.ceil(len(train)/8)]
    rest=[c for c in train if c not in deep]
    n=8 if p['year']==2020 else 16
    cal=rest[::math.ceil(len(rest)/n)]
    assert cal==p['scan'] and len(cal)==n and deep==p['calibration']
    assert not set(cal)&set(deep) and set(cal+deep)<=set(train)
    s=read(root/'selection.json')
    assert p['lock_sha']==digest(root/'selection.json') and s['written']<=p['started']
    assert sorted(s['rows'])==sorted(cal)
    excess=0.
    values=np.zeros((2,2,len(cal),3))
    flags=np.zeros((2,len(cal),3),dtype=bool)
    for i,c in enumerate(cal):
        def load(k):
            a=np.load(root/'calibration'/k/(c+'.npy'),allow_pickle=False)
            assert a.shape==(240,240,155) and set(np.unique(a))<={0,1,2,4}
            return a
        full=load('V')
        for j,k in enumerate(('I','P4')):
            z=load('V'+k)
            active=(full!=0)|(z!=0)
            counts=np.bincount(5*full[active]+z[active],minlength=25).reshape(5,5)
            for r,(name,labels) in enumerate([('WT',[1,2,4]),('TC',[1,4]),('ET',[4])]):
                a,b,t=map(int,(counts[labels,:].sum(),counts[:,labels].sum(),counts[np.ix_(labels,labels)].sum()))
                rec=s['rows'][c]['metrics'][k][name]
                assert (a,b,t)==tuple(rec[v] for v in ('a','b','c'))
                u=float(exact(a,b,t)[0])
                gap=1-2*t/(a+b) if a+b else 0.
                excess=max(excess,abs(u-rec['U']),abs(gap-rec['gap']))
                flags[j,i,r]=bool(a)!=bool(b)
                values[:,j,i,r]=[u,gap]
    assert excess<1e-12
    for i,k in enumerate(['U','gap']):
        scores=values[i].mean(1)
        ok=(scores.max(1)<=.005)&~flags.any((1,2))
        pick='I' if ok[0] else 'P4' if ok[1] else 'F'
        assert s[k]['pick']==pick
        for j,arm in enumerate(('I','P4')):
            np.testing.assert_allclose(scores[j],[s[k]['means'][arm][r] for r in ['WT','TC','ET']])
            assert s['counts'][arm]==int(flags[j].sum())
    checked=check_events(root,p['cases'])
    report=dict(regions=n*6,max_err=excess,n_disjoint=checked,choice=s['U']['pick'],simple=s['gap']['pick'],
        inputs={k:digest(root/k) for k in ['components.csv','regions.csv','risk.json','selection.json','protocol.json']},
        code={str(f):digest(f) for f in (Path(__file__),HERE/'components.py',RULE/'hwh_dice_check.py')})
    with (root/'checks.json').open('x') as f:json.dump(report,f,indent=2)
    print('OK',checked,excess,s['U']['pick'])

if __name__=='__main__':main(Path(sys.argv[1]))
