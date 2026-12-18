"""比较 30% 正式场与限速场，以及高压缩场 O 与同年 30% 场 O。只比较预测，绝不借用另一场计时。"""
import sys
from pathlib import Path

import numpy as np

from study import HERE,read,rows,sha,verify
from aggregate import dump,export
from effects import FIELDS,EVENTS,REGIONS


def check(folder):
    s=read(folder/'summary.json')
    m=read(folder/'protocol.json')
    assert read(folder/'audit.json')['summary']==sha(folder/'summary.json')
    assert sha(folder/'protocol.json')==sha(Path(s['root'])/'protocol.json')
    assert m['split']=='val' and m['cases']==verify(m['year'])['cases']
    assert s['mode']==m['mode'] and s['year']==m['year']
    return s,m,rows(folder/'paired.csv')


def et_event(row,k):
    gt,n,tp=(int(row[k+'_ET_'+f]) for f in ('target','voxels','tp'))
    if gt==0:
        return 'fp_cases' if n else 'negative'
    if n==0:
        return 'empty'
    return 'nonempty_zero' if tp==0 else 'hit'


def compare(folder):
    s,m,patients=check(folder)
    year=str(s['year'])
    b=s['budget']
    assert b in (30,40,50)
    if b==30:
        assert m['mode']=='formal'
        ref=HERE/('quality-'+year)
        arms=m['methods']
        source='quality_replay.csv'
    else:
        ref=HERE/(year if m['mode']=='formal' else 'quality-'+year)
        arms=['O']
        source='replay.csv'
    old,p,reference=check(ref)
    for key in ['manifest','cases','grid','original','precision','threads','calibration','postprocessing','tta']:
        assert m[key]==p[key],key
    if b==30:
        assert m['methods']==p['methods'] and m['registration']==p['registration']
    masks=rows(folder/source)
    if b==30:
        masks=[r for r in masks if r['quality_run']==p['run']]
    assert len(masks)==len(patients)*len(arms)
    counts={(r['case'],r['method']):int(r['different_voxels']) for r in masks}
    assert len(counts)==len(masks)
    assert [z['case'] for z in patients]==[z['case'] for z in reference]==m['cases']
    values,levels=[],[]
    for k in arms:
        assert all(m['variants'][k][f]==p['variants'][k][f] for f in ['parameters','tensors_sha256','plan'])
        a,c=s['quality']['all']['levels'][k],old['quality']['all']['levels'][k]
        segment=[]
        for new,prev in zip(patients,reference):
            case=new['case']
            ndiff=counts[case,k]
            change={f:float(new[k+'_'+f])-float(prev[k+'_'+f]) for f in FIELDS}
            switches={}
            for r in REGIONS:
                assert new[k+'_'+r+'_target']==prev[k+'_'+r+'_target']
                key=k+'_'+r+'_voxels'
                switches[r+'_switch']=int(bool(int(new[key]))!=bool(int(prev[key])))
            e1,e0=et_event(new,k),et_event(prev,k)
            if not ndiff:
                assert not any(change.values()) and not any(switches.values()) and e1==e0
            segment.append(dict(case=case,method=k,different_voxels=ndiff,
                                current_et=e1,reference_et=e0,**switches,**change))
        values.extend(segment)
        v=np.array([r['different_voxels'] for r in segment])
        delta={f:np.mean([r[f] for r in segment]) for f in FIELDS}
        for f in FIELDS:
            np.testing.assert_allclose(delta[f],a[f]-c[f],atol=1e-10,rtol=0)
        for status,doc in [('current_et',a),('reference_et',c)]:
            for e in EVENTS:
                assert [x['case'] for x in segment if x[status]==e]==doc[e]
        levels.append(dict(year=year,budget=b,method=k,n=len(segment),different_masks=int(sum(v>0)),
            different_voxels=int(v.sum()),max_case_voxels=int(v.max()),
            et_event_changes=sum(r['current_et']!=r['reference_et'] for r in segment),
            **{f:sum(x[f] for x in segment) for f in switches},
            **delta,
            quality_gate_changed=int(s['gates'][k]['quality']!=old['gates'][k]['quality']) if k!='O' else ''))
    export(folder/'same_model_differences.csv',values)
    export(folder/'same_model_summary.csv',levels)
    dump(folder/'same_model_audit.json',dict(current=m['run'],reference=p['run'],gpu=[m['gpu'],p['gpu']],
        measured='within-subject differences of current versus reference for the same tensors',
        code=sha(Path(__file__)),reference_files={f:sha(ref/f) for f in ['summary.json','protocol.json','paired.csv']},
        current_files={f:sha(folder/f) for f in ['summary.json','protocol.json','paired.csv',source,
            'same_model_differences.csv','same_model_summary.csv']}))
    print(year,b,{r['method']:(r['different_masks'],r['different_voxels'],r['et_event_changes']) for r in levels})


if __name__=='__main__':
    assert __debug__ and len(sys.argv)>1
    for path in sys.argv[1:]:
        compare(Path(path))
