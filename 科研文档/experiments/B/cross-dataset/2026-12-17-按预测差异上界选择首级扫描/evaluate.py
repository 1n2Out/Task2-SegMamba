"""Use archived metrics only after the label-free decisions have been locked."""
import csv,sys
from pathlib import Path
import numpy as np
from select_scan import HERE,MAP,REGIONS,sha,save,export,read,archive,folder,protocol
LOCK='ec4935ad4ae0cb1ccbb895cfba4d89e8ef3dfc7c8cd0947e91ce073fd4e1fe23'
FIELDS=[r+'_'+m for r in ('macro','WT','TC','ET') for m in ('dice','hd95_mm')]

def table(p):
    with p.open() as stream:
        return list(csv.DictReader(stream))

def delta(x,ids,dice=True,fn=np.mean):
    idx=np.random.default_rng(42).integers(0,len(x),(10000,len(x)))
    ci=np.quantile(fn(x[idx],axis=1),[.025,.975]).tolist()
    sign=x if dice else -x
    loo=(x.sum()-x)/(len(x)-1)
    return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),ci95=ci,
         positive=int(sum(sign>0)),tie=int(sum(sign==0)),negative=int(sum(sign<0)),
         worst=ids[np.argmin(sign)],loo=[float(loo.min()),float(loo.max())])

def analyze(rows):
    ids=[z['case'] for z in rows]
    def vals(k):
        return np.asarray([z[k] for z in rows])
    def who(flag):
        return [c for c,v in zip(ids,flag) if v]
    out=dict(n=len(ids),arms={},quality={},common={},gates={})
    gates=out['gates']
    target=vals('F_ET_target')
    sub=vals('small')==1
    low=vals('low')==1
    for k in ['F','C']:
        def v(f):return vals(k+'_'+f)
        n,h,s=v('ET_voxels'),v('ET_tp'),v('seconds')
        out['arms'][k]=dict(quality={f:float(v(f).mean()) for f in FIELDS},
            positive_empty=who((target>0)&(n==0)),zero=who((target>0)&(n>0)&(h==0)),
            fp=who((target==0)&(n>0)),fp_voxels=int(n[target==0].sum()),
            median=float(np.median(s)),p90=float(np.percentile(s,90)),peak=float(v('peak').max()/2**30),total=float(s.sum()))
    f,c=out['arms'].values()
    gain=100*(1-vals('C_seconds')/vals('F_seconds'))
    out['saving']=delta(gain,ids,True,np.median)
    gates.update(speed=out['saving']['median']>=10,p90=c['p90']<=f['p90'],total=c['total']<f['total'],
                 memory=c['peak']<=f['peak']+.25)
    for event in ['positive_empty','zero','fp']:
        gates[event]=len(c[event])<=len(f[event])
    for field in FIELDS:
        d=delta(vals('C_'+field)-vals('F_'+field),ids,field.endswith('dice'))
        out['quality'][field]=d
        gates[field]=d['mean']>=-.5 if field.endswith('dice') else d['mean']<=(.25 if field.startswith('macro') else .5)
    for reg in REGIONS:
        ok=(vals('F_'+reg+'_target')>0)&(vals('C_'+reg+'_voxels')>0)&(vals('F_'+reg+'_voxels')>0)
        out['common'][reg]={m:delta((vals('C_'+reg+'_'+m)-vals('F_'+reg+'_'+m))[ok],who(ok),m=='dice')
                           for m in ('dice','hd95_mm')}
    out['drops']=who(vals('C_macro_dice')-vals('F_macro_dice')< -1)
    out['small_recall']=delta(100*(vals('C_ET_tp')-vals('F_ET_tp'))[sub]/target[sub],who(sub))
    out['low_tc']=delta((vals('C_TC_dice')-vals('F_TC_dice'))[low],who(low))
    out['passed']=all(gates.values())
    return out

def main(out):
    assert sha(out/'selection.json')==LOCK
    sel=read(out/'selection.json')
    assert sha(out/'bounds.csv')==sel['bounds'] and sha(out/'inputs.sha256')==sel['inputs']
    inputs={p:h for h,p in (line.split('  ',1) for line in (out/'inputs.sha256').read_text().splitlines())}
    bounds={(x['parent'],x['arm'],x['case'],x['region']):x for x in table(out/'bounds.csv')}
    summary,allrows,files={},{},{str(Path(__file__)):sha(Path(__file__))}
    for name,mapping in MAP.items():
        pick=sel['conditions'][name]
        ids=protocol(mapping['I'][0])['val']
        cal=pick['calibration']
        probe={'2020 O':'20a','2020 A':'20a','2021 O':'21o','2021 A':'21a'}[name]
        assert cal==read(archive(probe,'probe.json'))['patients']
        selected=pick['primary']['U']['pick']
        result=summary[name]=dict(selected=selected,simple=pick['primary']['gap']['pick'],arms={})
        for arm,(k,ref,cand) in mapping.items():
            def load(file):
                p=archive(k,file)
                files[str(p)]=sha(p)
                return table(p)
            rows=load('paired.csv')
            assert [r['case'] for r in rows]==ids
            times={(r['case'],r['method']):r for r in load('timing.csv') if int(r['round'])==1}
            cohort=[]
            for row in rows:
                case=row['case']
                mask_sha=read(folder(k)/'scores'/(case+'.json'))['masks_sha256']
                current=dict(parent=name,arm=arm,case=case,calibration=int(case in cal),
                             small=int(row['small']),low=int(row['low']),overlap=int(row.get('overlap',0)))
                for which,method in [('F',ref),('C',cand)]:
                    assert inputs[str(folder(k)/method/(case+'.nii.gz'))]==mask_sha[method]
                    for field in FIELDS+[r+'_'+s for r in REGIONS for s in ('tp','target','voxels')]:
                        current[which+'_'+field]=float(row[method+'_'+field])
                    for field in ['seconds','peak']:
                        current[which+'_'+field]=float(times[case,method][field])
                for reg in REGIONS:
                    x=bounds[name,arm,case,reg]
                    assert current['F_'+reg+'_voxels']==int(x['a']) and current['C_'+reg+'_voxels']==int(x['b'])
                    loss=current['F_'+reg+'_dice']-current['C_'+reg+'_dice']
                    u=100*float(x['U'])
                    assert loss<=u+1e-10
                    current[reg+'_loss']=loss
                    current[reg+'_bound']=u
                    current[reg+'_exceeds_gap']=int(loss>100*float(x['gap'])+1e-10)
                assert current['F_macro_dice']-current['C_macro_dice']<=np.mean([current[r+'_bound'] for r in REGIONS])+1e-10
                cohort.append(current)
            allrows[name,arm]=cohort
            primary=[r for r in cohort if not r['calibration']]
            assert len(primary)==(47 if '2020' in name else 171)
            item=result['arms'][arm]=dict(primary=analyze(primary),full=analyze(cohort),
                calibration_s={a:sum(r[a+'_seconds'] for r in cohort if r['calibration']) for a in ('F','C')},
                session=k,reference=ref,candidate=cand)
            if '2021' in name:
                item['distinct']=analyze([r for r in primary if not r['overlap']])
        print(name,selected,flush=True)
        for k,z in result['arms'].items():
            item=z['primary']
            print(k,item['saving']['median'],item['quality']['macro_dice']['mean'],item['quality']['macro_hd95_mm']['mean'],
                  [k for k,v in item['gates'].items() if not v],item['drops'],flush=True)
        result['selected_passed']=selected!='F' and result['arms'][selected]['primary']['passed']
        result['calibration_forward_count']=len(cal)*(2 if selected=='I' else 3)
    outrows=sum(allrows.values(),[])
    export(out/'patients.csv',outrows)
    all_ok=all(x['selected_passed'] for x in summary.values())
    avoided=any(x['selected']=='P4' and not x['arms']['I']['primary']['passed'] for x in summary.values())
    skipped=any(x['selected']=='I' for x in summary.values())
    violations=sum(x[r+'_exceeds_gap'] for x in outrows for r in REGIONS)
    save(out/'evaluation.json',dict(conditions=summary,selection_sha=LOCK,sources=files,rows=len(outrows),
        regions=len(outrows)*3,violations_U=0,violations_gap=violations,all_pass=all_ok,avoided=avoided,
        picked_skip=skipped,continue_evaluation=all_ok and avoided and skipped,
        same_simple=all(x['selected']==x['simple'] for x in summary.values())))
    print('Bound vs gap violations',0,violations,flush=True)
if __name__=='__main__':
    main(Path(sys.argv[1]))
