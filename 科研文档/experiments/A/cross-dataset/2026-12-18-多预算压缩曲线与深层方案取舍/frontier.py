"""Build a three-budget table and list the first observed failures without interpolating."""
import sys
from pathlib import Path

from spec_d import B,D,REG,METHODS,anchor,locked,read,rows,sha
from aggregate import dump,export
from effects import EVENTS,FIELDS


def directory(y,b,formal):
    if b==30:
        return anchor(y,formal)[0]
    return D/(('' if formal else 'quality-')+f'{y}-b{b}')


def rank_sheet():
    data = []
    for y in (2020,2021):
        locked(y,40)
        plans = read(B/str(y)/'allocation.json')['budgets']
        pruning = read(B/str(y)/'pruning.json')['budgets']
        for budget in ['20','30','40','50']:
            plan = plans[budget]
            for layer,r in plan['ranks'].items():
                block = layer.rsplit('.',2)[0]
                data.append(dict(year=y,budget=budget,layer=layer,rank_auto_and_w=r or 'intact',
                    saved=plan['by_layer'][layer],share_pct=100*plan['by_layer'][layer]/plan['saved'],
                    block_share_pct=100*plan['by_block'][block]/plan['saved'],
                    pruned_block_kept=len(pruning[budget]['keep'][block]),
                    pruned_block_removed=pruning[budget]['removed'][block]))
    assert len(data)==64
    return data


def build(formal,output):
    table,contrasts,anchors,failed,checks = [],[],[],[],{}
    decisions = {}
    for y in (2020,2021):
        ids = None
        first = {}
        for b in (30,40,50):
            folder = directory(y,b,formal)
            m,q,a = [read(folder/file) for file in ['protocol.json','summary.json','audit.json']]
            assert a['summary']==sha(folder/'summary.json') and q['year']==y and q['budget']==b
            assert q['mode']==('formal' if formal else 'quality') and a['run']==m['run']
            assert ids is None or m['cases']==ids
            ids = m['cases']
            assert a['masks']==len(ids)*len(m['methods'])
            if b!=30:
                assert m['registration']==REG and m['methods']==METHODS
                assert Path(m['anchor'])==anchor(y,formal)[1]
            checks[f'{y}-{b}'] = {f:sha(folder/f) for f in
                ['protocol.json','summary.json','audit.json','levels.csv','effects.csv','paired.csv','focus.csv']}
            levels = {r['method']:r for r in rows(folder/'levels.csv')}
            cohort = q['quality']['all']
            for k in METHODS+(['V-Fixed'] if b==30 else []):
                level = levels[k]
                info = cohort['levels'][k]
                assert int(level['parameters'])==m['variants'][k]['parameters']
                assert abs(float(level['macro_dice'])-info['macro_dice'])<1e-10
                assert abs(float(level['macro_hd95_mm'])-info['macro_hd95_mm'])<1e-10
                assert int(level['fp_cases'])==len(info['fp_cases'])
                if k=='O':
                    anchors.append(dict(budget=b,run=m['run'],gpu=m['gpu'],**level))
                    continue
                pair = k+'-O'
                stats = cohort['pairs'][pair]
                small = q['quality']['small']['pairs'][pair]['recall']
                gate = q['gates'][k]
                assert gate['passed']==a['decisions'][k]
                result = dict(budget=b,run=m['run'],gpu=m['gpu'],mode=q['mode'],
                   quality_pass=gate['quality'],**level)
                result['et_negatives'] = len(ids)-cohort['positive']
                result['small_n'] = q['quality']['small']['n']
                result['encoder5_share_pct'] = next(r['share_pct'] for r in rows(folder/'blocks.csv')
                    if r['method']==k and r['block']=='encoder5')
                for f,d in [('macro_dice',stats['macro_dice']),('macro_hd95_mm',stats['macro_hd95_mm']),('small_recall',small)]:
                    result[f+'_difference'] = d['mean']
                    result[f+'_lo95'],result[f+'_hi95'] = d['ci95']
                    assert abs(float(level[f])-float(levels['O'][f])-d['mean'])<1e-9
                result['fp_delta'] = len(info['fp_cases'])-len(cohort['levels']['O']['fp_cases'])
                if formal:
                    result['saving_lo95'],result['saving_hi95'] = q['timing']['first']['pairs'][pair]['ci95']
                table.append(result)
                if gate['failed'] and k not in first:
                    first[k] = b
                    for f in gate['failed']:
                        people,extreme = [],''
                        if f in EVENTS:
                            people = [c for c in info[f] if c not in cohort['levels']['O'][f]]
                        elif f in FIELDS:
                            people = [stats[f]['worst_case']]
                            extreme = stats[f]['worst']
                        failed.append(dict(year=y,method=k,first_failed_budget=b,criterion=f,
                            new_event_or_worst_case='|'.join(people),worst_effect=extreme,
                            all_macro_drops_gt1='|'.join(stats['drops'])))
            for ref in ('W','P-L1'):
                key = 'V-Auto-'+ref
                family = 6 if b==30 else 8
                pair = cohort['pairs'][key]
                stat = pair['macro_dice']
                lo,hi = stat['ci_family'+str(family)]
                contrasts.append(dict(year=y,budget=b,reference=ref,family=family,
                    delta_parameters=q['cost']['V-Auto']['parameters']-q['cost'][ref]['parameters'],
                    macro_dice=stat['mean'],lo95=stat['ci95'][0],hi95=stat['ci95'][1],
                    lo_adjusted=lo,hi_adjusted=hi,macro_hd95_mm=pair['macro_hd95_mm']['mean'],
                    small_recall_pp=q['quality']['small']['pairs'][key]['recall']['mean'],
                    auto_pass=q['gates']['V-Auto']['passed']))
        decisions[y] = {k:first.get(k) for k in METHODS[1:]}
    assert len(table)==20 and len(anchors)==6 and len(contrasts)==12
    consistent = {}
    for b in [30,40,50]:
        for ref in ['W','P-L1']:
            points = [r for r in contrasts if r['budget']==b and r['reference']==ref]
            assert len(points)==2
            consistent[str(b)+'-'+ref] = all(r['auto_pass'] and r['lo_adjusted']>0 for r in points) if formal else None
    output.mkdir(exist_ok=True,parents=True)
    export(output/'frontier.csv',table)
    export(output/'reference.csv',anchors)
    export(output/'auto_comparisons.csv',contrasts)
    export(output/'ranks.csv',rank_sheet())
    if failed:
        export(output/'first_failures.csv',failed)
    dump(output/'observations.json',dict(formal=formal,first_failed_budget=decisions,
         supported_macro_comparisons=consistent,inputs=checks,code=sha(Path(__file__))))
    print(decisions,consistent)


if __name__=='__main__':
    assert sys.argv[1] in ('formal','quality')
    build(sys.argv[1]=='formal',Path(sys.argv[2]))
