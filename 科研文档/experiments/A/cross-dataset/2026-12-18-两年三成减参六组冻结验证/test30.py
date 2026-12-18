"""Regression against two immutable validation reports, plus synthetic edge cases."""
import unittest
import numpy as np

from study import V,B,COUNTS,ARMS,PAIRS,verify,rows,read,order
from effects import FIELDS,REGIONS,compare,timing_summary,screen,effect
from aggregate import groups
from costs import costs


class Regress(unittest.TestCase):
    def test_order(self):
        cycle = [order(i) for i in range(6)]
        assert all(sorted(x)==sorted(ARMS) for x in zip(*cycle))
        assert sorted((a,b) for line in cycle for a,b in zip(line,line[1:]))==sorted(
            (a,b) for a in ARMS for b in ARMS if a!=b)
        assert len(PAIRS)==8 and len({a+'-'+b for a,b in PAIRS})==8

    def test_costs(self):
        for y in COUNTS:
            d = read(B/str(y)/'allocation.json')
            p = read(B/str(y)/'pruning.json')
            plans = dict(zip(ARMS,[None,None,d['budgets']['30'],p['budgets']['30'],d['fixed'],d['budgets']['30']]))
            m = dict(year=y,methods=ARMS,variants={k:dict(parameters=n,state_bytes=4*n,cpu_build_s=0,
                     plan=plans[k]) for k,n in zip(ARMS,COUNTS[y])})
            results,layers,blocks = costs(m)
            assert len(layers)==48 and len(blocks)==24
            for r in blocks:
                if r['method']=='V-Auto':
                    assert r['saved']==sum(n for b,n in plans['V-Auto']['by_block'].items() if b.startswith(r['block']))
            for k in ARMS[1:]:
                self.assertAlmostEqual(sum(x['share_pct'] for x in layers if x['method']==k),100)
            assert results['V-Auto']['changed_layers']==(5 if y==2020 else 7)
            assert results['V-Fixed']['changed_layers']==2 and results['P-L1']['changed_layers']==8

    def test_decision_boundaries(self):
        a = 'V-Auto'
        x = dict(levels={k:dict(empty=[],nonempty_zero=[],fp_cases=[]) for k in [a,'O']},
                 pairs={a+'-O':{f:dict(mean=-.5 if f.endswith('dice') else (.25 if f.startswith('macro') else .50))
                                 for f in FIELDS}})
        t = dict(levels={a:dict(peak_gib=2.25),'O':dict(peak_gib=2.)})
        counts = {a:dict(parameters=70),'O':dict(parameters=100)}
        def gate(formal=True):
            return screen(x,t,counts,['O',a],30,formal)[a]
        assert gate()['passed'] and gate(False)['passed'] is None
        x['levels'][a]['fp_cases']=['one_voxel']
        assert gate()['failed']==['fp_cases']
        x['levels'][a]['fp_cases']=[]
        x['pairs'][a+'-O']['TC_dice']['mean'] = float(np.nextafter(-.5,-1))
        assert gate()['failed']==['TC_dice']
        counts[a]['parameters']=71
        assert gate()['failed']==['TC_dice','parameters']

    def test_bootstrap(self):
        x = np.array([-.3,-.01,.0,.1,1.,3.,10.])
        r = effect(x,list('1234567'),adjust=True)
        independent = np.random.default_rng(42).choice(x,(10000,7),replace=True).mean(axis=1)
        np.testing.assert_allclose(r['ci_family6'],np.quantile(independent,[.025/6,1-.025/6]))
        assert r['better']==4 and r['tied']==1 and r['worse']==2

    def test_prior_all_endpoints(self):
        for y in COUNTS:
            m = verify(y)
            old = read(V/str(y)/'summary.json')
            records = rows(V/str(y)/'paired.csv')
            methods = ['O','V']
            db = {r['case']:{k:{f:float(r[k+'_'+f]) for f in FIELDS+
                 [reg+'_'+field for reg in REGIONS for field in ('voxels','target','tp')]} for k in methods}
                 for r in records}
            for group,ids in groups(y,db).items():
                q = compare(db,ids,methods,[('V','O')],full=group=='all')
                assert q['n']==old[group]['n']
                for field in FIELDS:
                    a,b = [s['pairs']['V-O'][field] for s in (q,old[group])]
                    for name in ['mean','median','ci95','better','tied','worse','loo_range']:
                        np.testing.assert_allclose(a[name],b[name],atol=1e-12,rtol=0)
                for k in methods:
                    for f in ['empty','nonempty_zero','fp_cases','fp_voxels']:
                        assert q['levels'][k][f]==old[group]['levels'][k][f]
                    self.assertAlmostEqual(q['levels'][k]['recall'],old[group]['levels'][k]['recall'])
            runs = {c:{'runs':[{},{}]} for c in m['cases']}
            for line in rows(V/str(y)/'timing.csv'):
                runs[line['case']]['runs'][int(line['round'])-1][line['method']]=dict(
                    seconds=float(line['seconds']),peak=int(line['peak']))
            for name,indices in [('first',[0]),('repeat_first',[0]),('repeat_reverse',[1]),('repeated_mean',[0,1])]:
                t = timing_summary(runs,m['cases' if name=='first' else 'repeated'],indices,methods,[('V','O')],True)
                assert all(
                    t['levels'][k]==old['time'][name]['levels'][k] for k in methods)
                for f in ['median','ci95','total_gain']:
                    np.testing.assert_allclose(t['pairs']['V-O'][f],old['time'][name]['pairs']['V-O'][f])


if __name__=='__main__':
    unittest.main(verbosity=2)
