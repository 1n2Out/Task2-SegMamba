"""Checks of the fixed frontier protocol, with no inference or validation scoring."""
import unittest

import spec_d as plan
from frontier import rank_sheet
from effects import compare,screen
from verify30 import compare_quality,decisions
from aggregate import effect_tables


class Check(unittest.TestCase):
    def test_locks_and_order(self):
        all_pairs = sorted((a,b) for a in plan.METHODS for b in plan.METHODS if a!=b)
        assert sorted((a,b) for j in range(4) for a,b in zip(plan.order(j),plan.order(j)[1:]))==all_pairs
        n = 0
        for y,b in plan.JOBS:
            prior,config = plan.locked(y,b)
            assert config['V-Auto']==config['W']
            n+=4*(len(prior['cases'])+len(prior['repeated']))
        assert n==2136
        assert len(rank_sheet())==64

    def test_synthetic_statistics(self):
        db = {}
        for i in range(10):
            case = db[str(i)] = {}
            for j,k in enumerate(plan.METHODS):
                z = case[k] = {'ET_voxels':10+i,'ET_tp':5+i-j,'ET_target':12+i}
                for region in ('macro','WT','TC','ET'):
                    z[region+'_dice'] = 85-(j*2-i*.5)*.04
                    z[region+'_hd95_mm'] = 1+j/12
                    z[region+'_target'] = 12+i
                    z[region+'_voxels'] = 10+i
        ids = list(db)
        q = compare(db,ids,plan.METHODS,plan.PAIRS,full=True,family=8)
        records = {c:dict(scores=d) for c,d in db.items()}
        assert compare_quality({'all':q},{'all':ids},records,plan.METHODS,plan.PAIRS,8)==45
        costs = {k:dict(parameters=100 if k=='O' else 60) for k in plan.METHODS}
        metrics = effect_tables({'all':q},costs,plan.PAIRS,8)
        assert len([r for r in metrics if r['lo_family8']!=''])==2
        t = dict(levels={k:dict(peak_gib=2) for k in plan.METHODS})
        for budget in [40,50]:
            gate = screen(q,t,costs,plan.METHODS,budget,True)
            verified = decisions(dict(mode='formal',variants=costs),
                dict(quality={'all':q},timing={'first':t},gates=gate),plan.METHODS,budget)
            assert all(v==(budget==40) for v in verified.values())


if __name__=='__main__':
    unittest.main(verbosity=2)
