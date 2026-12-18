import unittest
import numpy as np
from budget import BLOCKS, greedy, options, prune_plan


class TestAllocation(unittest.TestCase):
    def test_formula(self):
        s,e = options(4,4,[4,3,2,1])
        self.assertEqual(s.tolist(),[0,320,208,96])
        np.testing.assert_allclose(e,[0,.6,.3,.1])

    def test_zero_tie_and_repair(self):
        null = options(4,4,np.zeros(4))
        plan,trail = greedy({'z':null,'a':null},90,200)
        self.assertEqual(plan['ranks'],{'a':3,'z':None})
        self.assertEqual(trail[0]['gain'],96)
        # Full-to-rank jump is limited to the least compression meeting the budget.
        opts = {'x':(np.array([0,100,80,40]),np.array([0,.05,.045,.04]))}
        p,t = greedy(opts,70,110)
        self.assertEqual((t[0]['proposed'],p['ranks']['x']),(1,2))

    def test_bounds(self):
        opts = {'x':options(4,4,[4,3,2,1])}
        self.assertEqual(greedy(opts,0,5)[0]['ranks']['x'],None)
        self.assertRaises(ValueError,greedy,opts,97,150)
        self.assertRaises(ValueError,greedy,opts,321,322)

    def test_inputs(self):
        self.assertRaises(ValueError,options,4,2,[0,1])
        self.assertRaises(ValueError,options,4,2,[1,np.nan])
        self.assertRaises(ValueError,options,4,2,[1,-1e-4])
        self.assertEqual(options(4,2,[1,-1e-11])[1][1],0)

    def test_pruning(self):
        dims = {f'{k}.conv{i}.conv':(4,4) for i in (1,2) for k in BLOCKS}
        orders = {k:[3,0,1,2] for k in BLOCKS}
        p = prune_plan(dims,orders,4*216,4*216,4*216)
        self.assertTrue(all(v==[0,1,2] for v in p['keep'].values()))
        self.assertRaises(ValueError,prune_plan,dims,orders,1,1,8)


if __name__=='__main__':
    unittest.main()
