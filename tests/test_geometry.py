import unittest
import numpy as np
from reference_path import ReferencePath
from simulator import UnicycleSimulator
from models.unicycle import transition
from metrics import tracking_rmse

class Tests(unittest.TestCase):
    def setUp(self): self.p = ReferencePath([[0,0],[2,0],[2,3]])
    def test_geometry(self):
        self.assertEqual(self.p.length, 5)
        np.testing.assert_allclose(self.p.position([0,1,2,5]), [[0,0],[1,0],[2,0],[2,3]])
        np.testing.assert_allclose(self.p.pose(2), [2,0,np.pi/2])
        np.testing.assert_allclose(self.p.pose(5), [2,3,np.pi/2])
    def test_projection(self):
        r = self.p.project([1,.2]); self.assertAlmostEqual(r.s,1); self.assertAlmostEqual(r.distance,.2)
        self.assertAlmostEqual(self.p.project([1,0],s_min=3).s,3)
        self.assertAlmostEqual(self.p.project([9,9],s_min=2,s_max=2).s,2)
    def test_crossing(self):
        p=ReferencePath([[-1,-1],[1,1],[-1,1],[1,-1]])
        self.assertEqual(p.project([0,0]).segment_index,0)
        self.assertEqual(p.project([0,0],s_min=3).segment_index,2)
    def test_validation(self):
        with self.assertRaises(ValueError): ReferencePath([[0,0],[0,0]])
        with self.assertRaises(ValueError): self.p.position(-1)
    def test_sample(self):
        s,p=self.p.sample(2); np.testing.assert_allclose(s,[0,2,4,5])
    def test_sim(self):
        sim=UnicycleSimulator(h=.1)
        sim.step([1,0]); np.testing.assert_allclose(sim.state,[.1,0,0]); self.assertEqual(tracking_rmse(sim.states,self.p),0)
        np.testing.assert_allclose(transition([0,0,0],[1,1],1),[np.sin(1),1-np.cos(1),1])
        self.assertEqual(transition(np.zeros((4,3)),[1,0],.1).shape,(4,3))
