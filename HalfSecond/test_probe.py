import unittest
import numpy as np
import probe


class TestProbe(unittest.TestCase):
    def test_parser(self):
        self.assertEqual(probe.parse('SEND FIFTEEN BOXES TO GATE SIXTY.'),[15,60])
        self.assertEqual(probe.parse('Gate twenty-two needs 57 boxes'),[57,22])
        self.assertEqual(probe.parse('gate twenty gate thirty'),[None,None])
        self.assertEqual(probe.parse('gate five'),[None,5])

    def test_sweep(self):
        x = np.ones(32000, np.float32)
        def mock(a): return [int(a[1600]), int(a[20000])]
        r = probe.sweep(x,[(0,200),(1200,1300)],[1,1],mock)
        self.assertEqual(r['first'],[0,0])
        self.assertEqual(r['oracle'],[1,1])
        self.assertEqual(r['largest'],[1,0])
        self.assertEqual(len(r['windows']),16)
        self.assertTrue(np.all(x==1.))
        self.assertFalse(any(v['gain']==[1,1] for v in r['windows']))

    def test_negative_gain(self):
        x=np.ones(16000,np.float32)
        r=probe.sweep(x,[(0,100)],[0,5],lambda a:[int(a[3]),5])
        self.assertEqual(r['windows'][0]['gain'],[-1,0])
        self.assertEqual(r['oracle'],[1,1])
        self.assertRaises(ValueError,probe.erase,x,[(950,1100)])
