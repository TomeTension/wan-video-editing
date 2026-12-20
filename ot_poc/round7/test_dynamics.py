from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from dynamics import dynamics, SHAPE


class TestDynamics(unittest.TestCase):
    def test_known_change_and_support(self):
        fg=np.zeros(SHAPE,bool)
        fg[:,:,:28]=True
        m=np.where(fg,1.,.5)
        bank={'e_0':np.where(fg,4.,1.),'e_1':np.where(fg,4.,1.),'e_2':np.ones(SHAPE)}
        trace=dict(event=2,support=[.9,.9,1.])
        rows=dynamics('x',bank,fg,m,trace)
        self.assertAlmostEqual(rows[2]['log_odds_change'],np.log(4))
        self.assertAlmostEqual(rows[2]['ler_space_pp'],-30.)
        self.assertAlmostEqual(rows[2]['ler_time_pp'],0.)
        self.assertEqual([r['at_event'] for r in rows],[False,False,True])
        trace['support'][1]=.8
        with self.assertRaisesRegex(ValueError,'inconsistent'):
            dynamics('x',bank,fg,m,trace)
