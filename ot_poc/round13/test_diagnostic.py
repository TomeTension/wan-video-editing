"""Small CPU solver tests for R13. No model setup, no GPU sampling."""
from diagnose import *
from test_fresh import Backend
import unittest
from unittest.mock import patch

class Cases(unittest.TestCase):
    def test_neutral(self):
        for k in [2,5,19,21]:
            b=Backend(k)
            full,f,meta=neutral(b,b,None)
            self.assertEqual(b.count,60)
            self.assertTrue((full==20*(CFG+ETA*5)).all())
            if k>19:
                self.assertIsNone(f)
                continue
            self.assertEqual(f[1],k)
            y,n,_=run_suffix(b,b,f,f[2],None,'BM',1.,None)
            self.assertEqual(n,3*(19-k))
            self.assertEqual(float(y[0,0,0,0,3]),20*CFG+ETA*5*k)
    def test_replacement(self):
        for cut in [0,2,4,6]:
            for val in (0.,.5,1.):
                b=Backend(3)
                x=b.start()
                u=torch.ones_like(x[1])
                for j in range(cut):
                    x=b.advance(x,j,u*(CFG+5*ETA))
                pack=b.copy_state(x),cut,None,u*CFG,u*5,None
                y,trace=apply_labels(b,b,pack,u*val,None)
                self.assertEqual(b.count,3*(19-cut))
                self.assertEqual(len(trace),20-cut)
                self.assertTrue((y==20*CFG+ETA*5*(cut+val*(20-cut))).all())
    def test_cached_timing(self):
        for k in (2,4,6):
            for q in (0,k,4):
                b=Backend(k)
                x=torch.ones_like(b.start()[1])
                z={'mask':np.ones((1,1,1,1),dtype='float32')}
                for j in range(k+1):
                    z[f'v{j}']=(x*CFG).numpy()
                    z[f'd{j}']=(x*5).numpy()
                doc={'k':k,'branch_input':hash_arr(x*k*(CFG+5*ETA))}
                with patch.object(torch.Tensor,'cuda',lambda t:t):
                    fork=cached_fork(b,z,doc,q)
                self.assertEqual(b.count,3*max(0,q-k))
                self.assertEqual(len(fork[0][0]),q)
                self.assertTrue((fork[0][1]==(CFG+5*ETA)*q).all())
    def test_occupancy(self):
        for s in PLAN['sources']:
            p=ELEVEN/'inputs'/s
            labels=np.load(p/'roi.npy')
            t=occupancy(p)
            self.assertEqual(t.shape,(1,1,5,32,56))
            self.assertTrue(((t>=0)&(t<=1)).all())
            np.testing.assert_allclose(t.sum(axis=(3,4)).ravel()*64,labels[::4].sum(axis=(1,2)))
if __name__=='__main__':unittest.main()
