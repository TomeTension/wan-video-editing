"""Small CPU tests, including limiting cases of the constrained controls."""
import unittest
from rules import *
from diagnose import matrix,contraction
from score18 import select
import torch
torch.set_num_threads(1)
class Rules(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.d=torch.randn(1,16,5,3,6)
        self.alt=torch.randn_like(self.d)
        w=torch.rand(1,1,5,3,6)
        self.m={'H':w,'posA':torch.rand_like(w),'cfA':torch.rand_like(w)}
    def go(self,mode,**kw):
        return edit(self.d,self.alt,{**self.m,**kw},mode,'A')[0]
    def test_redistribution(self):
        for kind in ['B4','B5']:
            u=self.go(kind)
            w=self.m['H'].double()
            b=self.m['posA' if kind=='B4' else 'cfA'].double()
            for i in range(5):
                x,y=self.d[:,:,i].double(),u[:,:,i].double()
                self.assertLess(abs(float(x.norm()/y.norm())-1),1.e-6)
                self.assertGreater(float(((x.square()-y.square())*b[:,:,i]).sum()),0.)
                self.assertTrue(torch.all(x*y>=0))
    def test_missing_evidence(self):
        for mode in ('B2','B3','B4','B5'):
            for override in [dict(H=self.m['H']*0),dict(cfA=self.m['H']*0,posA=self.m['H']*0)]:
                self.assertTrue(torch.equal(self.go(mode,**override),self.d))
    def test_flat(self):
        self.assertTrue(torch.equal(self.go('B5',cfA=torch.ones_like(self.m['H'])*.7),self.d))
    def test_zeros(self):
        self.d[:,:,1]=0.
        self.assertTrue(torch.equal(self.go('B5')[:,:,1],self.d[:,:,1]))
    def test_ideal(self):
        self.d=torch.tensor([[[[[2.,1.]]]]])
        out=self.go('B5',H=torch.ones_like(self.d),cfA=torch.tensor([[[[[0.,1.]]]]]))
        self.assertAlmostEqual(float(out[...,0].square())-4,.75*4/5,places=5)
    def test_switch(self):
        self.assertTrue(torch.equal(self.go('B0'),self.d))
        for k,m,n in [(2,'C1','C3'),(4,'C2','C4')]:
            want=(self.d+self.alt)/2+k*(self.d-self.alt)/2
            torch.testing.assert_close(self.go(m),want)
            torch.testing.assert_close(self.go(n).norm(),self.d.norm())
            torch.testing.assert_close(self.go(n),want*(self.d.norm()/want.norm()))
        self.alt=self.d.clone()
        self.assertTrue(torch.equal(self.go('C2'),self.d))
    def test_flip(self):
        raw=np.random.default_rng(42).normal(size=(2,4,8,2,4,56))
        a=maps(raw,'left');b=maps(raw[:,[0,2,1,3]],'right')
        for k in ('cf','pos','shift'):
            np.testing.assert_array_equal(a[k+'A'],b[k+'B'])
        self.assertTrue(np.all(a['posA'][...,0]==0) and np.all(a['posA'][...,-1]==1))
        np.testing.assert_array_equal(a['shiftA'],np.roll(a['cfA'],28,axis=-1))
    def test_contract_bounds(self):
        for s in (.012,.18):
            w=torch.rand_like(self.d)
            updated=self.d/(1+2*s*w**2)
            a,b=contraction(dict(dt=-s,post=float((w*updated).norm()),delta=float(updated.norm())),2)
            r=float(updated.norm()/self.d.norm())
            self.assertLessEqual(a-1.e-6,r)
            self.assertLessEqual(r,b+1.e-6)
    def test_response(self):
        for a,b,c,d in np.random.default_rng(99).normal(size=(100,4)):
            v=matrix(dict(G_A=a,G_B=b),dict(G_A=c,G_B=d))
            self.assertAlmostEqual(v['WorstBinding'],min(a-b,d-c))
            self.assertAlmostEqual(v['K']+v['U'],a-b)
            self.assertAlmostEqual(v['K']-v['U'],d-c)
    def test_rank(self):
        data=[dict(mode=k,both=0,joint=0,both_margin=0,clipped_worst=0,Gmin=0) for k in D['arms']]
        data[1]['both']=5
        data[2]['joint']=4
        data[3]['both']=1
        data[6]['both']=5
        self.assertEqual(select(data),['B0','B3','C1'])
        data[8]['Gmin']=.02
        self.assertEqual(select(data),['B0','B3','C2'])
if __name__=='__main__':unittest.main(verbosity=2)
