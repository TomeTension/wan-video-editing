"""Small, deterministic CPU model for testing branching, mask use, and budgets."""
import unittest,copy
from fresh import fork,white,run_suffix,standalone,torch,ETA,CFG

class Backend:
    def __init__(self,cut=4,valid=True):
        self.count=0
        self.signal=iter([.25,.375]+[.375]*(cut-2)+[.4]*20)
        self.valid=valid
    def start(self):return [],torch.zeros(1,2,1,2,4)
    def copy_state(self,x):return copy.deepcopy(x)
    def velocity(self,st,i,t):
        self.count+=1
        assert i==len(st[0])
        return torch.full_like(st[1],{1:0.,3:1.,2:6.,4:3.}[t])
    def support(self,x):return next(self.signal)
    def advance(self,st,i,v):
        st[0].append(i)
        return st[0],st[1]+v
    def gate(self,a,b):return torch.tensor([[[[[1.,0.]]]]]),1. if self.valid else None
    def decode(self,y):return y

class Cases(unittest.TestCase):
    def test_threshold(self):
        for k in [2,4,19]:
            b=Backend(k)
            p,s,t,o,x,fb=fork(b,None)
            self.assertEqual(p[1],k)
            self.assertEqual(len(p[0][0]),k)
            self.assertEqual(t,.375)
            self.assertEqual(b.count,3*(k+1)+1)
            self.assertEqual(set(x),{f'{name}{i}' for i in range(k+1) for name in ['v','d']}|{'c'})
            self.assertIsNone(fb)
    def test_masks(self):
        for k in [2,5,19]:
            b=Backend(k)
            p=fork(b,None)[0]
            for a,value in zip(['BU','BM','RU','RM','H','C','stop'],[5,0,2,0,2,3,0]):
                y,n,steps=run_suffix(b,b,p,p[2],None,a,1.,None)
                self.assertEqual(len(p[0][0]),k)
                self.assertEqual(float(y[0,0,0,0,3]),20*CFG+ETA*(5*k+value*(20-k)))
                self.assertEqual(float(y[0,0,0,0,0]),20*CFG+ETA*(5*k+(0 if a=='stop' else 2 if a.startswith('R') else 5)*(20-k)))
                self.assertEqual(n+(3*(k+1)+int(a in ('C','H','RU','RM'))),standalone(a,k))
    def test_fallback(self):
        for b in [Backend(22),Backend(2,False)]:
            p,*_,fb=fork(b,None)
            self.assertIsNone(p[1])
            self.assertTrue((fb==20*(CFG+5*ETA)).all())
            self.assertEqual(b.count,60)
    def test_white(self):
        b=Backend()
        self.assertTrue((white(b,None)==(CFG*20)).all())
        self.assertEqual(b.count,40)
if __name__=='__main__':unittest.main()
