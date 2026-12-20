"""CPU checks, independent of model setup. Include real cached event vectors."""
import unittest
from pathlib import Path
import numpy as np
from geometry import *

class Geometry(unittest.TestCase):
    def test_matched_vectors(self):
        gen=torch.Generator().manual_seed(82)
        for _ in range(4):
            x=torch.randn(1,16,5,16,28,generator=gen)
            c=torch.randn(x.shape,generator=gen)
            m=torch.rand(1,5,16,28,generator=gen)
            self.check_case(x,c,m)
    def check_case(self,d,c,m):
        b=(m*d).double()
        h=(c+m*(d-c)).double()
        length=lambda x:torch.linalg.vector_norm(x.transpose(1,2).flatten(2),dim=-1)
        def cosine(x,y):
            return (x*y).transpose(1,2).flatten(2).sum(2)/(length(x)*length(y))
        for name in ('A','D','X'):
            u,logs=control(name,d,c,m)
            u=u.double()
            torch.testing.assert_close(length(u),length(b if name=='D' else h),rtol=1.e-6,atol=1.e-8)
            if name=='X':torch.testing.assert_close(cosine(u,b),cosine(h,b),rtol=1.e-6,atol=1.e-7)
            else:
                co=cosine(u,b if name=='A' else h)
                torch.testing.assert_close(co,torch.ones_like(co),rtol=1e-9,atol=1e-9)
        alpha,note=project(d,c,m)
        x,y=((1-m)*d).double(),((1-m)*c).double()
        error=length(y-alpha*x)
        for eps in [-.1,.1]:
            assert (error<=length(y-(alpha+eps)*x)+1e-8).all()
        assert all(-1e-8<=t<=1+1e-8 for t in note['residual_sq'])
    def test_real_prefix(self):
        p=Path(__file__).resolve().parents[1]/'round10/results/car-turn_43/cache.npz'
        with np.load(p) as data:
            m=torch.from_numpy(data['mask']).repeat_interleave(2,-2).repeat_interleave(2,-1)
            k=max(int(n[1:]) for n in data.files if n.startswith('d'))
            self.check_case(torch.from_numpy(data[f'd{k}']),torch.from_numpy(data['c']),m)
    def test_small(self):
        d=torch.ones(1,1,2,2,2);c=d;z=torch.zeros_like(d)
        for a in ('A','D','X'):
            x,log=control(a,d,c,z)
            self.assertTrue(torch.isfinite(x).all())
            self.assertEqual(sum(log['fallback']),2)
    def test_costs(self):
        for k in (2,5,13,19):
            for a,n in {'H':80-k,'X':80-k,'D':80-k,'A':80-k,'BM':60,'F25':60,
                'P1':61,'P3':61+int(k<=14)+int(k<=9),'RU125':61}.items():
                self.assertEqual(standalone(a,k),n)
    def test_probes(self):
        m=torch.full((1,5,1,1),.25)
        d=torch.ones(1,3,5,1,1)
        for a in ['P1','P3']:
            alpha=None
            for i in range(3,20):
                update=i==3 or a=='P3' and i in (8,13)
                val=i*.03125
                if update:saved=val
                self.assertEqual(needs(a,i,3),(True,update))
                u,alpha,_=direction(a,d,d*val if update else None,m,i,3,alpha)
                torch.testing.assert_close(u,d*(.25+.75*saved))
if __name__=='__main__':unittest.main()
