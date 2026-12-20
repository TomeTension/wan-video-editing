"""CPU tests for source-path update, sign, scale and state sharing."""
import torch
from types import SimpleNamespace
from anchoring import anchor_step, anchored, euler_noise, ETA
class Toy:
    sigmas=[1.,.75,.5,.25,0.]
    def __init__(self):
        self.count=0
        self.x0=torch.ones(1,2,3)
    def v(self,x,i,c):
        self.count+=1
        return torch.full_like(x,{1:2.,3:1.,2:3.}[c])

def run():
    m=Toy()
    z=torch.arange(6.).reshape(m.x0.shape)
    shared={}
    r,h=anchored(m,z,1.,False,shared)
    torch.testing.assert_close(r,z-ETA*2)
    assert m.count==12
    M=torch.tensor([0.,.25,1.])
    rm,_=anchored(m,z,M,False,shared)
    torch.testing.assert_close(rm,z-ETA*M*2)
    assert m.count==18
    rd,_=anchored(m,z,1.,True,{})
    torch.testing.assert_close(rd,r)
    assert m.count==38
    torch.testing.assert_close(euler_noise(m,True,False),m.x0-1.-2*ETA)
    torch.testing.assert_close(euler_noise(m,True,True),m.x0+3.-2*ETA)
    assert anchor_step(0.,1.,1.,2.,-.5,gain=0.)==0.
    assert anchor_step(1.,2.,3.,4.,-.5,.5,4.,5.,2.)==-1.5
    print('OK Euler sign, zero drive, shared state, soft mask, guided and plain feedback')
if __name__=='__main__':run()
