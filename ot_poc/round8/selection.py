"""Only foreground measurements enter the tuple selector. W0 quality is an eligibility check upstream."""
from dataclasses import dataclass
from itertools import product
from math import isfinite

@dataclass(frozen=True,slots=True)
class Point:
    arm:str
    q:float
    R:float
    G:float
    def success(self):
        return isfinite(self.G) and isfinite(self.R) and self.G>=.05 and self.R>0

def match_pair(a,b,tol=.05):
    return a.success() and b.success() and abs(a.G/b.G-1)<=tol+1e-12

def select(arms,bank,anchor,tol=.05):
    if not anchor.success():return (),0
    candidates=[[r for r in bank if r.arm==a and r.success() and abs(r.G/anchor.G-1)<=tol+1e-12] for a in arms]
    def key(group):
        gaps=[abs(z.G/anchor.G-1) for z in group]
        return max(gaps),sum(x*x for x in gaps),sum((z.q-1)**2 for z in group),tuple(z.q for z in group)
    good=[t for t in product(*candidates) if max(z.G for z in t)<=min(z.G for z in t)*(1+tol+1.e-12)]
    return min(good,key=key,default=()),len(good)

def auxiliary(bank,target,bm):
    candidates=[v for v in bank if v.arm=='BG' and v.success() and abs(v.G/target.G-1)<=.05+1e-12
                and max(v.G,bm.G)<=min(v.G,bm.G)*(1.05+1e-12)]
    return min(candidates,key=lambda v:(abs(v.G/bm.G-1),abs(v.q-1),v.q),default=None)

def refine(arm,bank,target):
    z=sorted([r for r in bank if r.arm==arm],key=lambda r:r.q)
    nearest=min(z,key=lambda r:(abs(r.G-target.G),abs(r.q-1),r.q))
    grid={(a.q+b.q)/2 for a,b in zip(z,z[1:])
          if (a.G-target.G)*(b.G-target.G)<=0 or nearest in (a,b)}
    if target.G<min(x.G for x in z) or target.G>max(x.G for x in z):grid.update([.4,1.9])
    return sorted({round(q,5) for q in grid})
