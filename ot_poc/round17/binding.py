"""Factored R17 operations. Inference accepts only RGB, captions and archived unlabelled velocities."""
from pathlib import Path
import json, numpy as np
import torch
ROOT=Path(__file__).resolve().parent
D=json.loads((ROOT/'design.json').read_text(encoding='utf-8-sig'))
MODES=tuple(D['arms'])
def build(raw,side):
    # raw[time,condition,channel,latent time,row,col]
    v00,v10,v01,v11=np.moveaxis(raw.astype(np.float64),1,0)
    p=v11-v00
    q=v10-v01
    e1=np.square(p).sum(axis=(0,1))
    def assignment(other):
        power=e1+np.square(other).sum(axis=(0,1))
        agreement=2*(p*other).sum(axis=(0,1))/(power+1.e-12)
        trust=power/np.maximum(1.e-30,power+np.median(power))
        return trust*np.clip(agreement/.5,0.,1.)
    a,b=assignment(q),assignment(-q)
    zero=assignment(np.zeros_like(q))
    # Matched histogram, sorted according to common energy. Does not use q for ranks.
    ordered=np.sort(a.ravel())
    rank=np.argsort(e1.ravel(),kind='stable')
    energy=np.empty_like(ordered)
    energy[rank]=ordered
    # Preserve the mean in a pure horizontal ramp. Side is taken from the text only.
    ramp=ordered.reshape(a.shape[-1],-1).mean(axis=1)
    if side=='left':ramp=ramp[::-1]
    else:assert side=='right'
    ramp=np.broadcast_to(ramp,a.shape).copy()
    shift=np.roll(a,int(D['offset']),axis=-1)
    assert np.array_equal(np.sort(shift.ravel()),ordered)
    assert abs(a.mean()-ramp.mean())<1e-10 and (zero==0).all()
    return {'M':a,'swap':b,'shift':shift,'position':ramp,'p_only':energy.reshape(a.shape),
            'zero':zero,'off':np.ones_like(a)}

def spec(arm):
    assert arm in MODES
    key={'A':'off','Swap':'swap','Shift':'shift','Position':'position','Ponly':'p_only',
         'Q0':'zero','TextA':'off','TextB':'off'}.get(arm,'M')
    cap=None if arm in ('A','B','D','TextA','TextB') else D['alt_cap'] if arm=='Cap2' else D['cap']
    lam=0. if arm in ('A','B','C','TextA','TextB') else D['lambda']
    cue=1 if arm in ('TextA','Instance') else 2 if arm=='TextB' else 3
    return key,cap,lam,cue

def step(delta,feedback,d,mask,dt,cap,lam):
    assert dt<0
    gated=mask*d
    den=torch.sum(gated.double()**2)
    ref=torch.sum((d.double()**2)*mask)
    ratio=float(torch.sqrt(ref/(den+1e-12)))
    a=1. if cap is None else min(cap,ratio)
    raw=delta+dt*(feedback+D['eta']*a*gated)
    new=raw/(1.+lam*abs(dt)*(1.-mask).square())
    norm=lambda x:float(torch.linalg.vector_norm(x.double()))
    pre=norm((1.-mask)*raw)
    post=norm((1.-mask)*new)
    assert post<=pre+1e-6 and torch.isfinite(new).all().item()
    return new,dict(dt=dt,a=a,ratio=ratio,drive=norm(d),injected=norm(a*gated),
                    feedback=norm(feedback),delta=norm(new),pre=pre,post=post)
