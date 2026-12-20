"""R18. Stateless inference rules on unlabelled velocities and textual position cues."""
from pathlib import Path
import json
import numpy as np
R=Path(__file__).resolve().parent
D=json.loads((R/'design.json').read_text(encoding='utf-8-sig'))
def components(raw):
    v00,v10,v01,v11=np.moveaxis(raw.astype(np.float64),1,0)
    p,q=v11-v00,v10-v01
    return p,q,v10-v00,v01-v00

def signed(p,q):
    total=(p*p+q*q).sum((0,1))
    return np.clip(2*(p*q).sum((0,1))/(total+D['eps']),-1,1)

def maps(raw,side):
    assert side in ('right','left')
    s=signed(*components(raw)[:2])
    ramp=np.linspace(0.,1.,s.shape[-1])
    if side=='right':ramp=1.-ramp
    pos=np.broadcast_to(ramp,s.shape)
    m={'posA':pos,'posB':1.-pos,'cfA':np.maximum(-s,0.),'cfB':np.maximum(s,0.)}
    for t in 'AB':m['shift'+t]=np.roll(m['cf'+t],D['offset'],axis=-1)
    return {k:a.astype(np.float32) for k,a in m.items()}

def edit(d,alt,mask,mode,request):
    import torch
    assert mode in D['arms'] and request in 'AB'
    norm=lambda x:float(torch.linalg.vector_norm(x.double()))
    report=dict(cost_before=None,cost_after=None,max_frame_error=None,identity_error=None,
                scale=None,common=None,switch=None,fallback=0)
    if mode=='B0':u=d
    elif mode=='B1':u=mask['H']*d
    elif mode[0]=='C':
        k=2 if mode in ('C1','C3') else 4
        exchange=(d-alt)*.5
        v=d+(k-1)*exchange
        scale=1.
        if mode in ('C3','C4'):
            size=norm(v)
            if size<=D['eps']:
                v=d
                report['fallback']=1
            else:scale=norm(d)/size
        u=scale*v
        report.update(scale=scale,common=norm((d+alt)*.5),switch=norm(exchange))
    else:
        h=mask['H'].double()
        b=mask[('pos' if mode in ('B2','B4') else 'shift' if mode=='B6' else 'cf')+request].double()
        gamma=D['gamma']
        if mode in ('B2','B3'):u=(1.-gamma*h*b).float()*d
        else:
            e=d.double().square().sum(1,keepdim=True)
            pool=lambda x:x.sum((-2,-1),keepdim=True)
            den=pool(h*e)
            valid=den>D['eps']
            mean=pool(h*e*b)/den.clamp_min(D['eps'])
            bias=(b-mean)*valid
            u=(1.-gamma*h*bias).sqrt().float()*d
            out=u.double().square().sum(1,keepdim=True)
            change=pool(b*(out-e))
            expected=-gamma*pool(h*e*bias.square())
            total=pool(e).clamp_min(D['eps'])
            report.update(cost_before=float((e*b).sum()),cost_after=float((out*b).sum()),
                max_frame_error=float((pool(out-e).abs()/total).max()),
                identity_error=float(((change-expected).abs()/total).max()),
                fallback=int((~valid).sum()))
            assert report['max_frame_error']<1.e-6 and report['identity_error']<1.e-6
            assert float((change/total).max())<1.e-6
    report.update(drive=norm(d),injected=norm(u))
    if mode in ('C3','C4'):
        assert abs(norm(u)-norm(d))<max(1.,norm(d))*1.e-6
    return u,report
