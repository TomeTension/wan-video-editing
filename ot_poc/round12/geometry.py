"""Per-latent-frame controls for the BM -> H intervention. No scoring or target masks."""
import torch
AXES=(1,3,4)
def inner(x,y):
    return (x*y).sum(dim=AXES,keepdim=True)
def norm(x):
    return torch.sqrt(inner(x,x))
def metrics(**values):
    a=torch.stack(list(values.values())).reshape(len(values),-1)
    if not torch.isfinite(a).all():raise ValueError('invalid per-frame diagnostics')
    return {k:v for k,v in zip(values,a.cpu().tolist())}
def project(d,c,M):
    # Least squares on the complement. Each latent frame is fit separately.
    x=((1-M)*d).double()
    y=((1-M)*c).double()
    xx=inner(x,x)
    alpha=torch.where(xx>1e-24,inner(x,y)/xx.clamp_min(1e-24),torch.zeros_like(xx))
    e2=inner(y-alpha*x,y-alpha*x)/inner(y,y).clamp_min(1e-24)
    return alpha.float(),metrics(alpha=alpha,residual_sq=e2)
def control(a,d,c,M):
    b=(M*d).double()
    y=(c+M*(d-c)).double()
    nb,ny=norm(b),norm(y)
    bad=(nb<=1e-10)|(ny<=1e-10)
    def proj(x):
        return b*(inner(x,b)/inner(b,b).clamp_min(1e-24))
    def sine(x,r):
        return norm(x-r*(inner(x,r)/inner(r,r).clamp_min(1e-24)))/norm(x).clamp_min(1e-12)
    if a=='A':
        u=b*ny/nb.clamp_min(1e-12);target=ny
    elif a=='D':
        u=y*nb/ny.clamp_min(1e-12);target=nb
    elif a=='X':
        # Displace the mask only. Preserve y's projection on the BM vector.
        z=((1-torch.roll(M,shifts=M.shape[-1]//2,dims=-1))*c).double()
        p=proj(y);r=z-proj(z)
        bad=bad|(norm(r)<=1e-10)
        u=p+norm(y-p)*r/norm(r).clamp_min(1e-12)
        target=ny
    else:raise ValueError(a)
    out=torch.where(bad,b if a=='D' else y,u).float()
    x=out.double()
    def valid(t):return torch.where(bad,torch.zeros_like(t),t)
    err=valid(abs(norm(x)-target)/target.clamp_min(1e-12))
    if a=='X':
        angle=valid(abs(inner(x-y,b))/(nb*ny).clamp_min(1e-24))
    else:angle=valid(sine(x,b if a=='A' else y))
    if not (err.max()<1e-5 and angle.max()<1e-5):raise ValueError('control geometry mismatch')
    return out,metrics(norm_error=err,angle_error=angle,fallback=bad.double(),
        move_from_H=norm(x-y)/ny.clamp_min(1e-12),move_from_BM=norm(x-b)/nb.clamp_min(1e-12),
        ratio=ny/nb.clamp_min(1e-12),cosine=inner(y,b)/(nb*ny).clamp_min(1e-24))

def probe_step(a,i,k):
    return (a=='P1' and i==k) or (a=='P3' and i-k in (0,5,10))
def needs(a,i,k):
    if a in ('A','D','X','H'):return True,True
    if a.startswith('RU'):return False,True
    if a.startswith('F') or a in ('BM','BU','P3','P1'):return True,probe_step(a,i,k)
    raise ValueError(a)
def direction(a,d,c,M,i,k,alpha):
    details={}
    if a in ('A','D','X'):
        u,details=control(a,d,c,M)
    elif a in ('P1','P3','H'):
        if a=='H' or probe_step(a,i,k):
            u=c+M*(d-c)
            alpha,details=project(d,c,M)
        else:
            if alpha is None:raise ValueError("No estimate")
            u=(M+alpha*(1-M))*d
    elif a.startswith('F'):
        u=(M+(int(a[1:])/100)*(1-M))*d
    elif a=='BU':u=d
    elif a=='BM':u=M*d
    elif a.startswith('RU'):u=c
    else:raise ValueError(a)
    return u,alpha,details
def mult(a):return int(a[2:])/100 if a.startswith('RU') and len(a)>2 else 1.
def standalone(a,k):
    if k is None:return 60
    # At k, d is always computed to establish the event.
    return 3*(k+1)+int(needs(a,k,k)[1])+sum(2+sum(needs(a,i,k)) for i in range(k+1,20))
