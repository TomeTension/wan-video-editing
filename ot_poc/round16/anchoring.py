"""R16. Inference only, with original R11 prompts and without annotations."""
from pathlib import Path
import sys, argparse
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'round15'))
from source_path import *
PLAN=read(ROOT/'design.json')
OUT=ROOT/'results'
SIMPLE=('Direct','Residual','ResidualM')
EXTRA=('E0','EulerBU','Plain0','Plain','Dual')

def stamp16():
    return sha((base_version()+sha((ROOT/'design.json').read_bytes())+sha(Path(__file__).read_bytes())).encode())

def base_guide(w,n):
    return w if n is None else n+CFG*(w-n)

def anchor_step(delta,ws,we,drive,step,weight=1.,ns=None,ne=None,gain=ETA):
    assert step<0 and (ns is None)==(ne is None)
    feedback=base_guide(we,ne)-base_guide(ws,ns)
    return delta+step*(feedback+gain*(weight*drive))

def direct(b):
    state=b.start()
    for i in range(20):
        red,neg=[b.velocity(state,i,c) for c in (2,1)]
        state=b.advance(state,i,base_guide(red,neg))
    return state[1]

def euler_noise(m,edit,cfg):
    x=m.x0.clone()
    for i,s in enumerate(m.sigmas[:-1]):
        w=m.v(x,i,3)
        n=m.v(x,i,1) if cfg else None
        v=base_guide(w,n)
        if edit:
            v=v+ETA*(m.v(x,i,2)-w)
        x=x+(m.sigmas[i+1]-s)*v
    return x

def anchored(m,z,weight,dual,shared):
    delta=torch.zeros_like(z)
    trace=[]
    for i,s in enumerate(m.sigmas[:-1]):
        xs=path_state(m,z,i)
        xe=xs+delta
        dt=m.sigmas[i+1]-s
        if ('source',i) not in shared:
            shared['source',i]=m.v(xs,i,3)
        ws=shared['source',i]
        if i==0 and 'first' in shared:
            we,red=shared['first']
        else:
            we=m.v(xe,i,3)
            red=m.v(xe,i,2)
            if i==0:
                check(torch.equal(we,ws),'shared initial state')
                shared['first']=(we,red)
        if dual:
            ns,ne=m.v(xs,i,1),m.v(xe,i,1)
        else:
            ns=ne=None
        d=red-we
        drive=weight*d
        feedback=base_guide(we,ne)-base_guide(ws,ns)
        delta=anchor_step(delta,ws,we,d,dt,weight,ns,ne)
        check(torch.isfinite(delta).all().item(),'nonfinite delta')
        norm=lambda x:float(torch.linalg.vector_norm(x))
        trace.append(dict(i=i,sigma=s,dt=dt,delta=norm(delta),linf=float(delta.abs().max()),
                          feedback=norm(feedback),d=norm(d),drive=norm(drive)))
    return z+delta,trace

def zero_audit(m,z,shared,dest,base,stamp):
    name=dest/'zero.json'
    if name.exists():
        rec=read(name)
        check(rec['stamp']==stamp and rec['exact'] and rec['latent']==base['latent'],'zero rerun')
        return
    t=start_clock()
    n0=m.count
    delta=torch.zeros_like(z)
    for i,s in enumerate(m.sigmas[:-1]):
        xs=path_state(m,z,i)
        if ('source',i) not in shared:
            shared['source',i]=m.v(xs,i,3)
        ws=shared['source',i]
        we=m.v(xs+delta,i,3)
        delta=anchor_step(delta,ws,we,torch.ones_like(we),m.sigmas[i+1]-s,gain=0.)
        check(torch.count_nonzero(delta).item()==0,'eta=0')
    check(torch.equal(z+delta,z),'same decoder input')
    rgb=m.decode(z+delta)
    check(hash_arr(rgb)==read(OUT/base['scene']/'VAE.json')['rgb'],'same decoder output')
    write(name,dict(**base,stamp=stamp,exact=True,nfe=m.count-n0,steps=20,seconds=start_clock()-t,
                    rgb=hash_arr(rgb),peak_mib=torch.cuda.max_memory_allocated()/2**20,finished=now()))

def legacy(scene,seed):
    old=ELEVEN/'results'/f'{scene}_{seed}'
    pack=read(next(old.glob('batch_*.json')))
    check(sha((old/'cache.npz').read_bytes())==pack['cache'],'R11 archive')
    with np.load(old/'cache.npz') as f:
        g=f['mask']
    check(hash_arr(g)==pack['weights'] and g.min()>=0 and g.max()<=1,'archived mask')
    return expand(torch.from_numpy(g).cuda()).reshape(1,1,5,32,56),pack['weights']
# Counts are unshared budgets. Main trial reuses only exact source predictions and step 0.
BUDGET={'VAE':0,'Direct':40,'Residual':60,'ResidualM':66,'E0':40,'EulerBU':60,'Plain0':20,'Plain':40,'Dual':100}

def sample(m,b,s,k,arms,stamp):
    top=OUT/s
    folder=OUT/f'{s}_{k}'
    for f in [top,folder]:f.mkdir(exist_ok=True,parents=True)
    jobs=[a for a in arms if not done(folder,a,stamp)]
    want_zero=s==PLAN['sources'][0] and k==42 and 'Residual' in arms
    need_vae=not done(top,'VAE',stamp)
    if not jobs and not need_vae and not (want_zero and not (folder/'zero.json').exists()):return
    t=start_clock()
    z,base=source(m,s,k)
    original=read(ELEVEN/'results'/folder.name/'BU.json')
    check([hash_arr(x) for x in m.text[1:]]==original['text'][:3],'prompt integrity')
    if k==42:
        prior=read(BASE/'results'/'main'/(s+'.json'))
        check(prior['latent']==base['latent'] and prior['states']==[hash_arr(path_state(m,z,i)) for i in prior['steps']],'R15 paths')
    weight,wh=legacy(s,k)
    record=dict(**base,text=original['text'][:3],stamp=stamp)
    write(folder/f'prep_{time.time_ns()}.json',dict(**record,nfe=0,seconds=start_clock()-t,
          peak_mib=torch.cuda.max_memory_allocated()/2**20,finished=now()))
    if need_vae:
        t=start_clock()
        persist(top,'VAE',m.decode(z),dict(**record,arm='VAE',nfe=0,standalone=0),t)
    check(read(top/'VAE.json')['latent']==base['latent'],'fixed VAE across seeds')
    shared={}
    for a in jobs:
        t=start_clock()
        before=m.count
        trace=[]
        if a=='Direct':
            end=direct(b)
            expected=40
        elif a in ('Residual','ResidualM','Dual'):
            expected=(20 if ('source',0) not in shared else 0)+(38 if 'first' in shared else 40)+40*(a=='Dual')
            end,trace=anchored(m,z,weight if a=='ResidualM' else 1.,a=='Dual',shared)
        else:
            end=euler_noise(m,a in ('EulerBU','Plain'),a in ('EulerBU','E0'))
            expected=BUDGET[a]
        check(torch.isfinite(end).all().item() and m.count-before==expected,'output/budget')
        rgb=m.decode(end)
        rec=dict(**record,arm=a,nfe=m.count-before,standalone=BUDGET[a],
                 final_latent=hash_arr(end),gate=wh if a=='ResidualM' else None,trace=trace)
        persist(folder,a,rgb,rec,t)
        if a=='Residual' and want_zero:
            zero_audit(m,z,shared,folder,base,stamp)
    if want_zero:zero_audit(m,z,shared,folder,base,stamp)

@torch.inference_mode()
def main(parts):
    stamp=stamp16()
    t=time.perf_counter()
    m,b=init(OUT/'init')
    check((CFG,ETA)==(5.,2.8125) and len(m.sigmas)==21 and m.sigmas[-1]==0.,'sampler')
    print(now(),'setup',round(time.perf_counter()-t,2),stamp,flush=True)
    for part in parts:
        for k in (PLAN['seeds'] if part=='main' else [PLAN['params']['seed_control']]):
            for s in PLAN['sources']:
                sample(m,b,s,k,SIMPLE if part=='main' else EXTRA,stamp)
    print(now(),'R16 NFE',m.count,'wall',round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('parts',choices=['main','controls'],nargs='+')
    main(parser.parse_args().parts)
