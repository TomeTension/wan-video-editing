"""Shared solver for controlled interventions. No evaluation masks or scoring code."""
from pathlib import Path
import sys, time, json, os
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
POC=HERE.parent
R8=POC/"round8"
sys.path.insert(0,str(R8))
from trial import (VAL,PREV,STEPS,CFG,ETA,sha,read,write,check,save_array,hash_arr,now,
                   time_check,init,prefix,expand,v6,engine,r6,experiment)

def version():
    return sha((HERE/'rollout.py').read_bytes()+(R8/'trial.py').read_bytes())

def identical_noise(m,seed):
    m.x0=m.pipe.prepare_latents(1,16,engine.H,engine.W,engine.FRAMES,torch.float32,"cuda",
                                torch.Generator("cpu").manual_seed(seed),None)

def take_red_cache(s,st,i,cond,b):
    p=PREV/s
    identity=read(p/'identity.json')
    key=[identity['base_key'],i,cond,hash_arr(st[1])]
    if cond==4:key.append(identity['red_key'])
    f=p/'prefix'/(sha(json.dumps(key).encode())+'.npz')
    if not f.exists():return None
    with np.load(f,allow_pickle=False) as a:
        x=a['v']
        check(x.dtype==np.float32 and tuple(x.shape)==tuple(st[1].shape) and hash_arr(x)==str(a['hash'].item()),'cache')
        return b.restore(x,st[1])

def fork_history(m,b,k,hist,cache_scene=None):
    """Known split, return an independent history incl. velocities at the intervention step."""
    st=b.start()
    gate=None
    coverage=[]
    def pred(j,c):
        x=take_red_cache(cache_scene,st,j,c,b) if cache_scene else None
        return x if x is not None else b.velocity(st,j,c)
    for j in range(k+1):
        w,n=pred(j,3),pred(j,1)
        v=n+CFG*(w-n)
        d=pred(j,2)-w if hist=='B' or j==k else None
        c=pred(j,4)-w if hist=='R' or j==k else None
        direction={'B':d,'R':c,'W':None}[hist]
        if direction is not None:
            coverage.append(float(b.support(direction)))
            if j==0: first=direction
            if j==1:
                gate,overlap=b.gate(first,direction)
                check(overlap is not None,'zero early response')
        if j<k:
            st=b.advance(st,j,v if hist=='W' else v+ETA*direction)
    return (b.copy_state(st),k,gate,v,d,c),coverage

def norm(x):
    return float(torch.linalg.vector_norm(x))
def mix(arm,d,c,wb,wr):
    if arm=='BU':return d
    if arm=='BM':return wb*d
    if arm=='RU':return c
    if arm=='RM':return wb*c
    if arm=='BX':return wr*d
    if arm=='RX':return wr*c
    if arm=='C':return wb*c+(d-c)
    if arm=='H':return c+wb*(d-c)
    if arm in ('Bhalf','Rhalf','Bneg','Rneg'):
        gamma=.5 if arm.endswith("half") else -.5
        return (wb+gamma*(1-wb))*(d if arm[0]=='B' else c)
    raise ValueError(arm)

def run_suffix(m,b,pack,MB,MR,arm,q,until,custom=None,needs=None):
    st0,k,_,v0,d0,c0=pack
    st=b.copy_state(st0)
    wb=expand(MB)
    wr=None if MR is None else expand(MR)
    if needs is None:
        need_d=arm.startswith('B') or arm in ('C','H')
        need_c=arm.startswith('R') or arm in ('C','H')
    else:need_d,need_c=needs
    n0=m.count
    stats=[]
    for i in range(k,STEPS):
        time_check(until)
        if i==k:
            v,d,c=v0,d0,c0
        else:
            w,n=[b.velocity(st,i,t) for t in (3,1)]
            v=n+CFG*(w-n)
            d=b.velocity(st,i,2)-w if need_d else None
            c=b.velocity(st,i,4)-w if need_c else None
        if arm=='stop':pred=v
        else:
            if custom is not None:u=custom(arm,d,c,wb,wr,i)
            else:u=mix(arm,d,c,wb,wr)
            pred=v+(ETA*q)*u
            stats.append(dict(i=i,applied=norm(u),ordinary=norm(c) if need_c else None,bright=norm(d) if need_d else None))
        st=b.advance(st,i,pred)
    check(torch.isfinite(st[1]).all().item(),"non-finite latent")
    nfe=m.count-n0
    check(nfe==(19-k)*(2+int(need_c)+int(need_d)),'suffix budget')
    return m.decode(st[1]),nfe,stats

def start_clock():
    torch.cuda.synchronize()
    return time.perf_counter()
def persist(folder,tag,y,record,start):
    torch.cuda.synchronize()
    path=folder/(tag+'.npy')
    save_array(path,y)
    out=dict(**record,rgb=hash_arr(y),seconds=time.perf_counter()-start,
             peak_mib=torch.cuda.max_memory_allocated()/2**20,finished=now())
    write(folder/(tag+'.json'),out)
    print(now(),folder.name,tag,record['nfe'],round(out['seconds'],1),flush=True)
    return out
def done(folder,tag,stamp):
    p=folder/(tag+'.json')
    if not p.exists():return False
    doc=read(p)
    path=PREV/doc['scene']/(doc['alias']+'.npy') if doc.get('alias') else p.with_suffix('.npy')
    check(doc['stamp']==stamp and hash_arr(np.load(path,allow_pickle=False))==doc['rgb'],'mismatch '+str(p))
    return True
def bill_prefix(folder,record,started):
    torch.cuda.synchronize()
    item=dict(**record,seconds=time.perf_counter()-started,finished=now(),peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(folder/f'batch_{time.time_ns()}.json',item)
    print(now(),folder.name,'PREFIX',item['nfe'],round(item['seconds'],1),flush=True)
