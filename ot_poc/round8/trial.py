"""R8 frozen shared-prefix rollouts. No evaluation inputs or metrics."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
POC=HERE.parent
SIX,SEVEN=POC/"round6",POC/"round7"
VAL=SIX/"validation"
PREV=SEVEN/"results"
DEST=HERE/"results"
sys.path[:0]=list(map(str,(SEVEN,SIX,POC,POC.parent)))
from branches import STEPS,CFG,ETA,arr,hash_arr,sha,check,read,write,save_array
from generate import plain_embedding,WanBackend
import validate as v6
import run as r6
import engine,experiment
PLAN=read(HERE/"plan.json")
SCENES=PLAN["sources"]
SRC_KEY=sha((HERE/"plan.json").read_bytes())
def provenance():
    old=[SEVEN/"generate.py",SEVEN/"branches.py",SIX/"run.py",SIX/"validate.py",Path(experiment.__file__),Path(engine.__file__),Path(r6.ad.__file__)]
    return sha("".join(sha(p.read_bytes()) for p in old).encode())
def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")
def time_check(until,margin=0):
    if until and time.time()+margin>=datetime.fromisoformat(until).timestamp():
        raise SystemExit("Deadline guard at "+now())
def init(place):
    place.mkdir(exist_ok=True,parents=True)
    m=r6.Wan(place)
    red,_=plain_embedding(SimpleNamespace(red_text=SEVEN/"text/red.npy",red_key=None),m,torch,None)
    b=WanBackend(m,r6,red)
    old=read(PREV/'wan_setup/setup.json')
    for key in ('model','precision','seed','cfg','sigmas','timesteps','noise_sha256','prompts','mask'):
        check(old[key]==read(place/'setup.json')[key],"setup "+key)
    return m,b

def prefix(m,b,s):
    """Read only R7 prediction hits. Reconstruct all scheduler history through k-1."""
    p=PREV/s
    identity=read(p/'identity.json')
    trace=read(VAL/s/'arms/trace.json')
    check(identity['version']==provenance() and identity['r6_trace']==sha((VAL/s/'arms/trace.json').read_bytes()),'base changed')
    check(sha((SIX/'protocol.json').read_bytes())==identity['protocol'] and not read(SIX/'protocol.json')['astd'],'protocol')
    check(identity['text']==[hash_arr(m.text[i]) for i in (1,2,3)] and identity['red_key']==hash_arr(b.red),'embeddings')
    x=np.load(VAL/s/'src.npy',allow_pickle=False)
    v6.control(m,x)
    check(hash_arr(x)==identity["source"] and hash_arr(m.control.float())==identity["control"] and hash_arr(m.x0)==identity["noise"],"input")
    check(identity['device']==torch.cuda.get_device_name() and identity['torch']==str(torch.__version__),'device')
    def cached(st,i,c):
        key=[identity['base_key'],i,c,hash_arr(st[1])]
        if c==4: key.append(identity['red_key'])
        path=p/'prefix'/(sha(json.dumps(key).encode())+'.npz')
        with np.load(path,allow_pickle=False) as z:
            y=z['v']
            check(y.shape==tuple(st[1].shape) and y.dtype==np.float32 and hash_arr(y)==str(z["hash"].item()),'cache')
        return b.restore(y,st[1])
    k=trace['event']
    st=b.start()
    for j in range(k+1):
        w,n,r=[cached(st,j,c) for c in (3,1,2)]
        v=n+CFG*(w-n)
        d=r-w
        check(abs(b.support(d)-trace['support'][j])<1e-6,'support')
        if j==0: first=d
        if j==1:
            M,_=b.gate(first,d)
            check(hash_arr(M)==identity['weights'],'mask')
        if j<k: st=b.advance(st,j,v+ETA*d)
    check(hash_arr(st[1])==read(p/'late_red.json')['branch_input'],'fork state')
    return st,k,M,v,d,cached(st,k,4)-w

def gram(c,d,M):
    # Exact same-state computation in float64, applied to the FP32 prediction.
    # Each [1,C,F,H,W] frame is a separate vector.
    a=(M*c).double()
    h=(d-c).double()
    g=M.double()*h
    dim=(1,3,4)
    dot=lambda x,y:(x*y).sum(dim=dim,keepdim=True)
    norm=lambda x:dot(x,x).sqrt()
    den=dot(a,a)
    proj=lambda x:a*dot(a,x)/den.clamp_min(1e-30)
    z=proj(g)
    src=h-proj(h)
    small=(norm(a)<1e-10)|(norm(src)<=1e-9*norm(h).clamp_min(1.))|(norm(g-z)<=1e-9*norm(g).clamp_min(1.))
    u=torch.where(small,g,z+src*norm(g-z)/norm(src).clamp_min(1e-30))
    out=(a+u).float()
    tgt=M*d
    out=torch.where(small,tgt,out)
    actual=out.double()-a
    def dist(x,y):
        return (norm(x)-norm(y)).abs()/norm(y).clamp_min(1.e-8)
    ang=abs(dot(a,actual)-dot(a,g))/(norm(a)*norm(g)).clamp_min(1e-8)
    vals=torch.stack([dist(actual,g),ang,dist(out.double(),tgt.double()),norm(actual-g)/norm(g).clamp_min(1e-8),small.double()]).reshape(5,-1).cpu().numpy()
    check(np.isfinite(vals).all() and vals[0:3].max()<3e-5,'Gram check')
    return out,dict(h_error=vals[0].tolist(),cross_error=vals[1].tolist(),total_error=vals[2].tolist(),
                    relative_displacement=vals[3].tolist(),fallback=vals[4].astype(int).tolist())

def expand(M):
    return M.repeat_interleave(2,dim=-2).repeat_interleave(2,dim=-1)
def work(phase,s):
    if phase=='refine':
        z=read(HERE/'refine.json')
        check(z['plan']==SRC_KEY,'refine mismatch')
        return [(k,q) for k in PLAN['primary'] for q in z['new'][s][k]]
    todo=[(a,q) for q in PLAN['multipliers'] if q!=1 for a in PLAN['primary']]
    if s in SCENES[:4]:todo+=[('BG',q) for q in PLAN['multipliers']]
    if s==SCENES[0]:todo.insert(0,('verify',1))
    return todo

def label(a,q):
    return f'{a}_{int(round(10000*q)):05d}'

def run_one(m,b,s,pack,arm,q,phase,until):
    base,k,M,v0,d0,c0=pack
    live='RM' if arm=='verify' else arm
    plain=live.startswith('R')
    ctrl=live=='BG'
    weight=expand(M)
    root=DEST/s
    root.mkdir(exist_ok=True)
    tag=label(arm,q)
    info=root/(tag+'.json')
    path=root/(tag+'.npy')
    maps=root/(tag+'.npz')
    stamp=sha(Path(__file__).read_bytes())
    common=dict(scene=s,arm=arm,multiplier=q,k=k,plan=SRC_KEY,phase=phase,code=stamp,
        base_key=read(PREV/s/'identity.json')['base_key'],branch_input=hash_arr(base[1]))
    if info.exists():
        prev=read(info)
        check(all(prev[x]==y for x,y in common.items()),'version mismatch')
        check(hash_arr(np.load(path))==prev['rgb'] and sha(maps.read_bytes())==prev['maps'],'changed result')
        return
    time_check(until,80)
    t=time.perf_counter()
    start=m.count
    st=b.copy_state(base)
    stats=[]
    energy=[]
    for i in range(k,STEPS):
        time_check(until)
        if i==k:
            v,d,c=v0,d0,c0
        else:
            w,n=(b.velocity(st,i,cond) for cond in (3,1))
            v=n+CFG*(w-n)
            d=b.velocity(st,i,2)-w if not plain else None
            c=b.velocity(st,i,4)-w if ctrl or plain else None
        raw=c if plain else d
        meta={}
        if ctrl: u,meta=gram(c,d,weight)
        elif live.endswith("M"): u=raw*weight
        else: u=raw
        inj=(ETA*q)*u
        energy.append(torch.stack([raw.square().sum(1)[0],inj.square().sum(1)[0]]).cpu().numpy())
        st=b.advance(st,i,v+inj)
        if meta: stats.append(dict(i=i,**meta))
    nfe=m.count-start
    check(nfe==(19-k)*(4 if ctrl else 3),'NFE')
    check(torch.isfinite(st[1]).all(),'nonfinite end')
    y=m.decode(st[1])
    if arm=='verify':
        check(np.array_equal(y,np.load(PREV/s/'late_red_mask.npy')),'RM replay')
    save_array(path,y)
    with maps.with_suffix('.tmp').open('wb') as f:
        np.savez(f,energy=np.stack(energy))
    os.replace(maps.with_suffix('.tmp'),maps)
    torch.cuda.synchronize()
    rec=dict(**common,rgb=hash_arr(y),maps=sha(maps.read_bytes()),nfe=nfe,
        standalone=60+(20-k if ctrl else int(plain)),gram=stats,seconds=time.perf_counter()-t,
        finished=now(),peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(info,rec)
    print(now(),s,tag,nfe,round(rec['seconds'],1),flush=True)

@torch.inference_mode()
def main(args):
    time_check(args.until,130)
    dest=DEST/'init'
    m,b=init(dest)
    for s in SCENES:
        jobs=work(args.phase,s)
        if not jobs:continue
        pack=prefix(m,b,s)
        print(now(),s,"R7 prefix OK",pack[1],len(jobs),"branches",flush=True)
        for arm,q in jobs:run_one(m,b,s,pack,arm,q,args.phase,args.until)
    print("Finished",args.phase,m.count,now())

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--until")
    cli.add_argument("--phase",choices=["grid","refine"],default="grid")
    main(cli.parse_args())
