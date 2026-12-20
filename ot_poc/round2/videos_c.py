"""Compare five methods on matched white-to-red interpolation, without ASTD."""
import hashlib
import time
import numpy as np
import torch
from engine import HERE, STEPS, CFG, cache_clip
from experiment import FD, antithetic, correction, drift_score, jvp, log, match, noise, norm, cos
from measure import evaluation_mask, load, measure, red
from windows_a import GRID, file_a, sample

POSITIONS=tuple(range(0,STEPS,3))
TAU=.03
ARMS={"FS":(0.,0.,0.),"Random":(TAU,0.,0.),"Jacobian":(0.,0.,TAU),
      "RandomJ":(TAU,0.,TAU),"FullOT":(TAU,TAU,TAU)}
# Paired replicates separating neighborhood randomness and the initial latent.
PAIRS=((42,42000),(42,43000),(43,42000))


def choose(m,folder):
    dst=folder/"C"/"selection.json"
    if dst.exists():
        return load(dst)
    # This calibration uses only the A / FS outputs. No mask enters the sampling loop.
    mask=evaluation_mask()
    def response(y):
        return red(y.astype(np.float64)/255)[mask].mean()
    white=response(np.load(file_a(folder,"W0")))
    full=response(np.load(file_a(folder,"A5")))
    assert full>white
    def q(x):
        return float((response(x)-white)/(full-white))
    tried=[dict(key=key,eta=GRID[key][1],fraction=q(np.load(file_a(folder,key))))
           for key in ("A6","A7","A8")]
    # Prefer eta=2.5 if intermediate. For this scene the endpoints bracket the target.
    lo,hi=2.5,3.75
    for j in range(5):
        if any(.25 <= r["fraction"] <= .75 for r in tried):
            break
        mid=(lo+hi)/2
        label="T"+str(j+1)
        cache=folder/"A"
        if (cache/(label+".json")).exists():
            assert load(cache/(label+".json"))["eta"]==mid
            y=np.load(cache/(label+".npy"))
        else:
            torch.cuda.synchronize()
            start,nfe=time.perf_counter(),m.count
            y=sample(m,mid,0,STEPS-1)
            torch.cuda.synchronize()
            sec=time.perf_counter()-start
            cache_clip(cache,label,y)
            log(cache/(label+".json"),dict(key=label,base="white",eta=mid,first=0,last=19,seed=42,
                  active=list(range(STEPS)),nfe=m.count-nfe,seconds=sec,astd=False,
                  peak_mib=round(torch.cuda.max_memory_allocated()/2**20)))
        fraction=q(y)
        tried.append(dict(key=label,eta=mid,fraction=fraction))
        print("C calibration",label,"eta",mid,"observed fraction",round(fraction,5),flush=True)
        if fraction < .5:
            lo=mid
        else:
            hi=mid
    best=next((r for r in tried if .25<=r["fraction"]<=.75),
              min(tried,key=lambda r:abs(r["fraction"]-.5)))
    chosen=dict(**best,accepted=.25<=best["fraction"]<=.75,tried=tried,criterion=[.25,.75],
                source="only full-window white-base FS at seed 42",astd=False)
    log(dst,chosen)
    return chosen


def direction(m,x,i,white,ref,params,offset):
    tn,td,tj=params
    s=m.sigmas[i]
    d=ref
    if tn:
        drift=td*s*s*drift_score(x,white,s) if td else 0.
        z=(2*tn*s*s)**.5*noise(x,offset+i)
        d=antithetic(lambda a:m.contrast(a,i),x,drift,z)
    if tj:
        jv=jvp(lambda a:m.v(a,i,3),x,d,norm(x)*FD)
        d=correction(d,jv,s,tj)
    return match(d,ref)


def key_for(seed,offset,name):
    return f"{seed}_{offset if ARMS[name][0] else 0}_{name}"


def initial(m,seed):
    if seed==42:
        return m.x0.clone()
    return m.pipe.prepare_latents(1,16,256,448,17,torch.float32,"cuda",
                                   torch.Generator("cpu").manual_seed(seed),None)


def video(m,x,eta,params,offset):
    m.sch.set_timesteps(STEPS,device="cuda")
    stats=[]
    for i,t in enumerate(m.sch.timesteps):
        white,n,red_v=m.v(x,i,3),m.v(x,i,1),m.v(x,i,2)
        ref=red_v-white
        d=direction(m,x,i,white,ref,params,offset) if i in POSITIONS else ref
        stats.append(dict(i=i,ratio=float(norm(d)/norm(ref)),cos=cos(d,ref)))
        out=n+CFG*(white-n)+eta*d
        x=m.sch.step(out,t,x,return_dict=False)[0]
    return m.decode(x),stats


def run(m,folder):
    path=folder/"C"
    path.mkdir(exist_ok=True)
    choice=choose(m,folder)
    print("C selected",choice,flush=True)
    eta=choice["eta"]
    cfg=dict(positions=POSITIONS,eta=eta,alpha=eta/CFG,astd=False,arms=ARMS,pairs=PAIRS,
             base="white",steps=STEPS,fd=FD,active=list(range(STEPS)))
    if (path/"design.json").exists():
        import json
        assert load(path/"design.json")==json.loads(json.dumps(cfg))
    log(path/"design.json",cfg)
    src=np.load(HERE/"input/car.npy")
    mask=evaluation_mask()
    for seed,offset in PAIRS:
        x=initial(m,seed)
        digest=hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()
        for method,params in ARMS.items():
            label=key_for(seed,offset,method)
            if (path/(label+".json")).exists():
                continue
            meta=dict(method=method,seed=seed,offset=offset if params[0] else 0,noise_sha256=digest,
                      eta=eta,astd=False,params=params,positions=POSITIONS)
            if seed==42 and method=="FS":
                key=choice["key"]
                rec=load(folder/"A"/(key+".json"))
                y=np.load(folder/"A"/(key+".npy"))
                meta.update(seconds=rec["seconds"],nfe=rec["nfe"],peak_mib=rec["peak_mib"],
                            reused=key,active=rec["active"])
            else:
                torch.cuda.synchronize()
                start,nfe=time.perf_counter(),m.count
                y,stats=video(m,x.clone(),eta,params,offset)
                torch.cuda.synchronize()
                meta.update(seconds=time.perf_counter()-start,nfe=m.count-nfe,injection=stats,
                            peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
            cache_clip(path,label,y)
            log(path/(label+".json"),meta)
            result,_=measure(src,y,mask)
            print("C",label,"gain psnr leak flicker",*(round(result[f],6) for f in
                  ("red_gain","bg_psnr","color_leak","flicker")),"sec",round(meta["seconds"],1),flush=True)
