"""Offline component ablations. Evaluation-mask directions are used only in this probe."""
import time
import numpy as np
import torch
from engine import HERE, CFG, STEPS
from experiment import MAIN, PROBE, FD, log, noise, norm, drift_score, antithetic, jvp
from measure import evaluation_mask, reduce_mask

XI = (42000,43000,44000)
ALL = tuple(sorted(set(PROBE) | set(range(4))))
GRID = {
    "B0":(0.,0.,0.), "B1":(.01,0.,0.), "B2":(0.,.01,0.),
    "B3":(0.,0.,.03), "B4":(0.,0.,.10), "B5":(.01,0.,.10), "B6":(.01,.01,.10),
}


def early(m,path):
    # Extend the saved neutral trajectory backwards by replaying its prefix.
    m.sch.set_timesteps(STEPS,device="cuda")
    x = m.x0.clone()
    for i in range(4):
        np.save(path/f"x_{i:02}.npy",x.cpu().numpy())
        v,n = m.v(x,i,0),m.v(x,i,1)
        x = m.sch.step(n+CFG*(v-n),m.sch.timesteps[i],x,return_dict=False)[0]
    saved = m.latent(4)
    return dict(max_abs=float((x-saved).abs().max()),rel_l2=float(norm(x-saved)/norm(saved))
                if not torch.equal(saved,x) else 0.,equal=bool(torch.equal(saved,x)))


def run(m,folder):
    path = folder/"B"
    path.mkdir(exist_ok=True)
    log(path/"design.json",dict(grid=GRID,steps=ALL,primary=MAIN,noise_offsets=XI,
                                fd=FD,mask_used="Only for the diagnostic J_S u"))
    ref = path/"prefix.json"
    if not ref.exists():
        start,nfe=time.perf_counter(),m.count
        info=early(m,path)
        info.update(seconds=time.perf_counter()-start,nfe=m.count-nfe)
        log(ref,info)
        print("B replay:", info,flush=True)
    bg = torch.from_numpy(~reduce_mask(evaluation_mask())).cuda().float()[None,None]
    for i in (*MAIN,0,1,2,3,5,15):
        x = m.latent(i) if i>=4 else torch.from_numpy(np.load(path/f"x_{i:02}.npy")).cuda()
        s = m.sigmas[i]
        if all((path/f"s{i:02}_{seed}.json").exists() for seed in (XI if i in MAIN else XI[:1])):
            continue
        nfe0,t0=m.count,time.perf_counter()
        v = m.v(x,i,0)
        score = drift_score(x,v,s)
        ref = m.contrast(x,i)
        def js(y,ratio=FD):
            jv=jvp(lambda z:m.v(z,i,0),x,y,ratio*norm(x))
            return -(y+(1-s)*jv)/s
        def average(tn,td,xi):
            return antithetic(lambda z:m.contrast(z,i),x,td*s*s*score,
                              (2*tn*s*s)**.5*xi)
        for k,seed in enumerate(XI if i in MAIN else XI[:1]):
            target=path/f"s{i:02}_{seed}"
            if target.with_suffix(".json").exists():
                continue
            xi=noise(x,seed+i)
            bank={}
            if not k:
                bank.update(B0=ref,B2=m.contrast(x+.01*s*s*score,i),JS0=js(ref))
            rnd=average(.01,0,xi)
            c1=average(.01,.01,xi)
            bank.update(B1=rnd,JS1=js(rnd),C01=c1,JS01=js(c1))
            c=average(.03,.03,xi)
            ler=((bg*c)**2).sum()/c.square().sum()
            u=(bg-ler)*c
            bank.update(C03=c,JS03=js(c),JU03=js(u),JS03x2=js(c,2*FD),JU03x2=js(u,2*FD))
            if i in MAIN:
                bank["R03"]=average(.03,0,xi)
                bank["R05"]=average(.05,0,xi)
                c5=average(.05,.05,xi)
                bank.update(C05=c5,JS05=js(c5))
            meta=dict(step=i,sigma=s,offset=seed,seed=seed+i,
                      noise_ratio=float(norm(xi)/norm(x)),
                      score_ratio=float(norm(score)/norm(x)),ler_u=float(ler),
                      nfe=m.count-nfe0,seconds=time.perf_counter()-t0)
            np.savez(target.with_suffix(".npz"),**{name:z[0].cpu().numpy() for name,z in bank.items()})
            log(target.with_suffix(".json"),meta)
            print("B",i,seed,"nfe",meta["nfe"],"sec",round(meta["seconds"],1),flush=True)
            nfe0,t0=m.count,time.perf_counter()
