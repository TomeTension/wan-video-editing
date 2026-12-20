"""Paired white control and early-step FS localization for the changed initial seed."""
import time
import hashlib
import numpy as np
import torch
from engine import CFG,STEPS,cache_clip
from experiment import log,save_csv
from measure import evaluation_mask,reduce_mask,leakage
from videos_c import initial


def run(m,folder):
    out=folder/"control43"
    out.mkdir(exist_ok=True)
    seed=43
    if (out/"white.json").exists() and (out/"early.csv").exists():
        return
    m.sch.set_timesteps(STEPS,device="cuda")
    x=initial(m,seed)
    x0=x.clone()
    digest=hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()
    start,nfe=time.perf_counter(),m.count
    for i,t in enumerate(m.sch.timesteps):
        v,n=m.v(x,i,3),m.v(x,i,1)
        x=m.sch.step(n+CFG*(v-n),t,x,return_dict=False)[0]
    rgb=m.decode(x)
    cost=time.perf_counter()-start
    cache_clip(out,"white",rgb)
    log(out/"white.json",dict(seed=seed,eta=0.,base="white",noise_sha256=digest,seconds=cost,nfe=m.count-nfe))
    print("White 43",cost,flush=True)
    m.sch.set_timesteps(STEPS,device="cuda")
    x=x0
    start,nfe=time.perf_counter(),m.count
    rows=[]
    for i,t in enumerate(m.sch.timesteps[:5]):
        d=m.contrast(x,i)
        energy=d.norm(dim=1)[0].cpu().numpy()
        np.save(out/f"FS_{i}.npy",energy)
        rows.append(dict(step=i,sigma=m.sigmas[i],ler=leakage(energy,reduce_mask(evaluation_mask()))))
        if i<4:
            v,n=m.v(x,i,0),m.v(x,i,1)
            x=m.sch.step(n+CFG*(v-n),t,x,return_dict=False)[0]
    log(out/"early.json",dict(seed=seed,base="neutral",seconds=time.perf_counter()-start,nfe=m.count-nfe))
    save_csv(out/"early.csv",rows)
    print("Early FS 43",rows,flush=True)
