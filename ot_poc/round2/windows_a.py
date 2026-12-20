"""Window and intensity controls on the original RGB condition."""
from pathlib import Path
import time
import numpy as np
import torch
from engine import HERE, CFG, STEPS, SEED, cache_clip
from experiment import log
from measure import load, evaluation_mask, measure

# Same scheduler indices as experiment.py. Both boundaries inclusive.
GRID = {
    "A0": ("neutral",1.,4,16,"FS"),
    "A1": ("white",1.,4,16,None),
    "A2": ("white",5.,4,16,None),
    "A3": ("white",5.,0,16,None),
    "A4": ("white",5.,4,19,None),
    "A5": ("white",5.,0,19,"red_prompt"),
    "A6": ("white",2.5,0,19,None),
    "A7": ("white",1.25,0,19,None),
    "A8": ("white",3.75,0,19,None),
    "W0": ("white",0.,0,19,"white_prompt"),
    "N0": ("neutral",0.,0,19,"base"),
}


def file_a(folder,key,suffix=".npy"):
    orig = GRID[key][-1]
    return HERE/"run"/(orig+suffix) if orig else folder/"A"/(key+suffix)


def sample(m, eta, start, end):
    m.sch.set_timesteps(STEPS,device="cuda")
    x = m.x0.clone()
    for i,t in enumerate(m.sch.timesteps):
        w = eta if start <= i <= end else 0.
        if w == CFG or w == 0:
            v = m.v(x,i,2 if w==CFG else 3)
            n = m.v(x,i,1)
            out = n + CFG*(v-n)
        else:
            white,n,red = m.v(x,i,3),m.v(x,i,1),m.v(x,i,2)
            out = n + CFG*(white-n) + w*(red-white)
        x = m.sch.step(out,t,x,return_dict=False)[0]
    return m.decode(x)


def run(m, folder):
    path = folder/"A"
    path.mkdir(exist_ok=True)
    log(path/"grid.json",GRID)
    source = np.load(HERE/"input/car.npy")
    mask = evaluation_mask()
    for key,(base,eta,a,b,orig) in GRID.items():
        if not orig and not file_a(folder,key,".json").exists():
            print("Begin", key, base, eta, a, b, flush=True)
            torch.cuda.synchronize()
            start,nfe = time.perf_counter(),m.count
            rgb = sample(m,eta,a,b)
            torch.cuda.synchronize()
            secs = time.perf_counter()-start
            cache_clip(path,key,rgb)
            log(path/(key+".json"),dict(key=key,base=base,eta=eta,first=a,last=b,seed=SEED,
                active=list(range(a,b+1)),nfe=m.count-nfe,seconds=secs,astd=False,
                peak_mib=round(torch.cuda.max_memory_allocated()/2**20)))
        rgb = np.load(file_a(folder,key))
        metric,_ = measure(source,rgb,mask)
        rec = load(file_a(folder,key,".json"))
        print(key, "gain",round(metric["red_gain"],6),"psnr",round(metric["bg_psnr"],3),
              "nfe",rec["nfe"],"sec",round(rec["seconds"],2),"reused",orig,flush=True)
