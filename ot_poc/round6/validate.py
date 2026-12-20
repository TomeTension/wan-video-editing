"""Frozen multi-source validation. Only input RGB is read. Share exact prefixes."""
import argparse
import copy
import hashlib
import time

import numpy as np
from PIL import Image
from run import (HERE,read,digest,gate,weighted,ad,torch,Wan,cache_clip,log,CFG,STEPS,T2,BLOCK)
from engine import H,W,FRAMES,SEED

PROTOCOL=HERE/"protocol.json"
RULE=read(PROTOCOL)
ROOT=HERE/"validation"


def sha(x): return hashlib.sha256(x).hexdigest()


def control(m,src):
    pipe=m.pipe
    video=[Image.fromarray(f) for f in src]
    frames,mask,refs=pipe.preprocess_conditions(video,None,None,1,H,W,FRAMES,torch.float32,"cuda")
    assert mask.min().item()==1 and not refs[0]
    c=pipe.prepare_video_latents(frames,mask,refs,None,"cuda")
    m.control=torch.cat([c,pipe.prepare_masks(mask,refs,None)],dim=1).to(torch.bfloat16)


def sample(m,folder):
    raw=np.load(folder/"src.npy")
    assert raw.shape==(17,256,448,3) and raw.dtype==np.uint8
    dest=folder/"arms"
    dest.mkdir(exist_ok=True)
    if (dest/"trace.json").exists(): raise FileExistsError(dest)
    start=time.perf_counter()
    count=m.count
    control(m,raw)
    trace=dict(protocol=sha(PROTOCOL.read_bytes()),source=sha(raw.tobytes()),control=digest(m.control.float()),
        noise=digest(m.x0),arms={},support=[])
    states={}
    event=None
    threshold=None

    def save(name,y,n,full,alias=None):
        if alias is None: y=m.decode(y)
        cache_clip(dest,name,y)
        trace["arms"][name]=dict(new_calls=n,standalone=full,alias=alias,rgb=sha(y.tobytes()))
        return y

    def step(i,x,v):
        return m.sch.step(v,m.sch.timesteps[i],x,return_dict=False)[0]

    def white(i,x):
        w,n=m.v(x,i,3),m.v(x,i,1)
        return n+CFG*(w-n)

    m.sch.set_timesteps(STEPS,device="cuda")
    x=m.x0.clone()
    for i in range(STEPS):
        x=step(i,x,white(i,x))
    save("W0",x,m.count-count,40)
    before=m.count
    m.sch.set_timesteps(STEPS,device="cuda")
    x=m.x0.clone()
    for i in range(STEPS):
        w,n,r=[m.v(x,i,c) for c in (3,1,2)]
        v=n+CFG*(w-n)
        d=r-w
        coverage=ad.support(d,BLOCK)
        trace["support"].append(coverage)
        if i==0: d0=d.clone()
        if i==1:
            M,overlap=gate(d0,d)
            threshold=RULE["coverage_multiplier"]*sum(trace["support"])/2
            trace.update(threshold=threshold,overlap=overlap,mean_weight=float(M.mean()))
            np.save(dest/"weights.npy",M.cpu().numpy(),allow_pickle=False)
        if i>=RULE["minimum_step"] and event is None and coverage>threshold:
            event=i
        if i in (RULE["first_off_fixed"],event):
            states[i]=(copy.deepcopy(m.sch),x.clone(),v.clone(),d.clone())
        x=step(i,x,v+T2*d)
    base=save("T2",x,m.count-before,60)
    trace.update(event=event,mask_applied=[],fallback=event is None or overlap is None)
    for name,cut in [("fixed",RULE["first_off_fixed"]),("stop",event),("mask",event)]:
        if cut is None or (name=="mask" and overlap is None):
            save(name,base,0,60,"T2")
            continue
        full=60 if name=="mask" else 40+cut+int(name=="stop")
        if name=="stop" and cut==RULE["first_off_fixed"]:
            save(name,fixed,0,full,"fixed")
            continue
        before=m.count
        sch,x0,v0,d0=states[cut]
        x=x0.clone()
        m.sch=copy.deepcopy(sch)
        for i in range(cut,STEPS):
            if i==cut:
                v,d=v0,d0
            elif name=="mask":
                w,n,r=[m.v(x,i,c) for c in (3,1,2)]
                v,d=n+CFG*(w-n),r-w
            else:
                v=white(i,x)
            if name=="mask":
                gated,k=weighted(d,M,"mask")
                trace["mask_applied"].append(dict(step=i,kappa=k))
                v=v+T2*gated
            x=step(i,x,v)
        video=save(name,x,m.count-before,full)
        if name=="fixed": fixed=video
    torch.cuda.synchronize()
    trace.update(seconds=time.perf_counter()-start,total_calls=m.count-count,
                 peak_mib=torch.cuda.max_memory_allocated()/2**20)
    assert trace["total_calls"]==sum(r["new_calls"] for r in trace["arms"].values())
    log(dest/"trace.json",trace)
    print(folder.name,event,overlap,trace["total_calls"],round(trace["seconds"],1),flush=True)


@torch.inference_mode()
def main(keys):
    assert (SEED,CFG,STEPS,T2,BLOCK)==tuple(RULE[k] for k in ("edit_seed","cfg","steps","eta","block"))
    assert not RULE["astd"]
    m=Wan(HERE/"data")
    for name in keys: sample(m,ROOT/name)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("inputs",nargs="*")
    args=p.parse_args()
    if any(k not in RULE["inputs"] for k in args.inputs): p.error("Unknown input")
    main(args.inputs or RULE["inputs"])
