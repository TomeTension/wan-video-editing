"""Wan R6 time windows, reversed intervention and optional spatial controls.
No target mask, reference score or evaluation code enters the sampler.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
POC=HERE.parent
sys.path[:0]=[str(POC.parent),str(POC)]
from experiment import Wan,STEPS,CFG,cache_clip,log
import wan_adaptive as ad
import torch

T2=2.8125
WINDOWS={"early":(T2,0.),"late":(0.,T2),"through4":(T2,0.),"strong":(5.,0.),
         "half":(T2,T2/2),"before3":(T2,0.),"through5":(T2,0.)}
REVERSE={"reverse":-1.,"minusHalf":-.5,"plusHalf":.5}
SPATIAL=("mask","scalar","shift")
CUTS={"through4":5,"through5":6,"before3":3}
BLOCK=2


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(x):
    return hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()


def gate(d0,d1):
    p0,p1=(ad.group_power(x,BLOCK) for x in (d0,d1))
    if min(float(p0.sum()),float(p1.sum()))<ad.TINY:
        return torch.ones_like(p0),None
    score=((p0/p0.sum())*(p1/p1.sum())).sqrt()
    return (score*score.numel()).clamp(max=1.),float(score.sum())


def weighted(d,M,kind):
    if ad.norm(d)<ad.TINY:
        return d,1.
    def apply(mask):
        return d*mask.repeat_interleave(BLOCK,dim=-2).repeat_interleave(BLOCK,dim=-1)
    aligned=apply(M)
    ratio=ad.norm(aligned)/ad.norm(d)
    if kind=="mask":
        return aligned,ratio
    if kind=="scalar":
        return d*ratio,ratio
    if kind=="shift":
        displaced=apply(torch.roll(M,shifts=M.shape[-1]//2,dims=-1))
        if ad.norm(displaced)<ad.TINY:
            return d*ratio,ratio
        return displaced*(ad.norm(aligned)/ad.norm(displaced)),ratio
    raise ValueError(kind)


def prepare(m,out):
    """Recover exact R3/R4 scheduler history at step 4, verify all four saved previews."""
    joint=POC/"joint"
    doc=read(joint/"adaptive.json")
    trace=read(joint/"calls.json")
    r4=POC/"round4/data"
    assert ad.fingerprint(m)==doc["input"]
    assert not trace["astd"] and doc["accepted"]==0 and CFG==5 and STEPS==20
    assert read(r4/"ab.json")["eta"]==doc["settings"]["eta"]==T2
    m.sch.set_timesteps(STEPS,device="cuda")
    x=m.x0.clone()
    states=[]
    with np.load(joint/"calls.npz") as z:
        for i in range(5):
            rows=[r for r in trace["calls"] if r["step"]==i]
            assert [r["condition"] for r in rows]==[3,1,2]
            for row in rows:
                np.testing.assert_array_equal(x.cpu().numpy(),z[f"x{row['n']}"])
            states.append(digest(x))
            vw,vn,vr=[torch.from_numpy(z["v"+str(row["n"])]).cuda() for row in rows]
            d=vr-vw
            if i==0: u0=ad.unit(d)
            if i==1: early=ad.unit(u0+ad.unit(d))
            v0=vn+CFG*(vw-vn)
            vf=v0+T2*d
            if i<4:
                x=m.sch.step(vf,m.sch.timesteps[i],x,return_dict=False)[0]
    u=ad.unit(d)
    q=ad.orthogonal(u,early)
    mag=T2*ad.norm(d)
    rec=doc["steps"][4]
    w,b=rec["proposal_w"],rec["proposal_b"]
    assert (w,b)==tuple(read(r4/"ab.json")[k] for k in ("w","b"))
    def split(lam):
        # Perform the exact same multiply/add ordering as R4.
        v=v0+mag*((1+lam*(w-1))*u+lam*b*q)
        return v
    vel={"0":v0,"F":vf,"Q":vf+mag*doc["settings"]["radius"]*q,"C":split(1.)}
    with np.load(r4/"states.npz") as st:
        for name,v in vel.items():
            tmp=copy.deepcopy(m.sch)
            y=tmp.step(v,tmp.timesteps[4],x.clone(),return_dict=False)[0]
            np.testing.assert_array_equal(y.cpu().numpy(),st["y"+name])
        np.testing.assert_array_equal(m.control.float().cpu().numpy(),st["control"])
        np.testing.assert_array_equal(m.text[3].float().cpu().numpy(),st["text"])
    hist=[digest(v) if v is not None else None for v in m.sch.model_outputs]
    log(out/"prefix.json",dict(inputs=states,matched_inputs=15,previews=list(vel),history=hist,step=4,
        w=w,b=b,as_control_and_text_in_R4=True,astd=False,eta=T2,seed=42))
    return copy.deepcopy(m.sch),x,split,w,b,states


def sample(m,key,context,out,custom=None):
    prefix,x4,split,w,b,states=context
    details=[]
    event=None
    meta=dict(arm=key,seed=42,cfg=CFG,astd=False,base="white",total_steps=STEPS)
    start,count=time.perf_counter(),m.count
    if key in REVERSE:
        lam=REVERSE[key]
        wc,bc=1+lam*(w-1),lam*b
        meta.update(lam=lam,step4_w=wc,step4_b=bc,scale=math.hypot(wc,bc),
                    angle=math.degrees(math.atan2(bc,wc)),reused_prefix=True)
        m.sch=copy.deepcopy(prefix)
        x=m.sch.step(split(lam),m.sch.timesteps[4],x4.clone(),return_dict=False)[0]
        initial=5
        cut=4
        e,l=T2,T2
        meta.update(after_step4=digest(x))
    else:
        m.sch.set_timesteps(STEPS,device="cuda")
        x=m.x0.clone()
        initial=0
        cut=CUTS.get(key,4)
        e,l=custom if custom is not None else WINDOWS.get(key,(T2,T2))
    meta.update(early_eta=e,late_eta=l,first_late=cut)
    for i in range(initial,STEPS):
        if initial==0 and e==T2 and i<=min(cut,4):
            assert digest(x)==states[i],(key,i,"different from R3")
        eta=e if i<cut else l
        row=dict(step=i,eta=eta)
        if eta in (0.,CFG):
            v=m.v(x,i,3 if eta==0 else 2)
            vn=m.v(x,i,1)
            pred=vn+CFG*(v-vn)
            row["calls"]=2
        else:
            white,n,red=[m.v(x,i,c) for c in (3,1,2)]
            d=red-white
            row["calls"]=3
            if key in SPATIAL:
                coverage=ad.support(d,BLOCK)
                row["coverage"]=coverage
                if i==0:
                    d0=d.clone()
                if i==1:
                    M,overlap=gate(d0,d)
                    threshold=.6*(coverage+details[0]["coverage"])
                    meta.update(threshold=threshold,overlap=overlap,weight_mean=float(M.mean()))
                    np.save(out/(key+"_weights.npy"),M.cpu().numpy(),allow_pickle=False)
                if i>=2 and event is None and coverage>threshold:
                    event=i
                if event is not None:
                    raw=ad.norm(d)
                    d,k=weighted(d,M,key)
                    row.update(kappa=k,norm=raw,applied_norm=ad.norm(d))
                    assert abs(ad.norm(d)-k*raw)<max(1e-7,raw*1e-5)
            pred=n+CFG*(white-n)+eta*d
        details.append(row)
        x=m.sch.step(pred,m.sch.timesteps[i],x,return_dict=False)[0]
    rgb=m.decode(x)
    torch.cuda.synchronize()
    meta.update(seconds=time.perf_counter()-start,nfe=m.count-count,steps=details,event=event,
                peak_mib=torch.cuda.max_memory_allocated()/2**20,decodes=1,final=digest(x))
    assert meta["nfe"]==sum(row["calls"] for row in details)
    cache_clip(out,key,rgb)
    np.save(out/(key+"_final.npy"),x.cpu().numpy(),allow_pickle=False)
    log(out/(key+".json"),meta)
    print(key,meta["nfe"],round(meta["seconds"],2),"s",event,flush=True)


@torch.inference_mode()
def run(folder,keys,custom):
    out=folder/"arms"
    out.mkdir(exist_ok=True,parents=True)
    if len(set(keys))!=len(keys) or any((out/(k+ext)).exists() for k in keys for ext in (".json",".npy")):
        raise ValueError("Select new arm names or a fresh output folder")
    m=Wan(folder)
    context=prepare(m,out)
    print("Exact match R3/R4: 15 inputs, 4 previews, control and text",flush=True)
    for key in keys:
        torch.cuda.synchronize()
        sample(m,key,context,out,custom.get(key))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arms",nargs="*")
    p.add_argument("--out",type=Path,default=HERE/"data")
    p.add_argument("--pair",nargs=2,action="append",type=float,default=[],metavar=("EARLY","LATE"))
    a=p.parse_args()
    if any(k not in (*WINDOWS,*REVERSE,*SPATIAL) for k in a.arms): p.error("Unknown arm")
    extra={f"e{e:g}_l{l:g}":(e,l) for e,l in a.pair}
    if not a.arms and not extra: p.error("Choose at least one arm")
    run(a.out,a.arms+list(extra),extra)
