"""Secondary test of the closest original-source early-only match, without retuning."""
import argparse
import time
import numpy as np
from run import (HERE,read,digest,torch,Wan,cache_clip,log,CFG,STEPS)
from validate import ROOT,RULE,control,sha

ETA=2.8375
CUT=4


@torch.inference_mode()
def main(names):
    m=Wan(HERE/"data")
    for name in names:
        folder=ROOT/name
        out=folder/"arms"
        if (out/"transfer.json").exists(): raise FileExistsError(out)
        trace=read(out/"trace.json")
        raw=np.load(folder/"src.npy")
        control(m,raw)
        assert trace["source"]==sha(raw.tobytes()) and trace["noise"]==digest(m.x0)
        assert trace["control"]==digest(m.control.float())
        torch.cuda.synchronize()
        start,count=time.perf_counter(),m.count
        m.sch.set_timesteps(STEPS,device="cuda")
        x=m.x0.clone()
        for i in range(STEPS):
            w,n=m.v(x,i,3),m.v(x,i,1)
            v=n+CFG*(w-n)
            if i<CUT: v=v+ETA*(m.v(x,i,2)-w)
            x=m.sch.step(v,m.sch.timesteps[i],x,return_dict=False)[0]
        rgb=m.decode(x)
        torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        assert m.count-count==44
        cache_clip(out,"transfer",rgb)
        log(out/"transfer.json",dict(eta=ETA,first_off=CUT,seed=42,cfg=CFG,astd=False,rgb=sha(rgb.tobytes()),
            source=trace["source"],noise=trace["noise"],control=trace["control"],new_calls=m.count-count,
            standalone=44,alias=None,seconds=seconds))
        print(name,ETA,round(seconds,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("names",nargs="*")
    args=p.parse_args()
    if any(k not in RULE["inputs"] for k in args.names): p.error("Unknown scene")
    main(args.names or RULE["inputs"])
