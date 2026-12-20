"""Fixed-state 2x2 wording control. Old red/white tensors are R3 predictions."""
import argparse
import time
import numpy as np
from archive import (HERE,R3,R4,load,write,save_csv,groups,identify,evaluation_mask,reduce_mask,energy,
                     norm,dot,sha)

OUT=HERE/"data"
STEPS=[0,3,4,5,11]


def run():
    from engine import PROMPTS,load as model,torch
    dest=OUT/"prompts.npz"
    if dest.exists(): raise FileExistsError(dest)
    ps=[PROMPTS[3].replace("white","bright white"),PROMPTS[1],PROMPTS[2].replace("bright red","red"),PROMPTS[3]]
    with torch.inference_mode():
        pipe,emb=model(ps)
        pipe.scheduler.set_timesteps(20,device="cuda")
        saved={}
        with np.load(R4/"states.npz") as st:
            np.testing.assert_array_equal(emb[3].float().cpu().numpy(),st["text"])
            ctrl,scale=[torch.from_numpy(st[k]).cuda().bfloat16() for k in ("control","scale")]
        assert pipe.scheduler.timesteps.tolist()==load(R3/"adaptive.json")["input"]["timesteps"]
        with np.load(R3/"calls.npz") as bank:
            start=time.perf_counter()
            for i in STEPS:
                x,_,_=identify(bank,groups()[i])
                for n,c in (("red",2),("bright_white",0)):
                    y=pipe.transformer(hidden_states=torch.from_numpy(x).cuda().bfloat16(),
                        timestep=pipe.scheduler.timesteps[i].expand(1),encoder_hidden_states=emb[c],
                        control_hidden_states=ctrl,control_hidden_states_scale=scale,return_dict=False)[0]
                    saved[n+str(i)]=y.float().cpu().numpy()
        seconds=time.perf_counter()-start
        np.savez_compressed(dest,**saved)
        write(OUT/"prompts.json",dict(steps=STEPS,prompts=ps,white_embedding_exact=True,nfe=len(saved),
            seconds=seconds,sha256=sha(dest),trace_sha256=sha(R3/"calls.npz")))


def report():
    fg=reduce_mask(evaluation_mask())
    rows=[]
    def outer(d): return d[0,:,~fg].astype(float)
    with np.load(R3/"calls.npz") as bank,np.load(OUT/"prompts.npz") as new:
        for i in STEPS:
            _,w,br=identify(bank,groups()[i])
            r,bw=new["red"+str(i)],new["bright_white"+str(i)]
            d,dc,db,dw,dcb=br-w,r-w,br-r,bw-w,br-bw
            cos=dot(dc,db)/norm(dc)/norm(db)
            rec=dict(step=i,cosine=cos,angle=np.degrees(np.arccos(cos)),
                     relative_bright=norm(db)/norm(d),brightness_interaction_norm=norm(db-dw))
            for name,v in (("old",d),("color",dc),("bright_red",db),("bright_white",dw),("color_bright",dcb)):
                obj=energy(v,fg)
                rec.update({name+"_norm":norm(v),name+"_outside":obj["background"],name+"_ler":obj["ler"]})
            rec["cross"]=2*dot(outer(dc),outer(db))
            rec["closure"]=rec["old_outside"]-rec["color_outside"]-rec["bright_red_outside"]-rec["cross"]
            assert abs(rec["closure"])<1e-6
            rows.append(rec)
            print(i,*(round(rec[k],5) for k in ("relative_bright","angle","old_outside","color_outside",
                                                  "bright_red_outside","cross")))
    save_csv(OUT/"prompts.csv",rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--new",action="store_true")
    if cli.parse_args().new: run()
    report()
