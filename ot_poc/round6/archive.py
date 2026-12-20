"""R6, §6.1. All measurements read saved arrays, without loading the model."""
import argparse
import json
import hashlib
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
POC=HERE.parent
sys.path[:0]=[str(POC),str(POC.parent)]
from measure import evaluation_mask, reduce_mask, load, save_csv, read_csv
BASE=POC/"round2/data/A/T2.npy"
WHITE=POC/"run/white_prompt.npy"
SOURCE=POC/"input/car.npy"
A3=POC/"round4/data/A3.npy"
R4=POC/"round4/data"
R3=POC/"joint"


def write(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def dot(x,y):
    return float(np.sum(x.astype(float)*y.astype(float)))


def norm(x):
    return dot(x,x)**.5


def unit(x):
    return x/norm(x)


def groups():
    calls=load(R3/"calls.json")["calls"]
    assert [r["n"] for r in calls]==list(range(72))
    return [[r for r in calls if r["step"]==i] for i in range(20)]


def identify(bank,rows):
    # The main state is identified by the quality-negative prediction.
    assert [c["condition"] for c in rows[-2:]]==[1,2]
    x=bank['x'+str(rows[-2]['n'])]
    np.testing.assert_array_equal(x,bank['x'+str(rows[-1]['n'])])
    iw,=[c["n"] for c in rows if c["condition"]==3 and np.array_equal(x,bank['x'+str(c['n'])])]
    return x,bank['v'+str(iw)],bank['v'+str(rows[-1]['n'])]


def cross_precision(out):
    meta=load(R4/"ab.json")
    doc=load(R3/"adaptive.json")
    assert sha(R3/"calls.npz")==meta["source_trace_sha256"]
    assert sha(R4/"states.npz")==meta["states_sha256"]
    assert sha(R4/"fp32.npz")==load(R4/"precision_run.json")["fp32_sha256"]
    assert sha(BASE)==meta["baseline_sha256"] and sha(A3)==meta["runs"]["A3"]["sha256"]
    assert meta["sigma_next"]==doc["input"]["sigmas"][5]
    ref=read_csv(R4/"precision.csv")
    w,b,delta,sig=[np.float32(meta[k]) for k in ("w","b","radius","sigma_next")]
    stash={}
    with np.load(R3/"calls.npz") as old,np.load(R4/"states.npz") as st,np.load(R4/"fp32.npz") as fp:
        row=groups()[5]
        assert [r["condition"] for r in row]==[3,3,2,3,3,1,2]
        for key,j in zip("0FQC",(0,1,3,4)):
            for field,prefix in [("x","y"),("v","v")]:
                np.testing.assert_array_equal(st[prefix+key],old[field+str(row[j]["n"])])
        a=unit(st["a"].astype(float))
        g=unit(st["g"].astype(float))
        basis=np.linalg.qr(np.stack([a.ravel(),g.ravel()],axis=1),mode="reduced")[0]
        for n,c in enumerate(["C0","C1","C2"]):
            clean=[]
            for k in "0FQC":
                v=st["v"+k] if c=="C0" else fp[c+"_"+k]
                f=st["y"+k]-sig*v
                assert f.dtype==np.float32
                clean.append(f)
            f0,ff,fq,fc=clean
            r=ff-f0
            p=(w-np.float32(1))*r+b*((fq-ff)/delta)
            m=fc-ff
            assert p.dtype==m.dtype==r.dtype==np.float32
            assert abs(norm(p-m)/norm(r)-float(ref[n]["fit"]))<1e-6
            stash[c]=(r,p,m)
    rows=[]
    for source,(rs,p,ms) in stash.items():
        for target,(r,_,m) in stash.items():
            err=p-m
            proj=basis.T@err.ravel().astype(float)
            inside=float(np.linalg.norm(proj))
            den=norm(m)
            s=norm(rs)/norm(r)
            coarse=max(0.,1-(1+norm(p-ms)/norm(ms))*norm(ms)/den)
            rows.append(dict(predictor=source,truth=target,r_source=norm(rs),r_target=norm(r),
                r_ratio=s,p_norm=norm(p),m_norm=den,fit_error=norm(err)/norm(r),move_error=norm(err)/den,
                cosine=dot(p,m)/(norm(p)*den),p_over_m=norm(p)/den,triangle_bound=coarse,
                norm_bound=abs(1-norm(p)/den),true_move_cos=dot(ms,m)/norm(ms)/den,
                anchor_error_over_r=abs(dot(a,err)/dot(a,r)),guard_error_over_r=abs(dot(g,err)/dot(g,r)),
                inside_over_r=inside/norm(r),outside_over_r=(norm(err)**2-inside**2)**.5/norm(r),
                outside_energy_frac=1-(inside/norm(err))**2))
    save_csv(out/"cross_precision.csv",rows)
    return next(r for r in rows if (r["predictor"],r["truth"])==("C2","C0"))


def chroma(rgb):
    # Integer numerator keeps exactly neutral coordinates at zero when counting sign flips.
    x=rgb.astype(np.int16)
    return (2*x[...,0]-x[...,1]-x[...,2])/510.


def residuals(out,mask):
    y,z,s,w=[np.load(p) for p in (BASE,A3,SOURCE,WHITE)]
    c0,c1,cs,cw=map(chroma,(y,z,s,w))
    outside=~mask
    e=(c1-c0)[outside]
    rows=[]
    maps={}
    for label,ref,base in [("source",cs,s),("white",cw,w)]:
        r=(c0-ref)[outside]
        v=(c1-ref)[outside]
        l1=np.mean(abs(v))-np.mean(abs(r))
        l2=np.mean(v*v)-np.mean(r*r)
        cost=np.mean(abs(e))
        cancel=2*np.mean(np.minimum(abs(r),abs(e))*(r*e<0))
        cross=2*np.mean(r*e)
        e2=np.mean(e*e)
        assert abs(l1-cost+cancel)<1e-14 and abs(l2-cross-e2)<1e-14
        rec=dict(reference=label,pixels=len(r),delta_L1=l1,abs_edit=cost,cancellation=cancel,
                 L1_closure=l1-cost+cancel,delta_B2=l2,cross=cross,edit_sq=e2,B2_closure=l2-cross-e2,
                 strict_flip=np.mean(r*v<0),opposing_move=np.mean(r*e<0),
                 increased=np.mean(abs(v)>abs(r)),decreased=np.mean(abs(v)<abs(r)))
        for name,res,video in [("A0",r,y),("A3",v,z)]:
            for q,score in zip(("median","p90","p99"),np.quantile(abs(res),(.5,.9,.99))):
                rec[f"{name}_{q}"]=score
            rec[f"{name}_L1"]=np.mean(abs(res))
            rec[f"{name}_B2"]=np.mean(res**2)
            rec[f"{name}_abs_variance"]=np.var(abs(res))
            err=(video.astype(float)-base)[outside]/255.
            rec[f"{name}_rgb_mae"]=np.mean(abs(err))
            for k,axis in [("gray",[1,1,1]),("red",[2,-1,-1]),("green_blue",[0,1,-1])]:
                rec[f"{name}_{k}_sq"]=np.mean((err@unit(np.array(axis,dtype=float)))**2)
        rows.append(rec)
        for name,d in [("L1",abs(c1-ref)-abs(c0-ref)),("B2",(c1-ref)**2-(c0-ref)**2)]:
            maps[label+"_"+name]=np.where(outside,d,0.).sum(axis=0)/np.maximum(outside.sum(axis=0),1)
    np.savez_compressed(out/"spatial.npz",**maps,ever_bg=outside.any(axis=0))
    save_csv(out/"residuals.csv",rows)
    lhs=rows[0]["delta_B2"]-rows[1]["delta_B2"]
    rhs=2*np.mean((cw-cs)[outside]*e)
    assert abs(lhs-rhs)<1e-14
    return dict(B2_source_minus_white=lhs,reference_cross=rhs,closure=lhs-rhs)


def energy(x,fg):
    p=np.sum(x[0].astype(float)**2,axis=0)
    bg=float(p[~fg].sum())
    total=float(p.sum())
    rho=float(fg.mean())
    ler=bg/total if total else None
    return dict(total=total,background=bg,foreground=total-bg,ler=ler,rho=rho,
                bg_over_fg_density=(bg/(1-rho))/((total-bg)/rho) if total>bg else None)


def trajectory(out,mask):
    doc=load(R3/"adaptive.json")
    fg=reduce_mask(mask)
    ref=read_csv(R3/"trajectory.csv")
    rows=[]
    with np.load(R3/"calls.npz") as bank:
        for i,group in enumerate(groups()):
            _,white,red=identify(bank,group)
            d=(red-white).astype(float)
            block=doc["settings"]["block"]
            _,c,t,h,w=d.shape
            z=np.sqrt(np.mean(d.reshape(c,t,h//block,block,w//block,block)**2,axis=(0,3,5)))
            coverage=float(1/(1+(z.std()/z.mean())**2))
            row=energy(d,fg)
            assert abs(row["ler"]-float(ref[i]["raw_ler"]))<1e-8
            assert abs(coverage-doc["steps"][i]["support"])<1e-5
            rows.append(dict(step=i,coverage=coverage,sigma=doc["input"]["sigmas"][i],**row))
    save_csv(out/"direction_energy.csv",rows)
    threshold=.6*(rows[0]["coverage"]+rows[1]["coverage"])
    first=next((r["step"] for r in rows[2:] if r["coverage"]>threshold),None)
    return dict(latent_cells=int(fg.size),inside=int(fg.sum()),rho=float(fg.mean()),pixel_fraction=float(mask.mean()),
                threshold=threshold,first_event=first)


def main(out):
    out.mkdir(exist_ok=True,parents=True)
    mask=evaluation_mask()
    info=dict(cross=cross_precision(out),reference=residuals(out,mask),trajectory=trajectory(out,mask),nfe=0)
    write(out/"audit.json",info)
    print(json.dumps(info,indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,default=HERE/"data")
    main(cli.parse_args().out)
