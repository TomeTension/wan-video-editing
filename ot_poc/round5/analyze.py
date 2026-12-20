"""Reconstruct R5 measurements from saved arrays. No new model calls."""
import argparse
import json
import hashlib
import math
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
POC=HERE.parent
sys.path.insert(0,str(POC))
from measure import load, save_csv, evaluation_mask, measure

METHODS={"old":"Original","ray":"Ray","grid":"Grid"}
TARGETS={"fit_lt":0.10,"move_lt":0.5,"cos_gt":0.9,"metric_range":[.8,1.2]}


def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def weights(r,opt):
    _,c,t,h,w=r.shape
    b=opt["block"]
    eps=max(1e-12,opt["softness"]*np.linalg.norm(r)/np.sqrt(r.size))
    tiles=r.reshape(c,t,h//b,b,w//b,b)
    inv=1/np.sqrt(np.mean(tiles**2,axis=(0,3,5))+eps**2)
    return np.broadcast_to(inv.repeat(b,1).repeat(b,2),r.shape).ravel()


def score(r,truth,guess,W):
    r,d,p=[v.ravel() for v in (r,truth,guess)]
    n=np.linalg.norm
    error=n(d-p)
    cosine=float(p@d/(n(p)*n(d))) if n(p)>0 else None
    ratio=float((p@(W*p))/(d@(W*d)))
    fit,move=float(error/n(r)),float(error/n(d))
    # Post hoc lower bound over scalar multiples of the same direction. No fitting at inference.
    bound=math.sqrt(max(0.,1.-cosine**2)) if cosine is not None else 1.
    checks=[fit<TARGETS["fit_lt"],move<TARGETS["move_lt"],cosine is not None and cosine>TARGETS["cos_gt"],
            TARGETS["metric_range"][0]<=ratio<=TARGETS["metric_range"][1]]
    return dict(fit_error=fit,motion_error=move,motion_cos=cosine,metric_ratio=ratio,
                move_over_base=float(n(d)/n(r)),norm_ratio=float(n(p)/n(d)),
                best_scalar_error_floor=bound,targets_met=sum(checks),meets_all=all(checks))


def clean(y,v,sig):
    return (y-np.float32(sig)*v).astype(np.float64)


def precision_comparison(meta):
    # R4 has all four white states. Compare Original within each path's own response space.
    root=POC/"round4/data"
    m=load(root/"ab.json")
    decision=meta["steps"][4]
    assert (m["w"],m["b"])==(decision["proposal_w"],decision["proposal_b"])
    ret=[]
    with np.load(root/"states.npz") as states,np.load(root/"fp32.npz") as fp:
        for phase in ("C0","C1","C2"):
            z,f,q,c=[clean(states["y"+k],states["v"+k] if phase=="C0" else fp[phase+"_"+k],
                           m["sigma_next"]) for k in "0FQC"]
            r=f-z
            guess=(m["w"]-1)*r+(m["b"]/m["radius"])*(q-f)
            ret.append(dict(phase=phase,method="Original",**score(r,c-f,guess,weights(r,meta["settings"]))))
    return ret


def reconstruct(root):
    joint=POC/"joint"
    doc=load(joint/"adaptive.json")
    cfg=doc["settings"]
    report=load(root/"bf16_report.json")
    input_only=load(root/"input_only.json")
    probes=load(root/"probe_calls.json")
    calls=load(joint/"calls.json")["calls"]
    metrics,comparisons,grams=[],[],[]
    with np.load(joint/"calls.npz") as old,np.load(root/"probe_calls.npz") as new:
        for step,cpu in zip(report["steps"],input_only["steps"],strict=True):
            i=step["step"]
            assert cpu["step"]==i
            s=doc["input"]["sigmas"][i+1]
            idx=[c["n"] for c in calls if c["step"]==i+1]
            fresh={row["kind"]:row["n"] for row in probes["calls"] if row["proposal_step"]==i}
            yz,yf,yq,yc=[old[f"x{idx[k]}"] for k in (0,1,3,4)]
            vz,vf,vq,vc=[old[f"v{idx[k]}"] for k in (0,1,3,4)]
            np.testing.assert_array_equal(vf,new[f"v{fresh['replay']}"])
            f0,ff,fq,fc=[clean(y,v,s) for y,v in [(yz,vz),(yf,vf),(yq,vq),(yc,vc)]]
            r,t,truth=ff-f0,(fq-ff)/cfg["radius"],fc-ff
            W=weights(r,cfg)
            ds=np.array([step["w"]-1,step["b"]])
            J=np.stack([r.ravel(),t.ravel()],axis=1)
            # Independent FP64 increment reconstruction from the raw white velocities.
            guess={"old":(J@ds).reshape(r.shape)}
            for name in ("ray","grid"):
                vm=new[f"v{fresh[name]}"]
                guess[name]=(yc.astype(float)-yf)-.5*s*(vm.astype(float)-vf)
            zero=score(r,truth,np.zeros_like(r),W)
            for name,delta in guess.items():
                vals=score(r,truth,delta,W)
                ref=step[name]
                for field in ("fit_error","motion_error","motion_cos","metric_ratio"):
                    np.testing.assert_allclose(vals[field],ref[field],atol=2e-6,rtol=2e-5)
                    vals[field]=ref[field]
                updated=J+np.outer(delta.ravel()-J@ds,ds)/(ds@ds)
                base=float(r.ravel()@(W*r.ravel()))
                gram=updated.T@(W[:,None]*updated)/base
                unit_null=np.array([-ds[1],ds[0]])/np.linalg.norm(ds)
                grams.append(dict(step=i,method=METHODS[name],min_eigenvalue=np.linalg.eigvalsh(gram)[0],
                    secant_error=np.linalg.norm(updated@ds-delta.ravel())/np.linalg.norm(delta),
                    orthogonal_change=np.linalg.norm((updated-J)@unit_null)/np.linalg.norm(J),
                    max_gram_error=np.max(np.abs(gram-np.array(ref["gram"]))),
                    predicted_metric=float(ds@gram@ds*base/(ds@ds)),reported_metric=ref["predicted_metric"]))
                metrics.append(dict(step=i,method=METHODS[name],**vals,
                    midpoint_defect=ref.get("midpoint_defect",""),off_ray=ref.get("off_physical_ray",""),
                    anchor_error=ref["anchor_prediction_error"],guard_error=ref["guard_prediction_error"]))
            metrics.append(dict(step=i,method="Zero",**zero,midpoint_defect="",off_ray="",anchor_error="",guard_error=""))
            a,b,c=[step[name] for name in METHODS]
            comparisons.append(dict(step=i,w=step["w"],b=step["b"],ray_mid=b["midpoint_defect"],
                grid_mid=c["midpoint_defect"],input_drop_pct=100*(1-c["midpoint_defect"]/b["midpoint_defect"]),
                old_fit_pct=100*a["fit_error"],ray_fit_pct=100*b["fit_error"],grid_fit_pct=100*c["fit_error"],
                grid_gain_old_pp=100*(a["fit_error"]-c["fit_error"]),
                grid_gain_ray_pp=100*(b["fit_error"]-c["fit_error"]),
                grid_gain_old_pct=100*(1-c["fit_error"]/a["fit_error"]),
                grid_move=c["motion_error"],grid_cos=c["motion_cos"],grid_metric=c["metric_ratio"]))
    save_csv(root/"estimators.csv",metrics)
    save_csv(root/"comparisons.csv",comparisons)
    save_csv(root/"gram_checks.csv",grams)
    save_csv(root/"r4_precision.csv",precision_comparison(doc))
    return comparisons


def videos(root):
    live=load(root/"live/bf16_report.json")
    logs=load(root/"bf16_report.json")
    baseline=POC/"round2/data/A/T2"
    grid=root/"live/grid"
    mask=evaluation_mask()
    rows=[]
    for name,src in [("source",POC/"input/car.npy"),("white",POC/"run/white_prompt.npy")]:
        for label,path,rec in [("FS",baseline,load(baseline.with_suffix(".json"))),("Grid",grid,live)]:
            scores,_=measure(np.load(src),np.load(path.with_suffix(".npy")),mask)
            rows.append(dict(reference=name,method=label,**scores,nfe=rec["nfe"],seconds=rec["seconds"]))
    save_csv(root/"videos.csv",rows)
    a,b=[np.load(p.with_suffix(".npy")) for p in (baseline,grid)]
    probes=[row for row in live["steps"] if "band" in row]
    return dict(targets=TARGETS,steps=[r["step"] for r in probes],reasons=[r["reason"] for r in probes],
        accepted=live["accepted"],nfe=live["nfe"],live_seconds=live["seconds"],
        archive_nfe=logs["new_nfe"],archive_seconds=logs["seconds"],
        npy_hash_equal=sha(baseline.with_suffix(".npy"))==sha(grid.with_suffix(".npy")),
        mp4_hash_equal=sha(baseline.with_suffix(".mp4"))==sha(grid.with_suffix(".mp4")),
        changed_pixels=int(np.count_nonzero(np.any(a!=b,axis=-1))),
        max_channel_delta=int(np.max(np.abs(a.astype(int)-b))))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--run",type=Path,default=HERE/"data")
    root=cli.parse_args().run
    result=dict(comparisons=reconstruct(root),**videos(root))
    write(root/"summary.json",result)
    print("Actual Grid steps / accepted / NFE / changed pixels",result["steps"],result["accepted"],
          result["nfe"],result["changed_pixels"])
