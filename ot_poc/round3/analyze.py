"""Mask-based diagnostics after the one completed rollout. No model or sampler calls."""
import argparse
import math
from pathlib import Path
import sys
import json
import numpy as np
from scipy.stats import rankdata
from scipy import ndimage as ndi

HERE=Path(__file__).resolve().parent
POC=HERE.parent
PROJECT=POC.parent
sys.path[:0]=[str(PROJECT),str(POC)]
import wan_adaptive as algo
from measure import load, read_csv, save_csv, evaluation_mask, reduce_mask, measure, red

T2=POC/"round2/data/A/T2"
FULL=POC/"round2/data/C/42_42000_FullOT"


def save_json(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")


def norm(x):
    return np.sqrt(np.sum(x*x,dtype=np.float64)).item()


def unit(x):
    return x/norm(x)


def inner(x,y):
    return np.sum(x*y,dtype=np.float64).item()


def energy(d):
    return np.sqrt(np.sum(d[0]**2,axis=0,dtype=np.float64))


def ler(d,fg):
    e2=np.sum(d[0]**2,axis=0,dtype=np.float64)
    return float(e2[~fg].sum()/e2.sum())


def corr(rows,x,y):
    a,b=[np.array([r[key] for r in rows],dtype=float) for key in (x,y)]
    valid=len(a)>=2 and np.ptp(a)>1.e-12 and np.ptp(b)>1.e-12
    return dict(n=len(a),pearson=float(np.corrcoef(a,b)[0,1]) if valid else None,
                spearman=float(np.corrcoef(rankdata(a),rankdata(b))[0,1]) if valid else None)


def effect(before,after,fg):
    a,b=ler(before,fg),ler(after,fg)
    return a,b,100*(a-b)


def metric_rows(folder):
    mask=evaluation_mask()
    inputs={"source":np.load(POC/"input/car.npy"),"white":np.load(POC/"run/white_prompt.npy")}
    report=load(folder/"adaptive.json")
    sources={"FS":T2,"Joint":folder/"joint","FullOT":FULL}
    videos,frames=[],[]
    for method,path in sources.items():
        rec=report if method=="Joint" else load(path.with_suffix(".json"))
        y=np.load(path.with_suffix(".npy"))
        for ref,base in inputs.items():
            metrics,series=measure(base,y,mask)
            delta=red(y.astype(float)/255)-red(base.astype(float)/255)
            for pad in (4,8):
                enlarged=ndi.maximum_filter(mask,size=(1,2*pad+1,2*pad+1))
                metrics["bg_red_abs_pad"+str(pad)]=float(np.mean(np.abs(delta[~enlarged])))
            videos.append(dict(method=method,reference=ref,eta=report["settings"]["eta"],**metrics,
                               seconds=rec["seconds"],nfe=rec["nfe"]))
            frames.extend(dict(method=method,reference=ref,frame=i,red_gain=float(v)) for i,v in enumerate(series))
    save_csv(folder/"videos.csv",videos)
    save_csv(folder/"frames.csv",frames)
    joint,base=np.load(folder/"joint.npy"),np.load(T2.with_suffix(".npy"))
    return dict(equal=bool(np.array_equal(joint,base)),changed_pixels=int(np.any(joint!=base,axis=-1).sum()),
                max_channel_delta=int(np.max(np.abs(joint.astype(int)-base))))


def groups(folder):
    # Timesteps of the temporary calls are i+1. Find the actual state via the quality-negative call.
    # Match its white branch by state equality, even if it was cached from a preview.
    idx=load(folder/"calls.json")["calls"]
    buckets=[[] for _ in range(20)]
    with np.load(folder/"calls.npz") as f:
        for call in idx:
            n=call["n"]
            buckets[call["step"]].append((call["condition"],f[f"x{n}"],f[f"v{n}"]))
    directions,previews=[],{}
    for i,b in enumerate(buckets):
        assert [t[0] for t in b[-2:]]==[1,2]
        assert np.array_equal(b[-1][1],b[-2][1])
        whites=[v for c,x,v in b if c==3 and np.array_equal(x,b[-2][1])]
        # Duplicate preview states may reuse the same white prediction.
        assert whites and all(np.array_equal(v,whites[0]) for v in whites[1:])
        directions.append((b[-1][2]-whites[0]).astype(float))
        if len(b)>3:
            previews[i-1]=b[:-2]
    return directions,previews


def probe_stats(row,calls,early,d,fg,cfg,snext):
    # Full Joint, with z_0, z_F, guard, z_Q, z_C in this order for an evaluated candidate.
    i=row["step"]
    cond=[c[0] for c in calls]
    if cond not in ([3,3,2],[3,3,2,3],[3,3,2,3,3]):
        raise ValueError(f"Unexpected preview order {i} {cond}")
    assert np.array_equal(calls[0][1],calls[2][1])
    if len(calls)!=5:
        return None,None
    yc0,yf,yq,yc=[calls[n][1].astype(float) for n in (0,1,3,4)]
    vc0,vf,vq,vc=[calls[n][2].astype(float) for n in (0,1,3,4)]
    # Replay FP32 subtraction first, then accumulate squared norms and dot products in FP64.
    z0,zf,zq,zc=[calls[n][1]-np.float32(snext)*calls[n][2] for n in (0,1,3,4)]
    r=(zf-z0).astype(float)
    t=((zq-zf)/np.float32(cfg["radius"])).astype(float)
    rc=(zc-z0).astype(float)
    a=-early
    g=unit((calls[0][2]-calls[2][2]).astype(float))
    u=unit(d)
    q=algo.orthogonal(u,early)
    w,b=row["proposal_w"],row["proposal_b"]
    proposal=norm(d)*(w*u+b*q)
    pred=w*r+b*t
    ra,rg=inner(a,rc)/inner(a,r),inner(g,rc)/inner(g,r)
    matched=rc/min(1.,ra,rg)
    eps=max(1.e-12,cfg["softness"]*norm(r)/math.sqrt(r.size))
    def cost(x):
        return algo.cost(x,cfg["block"],eps)
    gain=1.-cost(matched)/cost(r)
    fit=norm(rc-pred)/norm(r)
    energy_ratio=norm(matched)/norm(r)
    checks=dict(projections_pass=max(abs(ra-1),abs(rg-1))<=cfg["tol"],fit_pass=fit<=.10,
                norm_pass=energy_ratio<=1.02,gain_pass=gain>=cfg["min_gain"])
    d0,d1,di=effect(d,proposal,fg)
    l0,l1,li=effect(r,rc,fg)
    dy=(yc-yc0)-w*(yf-yc0)-(b/cfg["radius"])*(yq-yf)
    dv=(vc-vc0)-w*(vf-vc0)-(b/cfg["radius"])*(vq-vf)
    # Separate the closed-form minimizer and all inequality constraints.
    k=inner(a,t)/inner(a,r)
    guard_slope=inner(g,t-k*r)/inner(g,r)
    limits=dict(unconstrained=max(0.,-row["slope"]/(row["curvature"]+cfg["ridge"]*(1+k*k))),
                radius=cfg["radius"],risk_bound=cfg["radius"]*row["risk"]/math.hypot(1,k),
                norm_bound=2*k/(1+k*k),guard_bound=.75*cfg["tol"]/max(abs(guard_slope),algo.TINY))
    assert abs(min(limits.values())-b)<1.e-5
    # Rounding to nearest, ties to even for the finite FP32 states sent to the BF16 model.
    def bf16(x):
        bits=x.astype("float32").view("uint32")
        return ((bits+0x7fff+((bits>>16)&1))&np.uint32(0xffff0000)).view("float32").astype(float)
    quantized=bf16(yc)-bf16(yf)
    detail=dict(step=i,accepted=row["accepted"],first_rejection=row["reason"],
                candidate_w=w,candidate_b=b,candidate_scale=math.hypot(w,b),
                candidate_angle_deg=math.degrees(math.atan2(b,w)),anchor_cos=inner(a,r)/norm(r),
                guard_cos=inner(g,r)/norm(r),anchor_ratio=ra,guard_ratio=rg,fit_error=fit,
                predicted_raw_gain=1-cost(pred)/cost(r),observed_raw_gain=1-cost(rc)/cost(r),
                cost_before=cost(r),matched_cost=cost(matched),offline_local_gain=gain,
                matched_rms_ratio=energy_ratio,**checks,
                direction_ler_before=d0,direction_ler_proposed=d1,direction_drop_pp=di,
                response_ler_before=l0,response_ler_proposed=l1,response_drop_pp=li,
                state_secant_residual=norm(dy)/norm(r),network_secant_residual=snext*norm(dv)/norm(r),
                secant_reconstructed=norm(dy-snext*dv)/norm(r),
                response_rel_change=norm(rc-r)/norm(r),
                pred_rel_change=norm(pred-r)/norm(r),
                relative_state_move=norm(yc-yf)/norm(yf),
                proposal_vs_expected=norm(rc-pred)/max(1.e-12,norm(pred-r)),
                limiting_factor=min(limits,key=limits.get),**limits,
                bf16_changed_fraction=float(np.mean(quantized!=0)),
                bf16_input_delta_distortion=norm(quantized-(yc-yf))/norm(yc-yf))
    for key in ("fit_error","guard_ratio","anchor_ratio","anchor_cos","guard_cos"):
        assert abs(row[key]-detail[key])<1.e-4, (i,key,row[key],detail[key])
    assert abs(detail["secant_reconstructed"]-detail["fit_error"])<1.e-4
    # Report the reference gate separately from a later policy's actual decision.
    detail["reference_gate_pass"] = bool(all(checks.values()))
    images={f"{key}_{i}":energy(arr) for key,arr in zip(("candidate","before","after"),(proposal,r,rc))}
    return detail,images


def trajectory(folder):
    report=load(folder/"adaptive.json")
    cfg=report["settings"]
    directions,previews=groups(folder)
    fg=reduce_mask(evaluation_mask())
    dil=ndi.maximum_filter(fg,size=(1,3,3))
    ero=ndi.minimum_filter(fg,size=(1,3,3))
    early=unit(unit(directions[0])+unit(directions[1]))
    threshold=report["reference_support"]*cfg["trigger"]
    rows,probes,arrays=[],[],{}
    for record,d in zip(report["steps"],directions,strict=True):
        i=record["step"]
        u=unit(d)
        assert abs(algo.support(d,cfg["block"])-record["support"])<1.e-5
        assert record["probed"]==(i in previews)
        if record["probed"]:
            cand,maps=probe_stats(record,previews[i],early,d,fg,cfg,report["input"]["sigmas"][i+1])
            if cand:
                probes.append(cand)
                arrays.update(maps)
        actual=d
        if record["accepted"]:
            q=algo.orthogonal(u,early)
            actual=norm(d)*(record["w"]*u+record["b"]*q)
        arrays[f"d_{i}"]=energy(d)
        before,after,drop=effect(d,actual,fg)
        rows.append(dict(step=i,sigma=record["sigma"],support=record["support"],threshold=threshold,
             risk=record["risk"],raw_ler=before,injected_ler=after,actual_drop_pp=drop,
             ler_dilated=ler(d,dil),ler_eroded=ler(d,ero),cos_early=inner(u,early),
             raw_norm=norm(d),probed=record["probed"],accepted=record["accepted"],
             reason=record["reason"],extra_nfe=record["extra_nfe"],scale=record["scale"],
             angle_degrees=record["angle_degrees"],local_gain=record.get("local_gain","")))
    save_csv(folder/"trajectory.csv",rows)
    if probes:
        save_csv(folder/"candidates.csv",probes)
    else:
        (folder/"candidates.csv").write_text("step,accepted\n",encoding="utf-8-sig")
    np.savez(folder/"energy.npz",**arrays)
    changes=[dict(support=r["support"]-s["support"],raw_ler=r["raw_ler"]-s["raw_ler"])
              for s,r in zip(rows,rows[1:])]
    results={"support_vs_ler":{name:corr(items,"support","raw_ler") for name,items in
             (("all",rows),("steps_0_3",rows[:4]),("steps_4_19",rows[4:]),("steps_5_19",rows[5:]),
              ("steps_6_19",rows[6:]),("differences",changes),("differences_after_4",changes[4:]))}}
    for key in ("ler_dilated","ler_eroded"):
        results["support_vs_ler"][key]=corr(rows,"support",key)
    results["online_gain_vs_applied_direction_drop_pp"]=corr(
        [r for r in rows if r["accepted"] and r["local_gain"]!=""],"local_gain","actual_drop_pp")
    results["offline_gain_vs_proposed_direction_drop_pp"]=corr(probes,"offline_local_gain","direction_drop_pp")
    results["offline_gain_vs_response_drop_pp"]=corr(probes,"offline_local_gain","response_drop_pp")
    results.update(threshold=threshold,early_cos=inner(unit(directions[0]),unit(directions[1])),
                   probed=report["probed"],accepted=report["accepted"])
    print("step   support%  LER%   injected%")
    for row in rows:
        print(row["step"],*(round(100*row[k],3) for k in ("support","raw_ler","injected_ler")))
    for p in probes:
        print("PROPOSAL",p)
    return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,default=POC/"joint")
    args=p.parse_args()
    report=trajectory(args.run)
    report["comparison_T2"]=metric_rows(args.run)
    save_json(args.run/"analysis.json",report)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
