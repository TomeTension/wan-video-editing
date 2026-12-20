"""Offline measurements. No generation or access to the evaluation mask from a sampler."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
POC = HERE.parent
sys.path[:0] = [str(POC.parent), str(POC)]
from measure import evaluation_mask, reduce_mask, measure, load, save_csv, red
import wan_adaptive as ad

BASE = POC/"round2/data/A/T2.npy"
KEYS = ("A0","A1","A2","A3")
NAMES = ("radial","angular","interaction")


def write(path, obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")


def videos(root, meta, mask):
    rows, frames, contrasts = [], [], {}
    pads = {p:ndi.maximum_filter(mask,size=(1,2*p+1,2*p+1)) for p in (4,8)}
    for ref,path in [("source",POC/"input/car.npy"),("white",POC/"run/white_prompt.npy")]:
        x = np.load(path)
        values = {}
        for name in KEYS:
            y = np.load(BASE if name=="A0" else root/(name+".npy"))
            stats, curve = measure(x,y,mask)
            delta = red(y.astype(float)/255.) - red(x.astype(float)/255.)
            for p,pad in pads.items():
                stats[f"bg_red_abs_pad{p}"] = np.mean(abs(delta[~pad]))
            stats["bg_red_sq"] = np.mean(delta[~mask]**2)
            stats["bg_per_gain"] = stats["bg_red_abs"]/stats["red_gain"]
            for i,(gain,d,roi) in enumerate(zip(curve,delta,mask,strict=True)):
                frames.append(dict(reference=ref,method=name,frame=i,red_gain=gain,
                                   bg_red_abs=np.mean(abs(d[~roi]))))
            values[name] = stats
            rows.append(dict(reference=ref,method=name,**stats,
                        new_nfe=meta["runs"][name]["new_nfe"],scale=meta["runs"][name]["scale"],
                        angle_deg=meta["runs"][name]["angle_deg"]))
        def contrast(key):
            a,b,c,d = (values[m][key] for m in KEYS)
            return dict(strength_only=b-a,rotation_only=c-a,combined=d-a,interaction=d-b-c+a,
                        **{k+"_vs_A0_pct":100*(values[k][key]/a-1) for k in KEYS[1:] if a})
        contrasts[ref] = {k:contrast(k) for k in values["A0"] if k!="positive_frames"}
        frame_bg = {m:np.array([r["bg_red_abs"] for r in frames
                               if r["method"]==m and r["reference"]==ref]) for m in KEYS}
        contrasts[ref]["frames_with_lower_bg_abs"] = {
            k:int((frame_bg[k]<frame_bg["A0"]).sum()) for k in KEYS[1:]}
    save_csv(root/"videos.csv",rows)
    save_csv(root/"frames.csv",frames)
    write(root/"contrasts.json",contrasts)
    return contrasts


def readouts(r, rc, a, g, mask, opt):
    p,j = ad.dot(a,rc)/ad.dot(a,r), ad.dot(g,rc)/ad.dot(g,r)
    assert p>0 and j>0
    matched = rc/min(1.,p,j)
    eps = max(1.e-12,opt["softness"]*ad.norm(r)/math.sqrt(r.size))
    cost = lambda x: ad.cost(x,opt["block"],eps)
    def bg(x):
        return float(np.sum(x[0][:,~mask]**2))
    def ler(x):
        return bg(x)/ad.dot(x,x)
    return dict(anchor_ratio=p,guard_ratio=j,raw_bg_pct=100*(bg(rc)/bg(r)-1),
                matched_bg_pct=100*(bg(matched)/bg(r)-1),ler_before=ler(r),ler_after=ler(rc),
                ler_drop_pp=100*(ler(r)-ler(rc)),matched_gain_pct=100*(1-cost(matched)/cost(r)),
                matched_rms=ad.norm(matched)/ad.norm(r))


def decompose(f,meta,a,g,mask,opt):
    f0,ff,fq,fc,fw,fb = (f[k] for k in "0FQCWB")
    w,b,delta = (meta[k] for k in ("w","b","radius"))
    r,rc,t = ff-f0,fc-f0,(fq-ff)/delta
    e = rc-w*r-b*t
    parts = [fw-f0-w*r, fb-ff-b*t, fc-fw-fb+ff]
    norm = ad.norm
    residual = norm(e-sum(parts))/norm(r)
    assert residual < 1.e-12
    z = np.stack([p.ravel() for p in parts])
    gram = z @ z.T
    lengths = np.sqrt(np.diag(gram))
    relative = gram/norm(r)**2
    cosine = gram/np.outer(lengths,lengths)
    assert abs(relative.sum()-(norm(e)/norm(r))**2)<1.e-12
    basis = np.linalg.qr(np.stack([a.ravel(),g.ravel()],axis=1),mode="reduced")[0]
    perp = 100*(1 - np.sum((basis.T@e.ravel())**2)/norm(e)**2)
    obs = readouts(r,rc,a,g,mask,opt)
    fit = norm(e)/norm(r)
    checks = dict(projection=max(abs(obs["anchor_ratio"]-1),abs(obs["guard_ratio"]-1))<=opt["tol"],
                  fit=fit<=.1,norm=obs["matched_rms"]<=1.02,gain=obs["matched_gain_pct"]>=100*opt["min_gain"])
    result = dict(r_norm=norm(r),error_norm=norm(e),fit=fit,
                  **{k:norm(v)/norm(r) for k,v in zip(NAMES,parts)},outside_both_pct=perp,**obs,
                  passes_fixed_gate=all(checks.values()))
    details = dict(**result,checks=checks,closure_over_r=residual,order=NAMES,
                   absolute_norms=lengths.tolist(),gram=gram.tolist(),gram_over_r2=relative.tolist(),
                   cosine=cosine.tolist(),diagonal_sum=float(np.trace(relative)),
                   twice_pair_sum=float(relative.sum()-np.trace(relative)))
    return result,details,e,r


def local(root,meta,mask):
    opt = load(POC/"joint/adaptive.json")["settings"]
    with np.load(root/"states.npz") as states, np.load(root/"fp32.npz") as precise, np.load(root/"axes.npz") as axes:
        a,g = (ad.unit(states[k].astype(float)) for k in ("a","g"))
        sigma = np.float32(meta["sigma_next"])
        rows,all_data,errors,rs = [],{},{},{}
        for mode in ("C0","C1","C2"):
            f = {}
            for k in "0FQCWB":
                v = states["v"+k] if mode=="C0" else precise[mode+"_"+k]
                # The state in the direct skip path always stays unrounded, as in Wan.v.
                f[k] = (states["y"+k]-sigma*v).astype(float)
            row,details,e,r = decompose(f,meta,a,g,mask,opt)
            errors[mode],rs[mode] = e,r
            all_data[mode] = details
            rows.append(dict(phase=mode,**row))
            if mode=="C0":
                arm = []
                for name in KEYS:
                    if name in ("A0","A3"):
                        f_arm = f["F" if name=="A0" else "C"]
                    else:
                        f_arm = (axes["y"+name]-sigma*axes["v"+name]).astype(float)
                    arm.append(dict(method=name,**readouts(r,f_arm-f["0"],a,g,mask,opt)))
                save_csv(root/"local_arms.csv",arm)
        # Common denominator and vector differences avoid interpreting norm changes as percentages of cause.
        all_data["pairwise"] = {}
        for m,n in [("C0","C1"),("C1","C2"),("C0","C2")]:
            all_data["pairwise"][m+"_"+n] = dict(
                error_delta_over_r0=ad.norm(errors[m]-errors[n])/ad.norm(rs["C0"]),
                baseline_delta_over_r0=ad.norm(rs[m]-rs[n])/ad.norm(rs["C0"]),
                error_cos=ad.dot(errors[m],errors[n])/(ad.norm(errors[m])*ad.norm(errors[n])))
    save_csv(root/"precision.csv",rows)
    write(root/"decomposition.json",all_data)
    return rows


def audit(root):
    record = load(root/"joint_audit.json")
    rows = []
    for mode in ("pt_global","pt_block"):
        for row in record[mode]["rows"]:
            rows.append(dict(mode=mode,**row))
    save_csv(root/"transport.csv",rows)
    fields = ("step","raw_bg_energy_change_pct","matched_bg_energy_change_pct",
              "residual_outside_anchor_pct","residual_outside_both_readouts_pct",
              "bf16_input_secant_error_over_move","angular_probe_fraction","fit_error_rebuilt")
    save_csv(root/"audit.csv",[{k:row[k] for k in fields} for row in record["candidates"]])
    return record


def main(root):
    meta = load(root/"ab.json")
    mask = evaluation_mask()
    record = audit(root)
    rows = local(root,meta,reduce_mask(mask))
    observed = next(r for r in record["candidates"] if r["step"]==meta["event_step"])
    assert abs(rows[0]["fit"]-observed["fit_error_rebuilt"])<1.e-8
    assert abs(rows[0]["matched_bg_pct"]-observed["matched_bg_energy_change_pct"])<1.e-4
    for row in rows:
        print(row["phase"],"fit / gain / matched bg (%) / gates",
              round(100*row["fit"],5),round(row["matched_gain_pct"],5),
              round(row["matched_bg_pct"],5),row["passes_fixed_gate"])
    contrast = videos(root,meta,mask)
    print("A3 vs A0, change (%)", {k:round(contrast["source"][k]["A3_vs_A0_pct"],5)
          for k in ("red_gain","bg_red_abs","bg_mae","bg_red_sq","flicker")})


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--run",type=Path,default=HERE/"data")
    main(cli.parse_args().run)
