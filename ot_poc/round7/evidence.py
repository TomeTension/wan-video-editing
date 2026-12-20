"""Derived R7 tables. Transform only saved statistics and actual branch logs."""
import argparse
import csv
from pathlib import Path
import math
import numpy as np
from branches import read,write,CORE,SWAP,EVENTS
from report import OLD,NEW

R7=Path(__file__).resolve().parent
RESULTS=R7/"results"
R6=R7.parent/"round6"
VAL=R6/"validation"
AUDIT=R7/"audit"
PROBES=RESULTS/"probes"
REPORT=RESULTS/"report"
EVIDENCE=R7/"evidence"
VIS=R7/"visuals"
SCENES=tuple(read(R6/"protocol.json")["inputs"])


def rows(path,**filters):
    with path.open(encoding="utf-8-sig",newline="") as handle:
        return [r for r in csv.DictReader(handle) if all(r[k]==str(v) for k,v in filters.items())]


def save(name,records):
    with (EVIDENCE/name).open("w",encoding="utf-8-sig",newline="") as handle:
        w=csv.DictWriter(handle,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def rgb_path(scene,arm):
    if arm=="source": return VAL/scene/"src.npy"
    root=VAL/scene/"arms" if arm in OLD else RESULTS/scene
    return root/(arm+".npy")


def local():
    static={(r["scene"],r["arm"]):r for r in rows(AUDIT/"static_scenes.csv")}
    probes={r["scene"]:r for r in rows(PROBES/"events.csv")}
    energies={(r["scene"],int(r["step"])):r for r in rows(RESULTS/"dynamics.csv")}
    detail={(r["scene"],int(r["step"])):r for r in rows(PROBES/"local_steps.csv")}
    signals=[]
    for s in SCENES:
        k=EVENTS[s]
        x=energies[s,k]
        prev=energies[s,k-1]
        q=detail[s,k]
        p=probes[s]
        a,b=static[s,"gate"],static[s,"shift"]
        jump=float(x["log_odds_change"])
        earlier=max(float(energies[s,i]["log_odds_change"]) for i in range(1,k))
        fg,bg=float(x["fg"])/float(prev["fg"]),float(x["bg"])/float(prev["bg"])
        assert np.isclose(math.log(bg/fg),jump) and np.isclose(jump,float(p["d_bg_over_fg_log_change"]))
        assert abs(float(q["ler_change_pp"])-float(x["ler_time_pp"])-float(x["ler_space_pp"]))<1.e-9
        keep=float(p["c_fg_keep"])-float(p["h_bg_keep"])
        assert abs(100*keep-float(p["c_fg_keep_minus_h_bg_keep_pp"]))<1.e-8
        signals.append(dict(scene=s,event=k,swap=SWAP[s],coverage=x["support"],roi_fraction=a["roi_fraction"],
            target_mass2=a["mass2_fg"],shift_target_mass2=b["mass2_fg"],target_lift=a["mass2_fg_lift"],
            fg0=prev["fg"],fg1=x["fg"],bg0=prev["bg"],bg1=x["bg"],fg_ratio=fg,bg_ratio=bg,
            J=jump,odds_ratio=math.exp(jump),max_J_earlier=earlier,largest_so_far=jump>earlier,
            both_decline_faster_fg=fg<bg<1.,raw_ler=x["ler"],mask_ler=x["gate_ler"],
            frame_ler=q["frame_scalar_ler"],shift_ler=q["shift_frame_ler"],frame_pp=x["ler_time_pp"],
            spatial_pp=x["ler_space_pp"],shift_contrast_pp=x["ler_gate_minus_shift_pp"],
            scale_B=x["bg_scale"],frame_B=x["bg_time"],spatial_B=x["bg_space"],applied_B=q["gate_bg"],
            J_hc=p["h_bg_over_c_fg_log_change"],c_fg_keep=p["c_fg_keep"],h_bg_keep=p["h_bg_keep"],
            H_pp=keep*100,drop_bright_pct=p["c_vs_d_bg_change_pct"],kappa=q["kappa"]))
    save("events.csv",signals)
    print("Event entries",len(signals),"larger J than all earlier steps",sum(x["largest_so_far"] for x in signals))
    return signals


def collect_runs():
    runs=[]
    norms=[]
    for scene in SCENES:
        root=RESULTS/scene
        for path in sorted(root.glob("batch_*.json")):
            r=read(path)
            arms=r["executed"]
            if not arms:
                stage="probe" if r["new_calls"] else "replay"
            elif arms==["verify_mask"]: stage="verify"
            elif set(arms)==set(CORE): stage="core"
            elif set(arms)=={"timing_swap"}: stage="swap"
            elif set(arms)=={"red","red_mask"}: stage="full"
            else: stage="extra"
            used=sum(int(read(root/(arm+".json"))["nfe"]) for arm in arms)
            assert r["new_calls"]==used+r["prefix_new_calls"]
            runs.append(dict(scene=scene,batch=path.name,stage=stage,executed=" ".join(arms),
                new_calls=r["new_calls"],new_prefix=r["prefix_new_calls"],branch=used,
                cache_hits=r["cache_hits"],seconds=r["seconds"],peak_mib=r["peak_mib"]))
        for arm in ("scalar","frame","shift_frame"):
            doc=read(root/(arm+".json"))
            for step in doc["steps"]:
                t=np.array(step["target_by_frame"])
                x=np.array(step["applied_by_frame"])
                m=step.get("multiplier")
                total=np.linalg.norm(x)/np.linalg.norm(t)-1
                err=float(np.max(abs(x-t)/np.maximum(1e-12,t)))
                norms.append(dict(scene=scene,arm=arm,step=step["step"],global_error=abs(total),
                    max_frame_rel_difference=err,frame_matched=arm!="scalar",
                    min_multiplier=min(m) if m else None,max_multiplier=max(m) if m else None,
                    max_at_frame=int(np.argmax(m)) if m else None,
                    zero_fallback=len(step.get("zero_fallback",[]))))
    save("costs.csv",runs)
    save("norms.csv",norms)
    extra=[r for r in norms if r["arm"]=="shift_frame"]
    summary=dict(new_calls=sum(r["new_calls"] for r in runs),cache_hits=sum(r["cache_hits"] for r in runs),
        seconds=sum(r["seconds"] for r in runs),peak_mib=max(r["peak_mib"] for r in runs),
        max_global_error=max(r["global_error"] for r in norms),
        max_frame_match_error=max(r["max_frame_rel_difference"] for r in norms if r["frame_matched"]),
        max_shift=max(extra,key=lambda r:r["max_multiplier"]),fallbacks=sum(r["zero_fallback"] for r in norms),
        stages={k:dict(nfe=sum(r["new_calls"] for r in runs if r["stage"]==k),
                       seconds=sum(r["seconds"] for r in runs if r["stage"]==k)) for k in sorted({r["stage"] for r in runs})})
    write(EVIDENCE/"billing.json",summary)
    print("Additional conditional calls",summary["new_calls"],summary["stages"])


def aggregate():
    summaries=[]
    sensitivity=[]
    joint=[]
    timing=[]
    for ref in ("source","white"):
        pairs=rows(REPORT/"pairs.csv",reference=ref)
        idx={(r["scene"],r["contrast"]):r for r in pairs}
        for contrast in dict.fromkeys(r["contrast"] for r in pairs):
            available=[p for p in pairs if p["contrast"]==contrast and p["present"]=="True"]
            hits=[p for p in available if p["usable"]=="True"]
            def avg(column,rs=hits):
                vals=[float(r[column]) for r in rs if r[column]!=""]
                return sum(vals)/len(vals) if vals else None
            def count(column,sign):
                return sum(sign*float(r[column])>0 for r in hits)
            summaries.append(dict(reference=ref,contrast=contrast,usable=len(hits),
                scenes=" ".join(r["scene"] for r in hits),
                B_down=count("delta_bg_red_abs",-1),B_mean=avg("B_change"),
                B_all=avg("B_change",available),MAE_down=count("delta_bg_mae",-1),
                PSNR_up=count("delta_bg_psnr",1),SSIM_up=count("delta_bg_ssim",1),
                flicker_down=count("delta_flicker",-1),dB=avg("delta_bg_red_abs"),
                dR=avg("delta_red_gain"),dHigh=avg("delta_high_red_fraction"),dB2=avg("delta_bg_red_sq"),
                dPSNR=avg("delta_bg_psnr"),dSSIM=avg("delta_bg_ssim"),dMAE=avg("delta_bg_mae"),
                dFlicker=avg("delta_flicker"),ineffective=sum(p["status"]=="ineffective" for p in available),
                mismatch=sum(p["status"]=="gain_mismatch" for p in available),
                mismatch_more_net_lower_B=sum(p["status"]=="gain_mismatch" and float(p["net_ratio"])>1
                    and float(p["delta_bg_red_abs"])<0 for p in available)))
            if ref=="source":
                for tol in (.01,.03,.05,.10):
                    selected=[p for p in available if p["arm_success"]==p["control_success"]=="True"
                              and p["weak_reconstruction"]=="False" and abs(float(p["net_ratio"])-1)<=tol+1e-12]
                    sensitivity.append(dict(contrast=contrast,tolerance=tol,n=len(selected),
                        names=" ".join(p["scene"] for p in selected),mean_B_change=avg("B_change",selected)))
        for s in SCENES:
            def together(*tests):
                return all(idx[s,x]["usable"]=="True" for x in tests)
            time=dict(scene=s,reference=ref,k=EVENTS[s],fixed=4,swap=SWAP[s],
                red_event=read(RESULTS/s/"red.json")["red_event"],
                gate_stop_usable=together("mask_vs_fixed4","stop_vs_fixed"),
                gate_swap_usable=together("mask_vs_fixed4","mask_vs_timing_swap"))
            for name,key in [("R","red_gain"),("B","bg_red_abs"),("flicker","flicker")]:
                gate,stop,swap=[float(idx[s,x]["delta_"+key]) for x in
                                ("mask_vs_fixed4","stop_vs_fixed","mask_vs_timing_swap")]
                time.update({name+"_gate":gate,name+"_stop":stop,
                             name+"_interaction":gate-stop,name+"_vs_swap":swap})
            timing.append(time)
            joint.append(dict(scene=s,reference=ref,
                spatial_common=together("mask_vs_frame","mask_vs_shift_frame"),
                timing_common=together("mask_vs_fixed4","mask_vs_timing_swap"),
                chain_common=together("mask_vs_T2","scalar_vs_T2","frame_vs_scalar","mask_vs_frame"),
                late_both=together("mask_vs_T2","late_red_mask_vs_late_red"),
                late_four=together("mask_vs_T2","late_red_mask_vs_late_red","late_red_vs_T2","late_red_mask_vs_mask"),
                full_four=together("mask_vs_T2","red_mask_vs_red","red_vs_T2","red_mask_vs_mask")))
    save("contrasts.csv",summaries)
    save("common.csv",joint)
    common_means=[]
    for ref in ("source","white"):
        for criterion,contrasts in (
            ("spatial_common",("mask_vs_frame","mask_vs_shift_frame")),
            ("timing_common",("mask_vs_fixed4","mask_vs_timing_swap")),
            ("late_both",("mask_vs_T2","late_red_mask_vs_late_red")),
            ("late_four",("mask_vs_T2","late_red_mask_vs_late_red","late_red_vs_T2","late_red_mask_vs_mask")),
            ("full_four",("mask_vs_T2","red_mask_vs_red","red_vs_T2","red_mask_vs_mask"))):
            chosen=[u["scene"] for u in joint if u["reference"]==ref and u[criterion]]
            for key in contrasts:
                entries=[u for u in rows(REPORT/"pairs.csv",reference=ref,contrast=key) if u["scene"] in chosen]
                assert [u["scene"] for u in entries]==chosen and all(u["usable"]=="True" for u in entries)
                values=[float(u["B_change"]) for u in entries]
                common_means.append(dict(reference=ref,criterion=criterion,contrast=key,
                    scenes=" ".join(chosen),usable=len(values),B_down=sum(x<0 for x in values),
                    B_mean=sum(values)/len(values) if values else None))
    save("common_means.csv",common_means)
    save("timing.csv",timing)
    save("sensitivity.csv",sensitivity)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--local-only",action="store_true")
    opts=cli.parse_args()
    EVIDENCE.mkdir(exist_ok=True)
    local()
    if not opts.local_only:
        collect_runs()
        aggregate()
