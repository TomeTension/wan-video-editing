"""All frozen arms vs both references. Missing or failed pairs stay visible."""
import argparse
import hashlib
import numpy as np
from archive import HERE,load,save_csv,sha,write
from analyze import score

RULE=load(HERE/"protocol.json")
ROOT=HERE/"validation"


def sensitivity():
    """Post-hoc reporting only. Never modify membership of the primary comparison."""
    from archive import read_csv
    raw={(r["scene"],r["arm"]):float(r["red_gain"]) for r in read_csv(ROOT/"videos.csv")
         if r["reference"]=="source"}
    pairs=read_csv(ROOT/"pairs.csv")
    results=[]
    for k in ("mask","fixed","stop","transfer"):
        eligible=[r for r in pairs if r["arm"]==k and r["reference"]=="source" and
                  r["full_success"]==r["arm_success"]=="True"]
        for criterion in ("net","source"):
            for tol in (.01,.03,.05,.10):
                kept=[]
                for row in eligible:
                    name=row["scene"]
                    ratio=float(row["net_ratio"]) if criterion=="net" else raw[name,k]/raw[name,"T2"]
                    if abs(ratio-1)<=tol: kept.append(row)
                results.append(dict(arm=k,criterion=criterion,tolerance=tol,all_scenes=len(RULE["inputs"]),
                    eligible=len(eligible),matched=len(kept),scenes=" ".join(r["scene"] for r in kept),
                    B_change_mean=np.mean([float(r["B_change"]) for r in kept]) if kept else None))
    save_csv(ROOT/"sensitivity.csv",results)


def main(partial=False,transfer=True):
    keys_all=RULE["arms"]+(["transfer"] if transfer else [])
    rows,summary,comparisons,frames=[],[],[],[]
    for name,kind in zip(RULE["inputs"],RULE["group"]):
        folder=ROOT/name
        arms=folder/"arms"
        if partial and not (arms/"trace.json").exists(): continue
        doc=load(arms/"trace.json")
        additional=load(arms/"transfer.json") if transfer else None
        if transfer:
            assert all(additional[k]==doc[k] for k in ("noise","source","control"))
            doc["arms"]["transfer"]={k:additional[k] for k in ("standalone","new_calls","alias","rgb")}
        src=np.load(folder/"src.npy")
        m=np.load(folder/"roi.npy")
        assert doc["protocol"]==sha(HERE/"protocol.json")
        assert doc["source"]==hashlib.sha256(src.tobytes()).hexdigest()
        videos={k:np.load(arms/(k+".npy")) for k in keys_all}
        assert all(doc["arms"][k]["rgb"]==hashlib.sha256(v.tobytes()).hexdigest() for k,v in videos.items())
        head=dict(scene=name,kind=kind,event=doc["event"],fallback=doc["fallback"],overlap=doc["overlap"])
        scores={}
        for ref,reference in (("source",src),("white",videos["W0"])):
            table={}
            for k,v in videos.items():
                result,series=score(reference,v,m)
                table[k]=result
                frames.extend(dict(scene=name,reference=ref,arm=k,frame=i,red_gain=g) for i,g in enumerate(series))
                rows.append(dict(**head,reference=ref,arm=k,**doc["arms"][k],**result))
            scores[ref]=table
        source=scores["source"]
        full=source["T2"]
        weak=source["W0"]["bg_psnr"]<RULE["weak_source_reconstruction_dB"]
        net={k:r["red_gain"]-source["W0"]["red_gain"] for k,r in source.items()}
        ok={k:g>=RULE["minimum_net_gain"] and source[k]["red_gain"]>0 for k,g in net.items()}
        session=dict(**head,threshold=doc["threshold"],roi_fraction=m.mean(),W0_psnr=source["W0"]["bg_psnr"],
            W0_ssim=source["W0"]["bg_ssim"],weak_reconstruction=weak,net_full=net["T2"],full_success=ok["T2"],
            new_calls=doc["total_calls"],seconds=doc["seconds"],source_hash=doc["source"],
            roi_hash=sha(folder/"roi.npy"),noise_hash=doc["noise"])
        if transfer:
            session.update(transfer_calls=additional["new_calls"],transfer_seconds=additional["seconds"])
        for k in keys_all[2:]:
            ratio=net[k]/net["T2"] if ok["T2"] else None
            match=ok[k] and ok["T2"] and abs(ratio-1)<=RULE["match_tolerance_net"]
            valid=match and not weak
            table=source[k]
            session.update({k+"_net":net[k],k+"_success":ok[k],k+"_match":match,k+"_usable":valid})
            for ref,bank in scores.items():
                keys=("red_gain","bg_red_abs","bg_mae","bg_psnr","bg_ssim","flicker","bg_red_sq")
                diffs={col:bank[k][col]-bank["T2"][col] for col in keys}
                comparisons.append(dict(**head,reference=ref,arm=k,full_success=ok["T2"],arm_success=ok[k],
                    weak_reconstruction=weak,net_ratio=ratio,match=match,usable=valid,**diffs,
                    B_change=bank[k]["bg_red_abs"]/bank["T2"]["bg_red_abs"]-1,
                    pareto_R_B=not any(r["red_gain"]>=bank[k]["red_gain"] and r["bg_red_abs"]<=bank[k]["bg_red_abs"]
                        and (r["red_gain"]>bank[k]["red_gain"] or r["bg_red_abs"]<bank[k]["bg_red_abs"]) for r in bank.values())))
        summary.append(session)
        print(name,doc["event"],"nfe",doc["total_calls"],"W0",round(session["W0_psnr"],3),
              "net",*[round(net[k],5) for k in keys_all[1:]],"matched",
              [k for k in keys_all[2:] if session[k+"_match"]],flush=True)
    if partial: return
    for name,values in (("videos",rows),("pairs",comparisons),("frames",frames),("sources",summary)):
        save_csv(ROOT/(name+".csv"),values)
    counts=dict(inputs=len(summary),new_calls=sum(r["new_calls"] for r in summary),
        seconds=sum(r["seconds"] for r in summary),source_generation_calls=sum(
            load(ROOT/r["scene"]/"input.json").get("condition_calls",0) for r in summary),
        no_event=sum(r["event"] is None for r in summary),fallback=sum(r["fallback"] for r in summary))
    if transfer:
        counts.update(transfer_calls=sum(r["transfer_calls"] for r in summary),
            transfer_seconds=sum(r["transfer_seconds"] for r in summary))
    for key in ("weak_reconstruction","full_success",*[k+"_"+field for k in keys_all[2:]
                                                        for field in ("success","match","usable")]):
        counts[key]=sum(bool(r[key]) for r in summary)
    write(ROOT/"summary.json",counts)
    if transfer: sensitivity()
    print(counts)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--partial",action="store_true")
    p.add_argument("--sensitivity-only",action="store_true")
    opts=p.parse_args()
    if opts.sensitivity_only: sensitivity()
    else: main(opts.partial,not opts.partial)
