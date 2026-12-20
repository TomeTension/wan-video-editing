"""Endpoint analysis, without interpolation between edits or compressed videos."""
import argparse
from pathlib import Path
import sys
import numpy as np
from archive import (POC,HERE,BASE,WHITE,SOURCE,A3,load,evaluation_mask,read_csv,save_csv,sha,write,chroma)
from measure import measure
sys.path.append(str(POC/"round2"))
from analyze_videos import extra

DATA=HERE/"data"
TOL=0.05
FACTORS={2.8125:("W0","early","late","T2"),5.:("W0","strong","A4","A5")}
OLD=dict(W0=WHITE,T2=BASE,A3=A3,A4=POC/"round2/data/A/A4.npy",A5=POC/"run/red_prompt.npy",
         T1=POC/"round2/data/A/T1.npy",A8=POC/"round2/data/A/A8.npy")
PAIRS=(("e2.6875_l2.8125","e2.9375_l2.8125"),("e2.8125_l2.6875","e2.8125_l2.9375"))


def files(data):
    return {**OLD,**{f.stem:f.with_suffix(".npy") for f in sorted((data/"arms").glob("*.json")) if f.stem!="prefix"}}


def score(ref,y,mask):
    result,per=measure(ref,y,mask)
    result.update(extra(ref,y,mask),bg_red_sq=np.mean((chroma(y)-chroma(ref))[~mask]**2))
    if np.array_equal(ref,y):
        result.update(bg_psnr=None,color_leak=None,relative_flicker=None)
    return result,per


def factorial(rows,table,ref):
    for eta,keys in FACTORS.items():
        for name in table["T2"]:
            a,b,c,d=(table[k][name] for k in keys)
            rows.append(dict(reference=ref,eta=eta,metric=name,m00=a,m10=b,m01=c,m11=d,
                early_alone=b-a if a is not None else None,early_given_late=d-c,
                late_alone=c-a if a is not None else None,late_given_early=d-b,
                interaction=d-b-c+a if a is not None else None,
                retention=(b-a)/(d-a) if name=="red_gain" and d-a>1e-6 else None,
                step4_then_stop=table["through4"][name]-b if eta==2.8125 else None))


def reverse(rows,table,ref):
    for name,z in table["T2"].items():
        for radius,plus,minus in [(1.,"A3","reverse"),(.5,"plusHalf","minusHalf")]:
            if plus not in table or minus not in table: continue
            p,m=table[plus][name],table[minus][name]
            rows.append(dict(reference=ref,radius=radius,metric=name,negative=m,zero=z,positive=p,
                minus_vs_zero=m-z,plus_vs_zero=p-z,odd=(p-m)/2,even=(p+m)/2-z))


def secants(rows,table,ref):
    if any(k not in table for pair in PAIRS for k in pair): return
    def gradient(name):
        return [(table[hi][name]-table[lo][name])/.25 for lo,hi in PAIRS]
    re,rl=gradient("red_gain")
    for name,z in table["T2"].items():
        be,bl=gradient(name)
        rows.append(dict(reference=ref,metric=name,delta=.125,early=be,late=bl,
            early_left=(z-table[PAIRS[0][0]][name])/.125,early_right=(table[PAIRS[0][1]][name]-z)/.125,
            late_left=(z-table[PAIRS[1][0]][name])/.125,late_right=(table[PAIRS[1][1]][name]-z)/.125,
            early_per_late=-rl/re if abs(re)>1e-6 else None,
            compensated_late=bl-rl/re*be if abs(re)>1e-6 else None))


def compare(rows,table,ref):
    for target in ("T2","A5"):
        base=table[target]
        net=base["red_gain"]-table["W0"]["red_gain"]
        for key,row in table.items():
            if key=="W0": continue
            gain=row["red_gain"]
            diff=gain-base["red_gain"]
            dominates=lambda p: p["red_gain"]>=gain and p["bg_red_abs"]<=row["bg_red_abs"] and (
                p["red_gain"]>gain or p["bg_red_abs"]<row["bg_red_abs"])
            rows.append(dict(reference=ref,target=target,arm=key,red_diff=diff,net_ratio=1+diff/net,
                relative_gap=abs(diff/net),match=abs(diff/net)<=TOL,
                pareto_R_B=not any(dominates(p) for p in table.values()),
                pareto_in_band=(not any(dominates(p) for p in table.values()
                    if abs(p["red_gain"]-base["red_gain"])<=TOL*net)) if abs(diff/net)<=TOL else None,
                **{k:row[k]-base[k] for k in ("bg_red_abs","bg_red_abs_pad4","bg_red_abs_pad8",
                    "bg_red_sq","bg_mae","bg_psnr","bg_ssim","flicker","relative_flicker","red_pixels")},
                B_change=row["bg_red_abs"]/base["bg_red_abs"]-1))


def main(folder):
    mask=evaluation_mask()
    clips=files(folder)
    previous={r["id"]:r for r in read_csv(POC/"round2/data/A/videos.csv")}
    videos,frames,effects,odd,pairs,local,manifest=[],[],[],[],[],[],[]
    for ref,src in [("source",SOURCE),("white",WHITE)]:
        table={}
        x=np.load(src)
        for key,path in clips.items():
            y=np.load(path)
            assert y.shape==x.shape and y.dtype==np.uint8
            if key in OLD:
                nfe,seconds,full=0,None,60 if key=="A3" else int(previous[key]["nfe"])
            else:
                doc=load(path.with_suffix(".json"))
                nfe,seconds=doc["nfe"],doc["seconds"]
                full=60 if "lam" in doc else nfe
            if ref=="source":
                manifest.append(dict(arm=key,source=str(path.relative_to(POC)).replace("\\","/"),
                    sha256=sha(path),new_calls=nfe,fixed_policy_calls=full,seconds=seconds))
            result,frame=score(x,y,mask)
            table[key]=result
            if ref=="source" and key in OLD and key!="A3":
                assert all(abs(float(previous[key][k])-v)<1e-9 for k,v in result.items() if k in previous[key])
            videos.append(dict(reference=ref,arm=key,**result))
            frames.extend(dict(reference=ref,arm=key,frame=i,red_gain=g) for i,g in enumerate(frame))
        factorial(effects,table,ref)
        reverse(odd,table,ref)
        secants(local,table,ref)
        compare(pairs,table,ref)
    for name,rows in [("videos",videos),("frames",frames),("factorial",effects),("reverse",odd),
                      ("pairs",pairs),("secants",local),("manifest",manifest)]:
        if rows: save_csv(folder/(name+".csv"),rows)
    summary=dict(n_new=len(clips)-len(OLD),reused=len(OLD),match_tolerance=TOL,
        new_video_calls=sum(r["new_calls"] for r in manifest),seconds=sum(r["seconds"] or 0 for r in manifest),
        source_sha256=sha(SOURCE),source_count=1)
    write(folder/"summary.json",summary)
    print(summary)
    for r in pairs:
        if r["reference"]=="source" and r["match"]:
            print(r["target"],r["arm"],*[round(r[k],7) for k in ("net_ratio","B_change","bg_mae","bg_psnr","bg_ssim","flicker")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=DATA)
    main(p.parse_args().out)
