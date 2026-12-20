"""Use lossless uncomposited decoder arrays and the first-round ROI for both A and C."""
import argparse
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent
sys.path.insert(0,str(PARENT))
from measure import measure, evaluation_mask, red, load, save_csv


def sources(folder):
    a=folder/"A"
    grid=load(a/"grid.json")
    for key,(base,eta,first,last,orig) in grid.items():
        file=PARENT/"run"/orig if orig else a/key
        yield key, file, dict(base=base,eta=eta,first=first,last=last,from_round1=orig or "")
    for js in sorted(a.glob("T*.json")):
        rec=load(js)
        yield js.stem,js.with_suffix(""),dict(base="white",eta=rec["eta"],first=0,last=19,from_round1="")


def extra(x,y,mask):
    diff=red(y.astype(float)/255)-red(x.astype(float)/255)
    rgb=y[mask].astype(float)/255
    # Two additional background boundaries to detect sensitivity to the outline.
    out=dict(red_pixels=float(np.mean((rgb[:,0]>.92)&(red(rgb)>.5))))
    for k in (4,8):
        fg=ndi.maximum_filter(mask,size=(1,2*k+1,2*k+1))
        out[f"bg_red_abs_pad{k}"]=np.abs(diff[~fg]).mean()
    return out


def metrics(path,src,mask):
    y=np.load(path.with_suffix(".npy"))
    rec=load(path.with_suffix(".json"))
    result,series=measure(src,y,mask)
    out=dict(**result,**extra(src,y,mask),seconds=rec["seconds"],nfe=rec["nfe"])
    return out,series


def a_report(folder,src,mask):
    rows=[]
    frames=[]
    for name,path,options in sources(folder):
        data,series=metrics(path,src,mask)
        rows.append(dict(id=name,**options,**data))
        frames.extend(dict(id=name,frame=i,red_gain=v) for i,v in enumerate(series))
    keys={r["id"]:r for r in rows}
    for r in rows:
        base=keys["W0" if r["base"]=="white" else "N0"]["red_gain"]
        r.update(gain_vs_base=r["red_gain"]-base,
                 range_fraction=(r["red_gain"]-keys["W0"]["red_gain"])/(keys["A5"]["red_gain"]-keys["W0"]["red_gain"]))
        print(r["id"],r["eta"],*(round(r[c],6) for c in ("red_gain","gain_vs_base","range_fraction","bg_psnr","red_pixels")))
    save_csv(folder/"A"/"videos.csv",rows)
    save_csv(folder/"A"/"frames.csv",frames)


def c_report(folder,src,mask,partial=False):
    c=folder/"C"
    design=load(c/"design.json")
    rows,frames=[],[]
    for seed in sorted(set(k[0] for k in design["pairs"])):
        offsets=[o for s,o in design["pairs"] if seed==s]
        for offset in offsets:
            for arm,(n,d,j) in design["arms"].items():
                actual=offset if n else 0
                if not n and offset!=offsets[0]:
                    continue
                label=f"{seed}_{actual}_{arm}"
                if partial and not (c/(label+".json")).exists():
                    continue
                out,series=metrics(c/label,src,mask)
                rows.append(dict(id=label,initial=seed,xi=actual,method=arm,eta=design["eta"],tn=n,td=d,tj=j,**out))
                frames.extend(dict(id=label,frame=i,red_gain=v) for i,v in enumerate(series))
    if not rows:
        return
    for r in rows:
        print(r["id"],*(round(r[c],6) for c in ("red_gain","bg_psnr","bg_ssim","bg_mae","color_leak","flicker","bg_red_abs")))
    if partial:
        return
    save_csv(c/"videos.csv",rows)
    save_csv(c/"frames.csv",frames)
    pairs=[]
    for seed,offset in design["pairs"]:
        data={r["method"]:r for r in rows if r["initial"]==seed and r["xi"] in (0,offset)}
        assert len(data)==len(design["arms"])
        for a,b in (("FS","Random"),("FS","Jacobian"),("FS","RandomJ"),("FS","FullOT"),
                    ("Random","RandomJ"),("RandomJ","FullOT"),("Random","FullOT")):
            x,y=data[a],data[b]
            ratio=lambda m: 100*(y[m]/x[m]-1)
            pairs.append(dict(initial=seed,xi=offset,reference=a,test=b,
                gain_change_pct=ratio("red_gain"),within10=int(abs(ratio("red_gain"))<=10 and min(x["red_gain"],y["red_gain"])>0),
                psnr_delta_db=y["bg_psnr"]-x["bg_psnr"],mae_change_pct=ratio("bg_mae"),ssim_delta=y["bg_ssim"]-x["bg_ssim"],
                leak_change_pct=ratio("color_leak"),flicker_change_pct=ratio("flicker"),abs_bg_change_pct=ratio("bg_red_abs"),
                abs_bg_pad4_change_pct=ratio("bg_red_abs_pad4"),abs_bg_pad8_change_pct=ratio("bg_red_abs_pad8")))
    save_csv(c/"pairs.csv",pairs)
    # Additional comparison when changing the initial noise also changes the scene.
    controls={42:PARENT/"run/white_prompt.npy",43:folder/"control43/white.npy"}
    if all(path.exists() for path in controls.values()):
        vswhite=[]
        for seed,ref in controls.items():
            white=np.load(ref)
            for r in rows:
                if r["initial"]==seed:
                    out,_=measure(white,np.load(c/(r["id"]+".npy")),mask)
                    vswhite.append(dict(id=r["id"],reference=f"white_{seed}",**out))
        save_csv(c/"vs_white.csv",vswhite)
        baseline,_=measure(src,np.load(controls[43]),mask)
        save_csv(folder/"control43"/"vs_source.csv",[dict(id="white_43",**baseline)])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/"data")
    p.add_argument("--only",choices=["A","C"])
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    src=np.load(PARENT/"input/car.npy")
    mask=evaluation_mask()
    if args.only!="C":
        a_report(args.out,src,mask)
    if args.only!="A":
        c_report(args.out,src,mask,args.partial)
