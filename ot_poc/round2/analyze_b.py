"""CPU remeasurement of cached vectors, including exact and first-order leakage changes."""
import argparse
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from measure import MAIN, evaluation_mask, reduce_mask, load, save_csv, read_csv
BG=(~reduce_mask(evaluation_mask()))[None]
FG=~BG


def dot(x,y):
    return float((x*y).sum(dtype=np.float64))


def size(x):
    return dot(x,x)**.5


def ler(x):
    return dot(x,x*BG)/dot(x,x)


def cosine(x,y):
    return dot(x,y)/max(size(x)*size(y),1.e-18)


def number(x):
    return float(np.mean(x))


def component(x, j, h):
    if j is None:
        return dict(r_perp="",r_parallel="",h_r_perp="",j_rotation="",change_ler_pp="")
    a=dot(x,j)/dot(x,x)
    p=j-a*x
    v=x+h*j
    return dict(r_perp=size(p)/size(x),r_parallel=a,h_r_perp=h*size(p)/size(x),
                j_rotation=size(v/size(v)-x/size(x)),change_ler_pp=100*(ler(v)-ler(x)))


def decomposition(x,y):
    # For equal norms the quadratic Taylor expression is an exact identity.
    l=ler(x)
    delta=y*(size(x)/size(y))-x
    g=(BG-l)*x
    return dict(delta_ratio=size(delta)/size(x),linear_pp=200*dot(g,delta)/dot(x,x),
                quadratic_pp=100*dot(delta,(BG-l)*delta)/dot(x,x),
                alignment=cosine(g,delta),fg_cos=cosine(x*FG,y*FG),bg_cos=cosine(x*BG,y*BG))


def diagnostic(d,jd,ju,h,l_for_u):
    # JU used the float32 value of L computed during the forward probe.
    l=ler(d)
    u=(BG-l)*d
    ju=ju+(l_for_u-l)*jd
    dj=dot(d,ju)
    uj=dot(u,jd)
    vjp=200*h*dj/dot(d,d)
    jvp=200*h*uj/dot(d,d)
    exact=100*(ler(d+h*jd)-l)
    return dict(d_JSu=dj,u_JSd=uj,vjp_first_pp=vjp,jvp_first_pp=jvp,
                jvp_actual_pp=exact,residual_pp=exact-jvp,sign_agree=int(vjp*jvp>0),
                gap_pp=abs(vjp-jvp),sym=abs(dj-uj)/(abs(dj)+abs(uj)+1e-12))


def evaluate(folder,partial=False):
    path=folder/"B"
    design=load(path/"design.json")
    rows,checks,ablation=[],[],[]
    for js in sorted(path.glob("s??_*.json")):
        info=load(js)
        i,offset,s=info["step"],info["offset"],info["sigma"]
        root=path/f"s{i:02}_{design['noise_offsets'][0]}.npz"
        with np.load(root) as base, np.load(js.with_suffix(".npz")) as other:
            bank={k:base[k].astype(np.float64) for k in ("B0","B2","JS0")}
            bank.update({k:other[k].astype(np.float64) for k in other.files})
        ref=bank["B0"]
        tag=dict(step=i,primary=int(i in MAIN),sigma=s,offset=offset)
        entries={
            "B0":("B0",None,0.,0.,0.), "B1":("B1",None,.01,0.,0.),
            "B2":("B2",None,0.,.01,0.),"B3":("B0","JS0",0.,0.,.03),
            "B4":("B0","JS0",0.,0.,.10),"B5":("B1","JS1",.01,0.,.10),
            "B6":("C01","JS01",.01,.01,.10),
            "C01":("C01",None,.01,.01,0.),"D01":("C01","JS01",.01,.01,.01),
            "C03":("C03",None,.03,.03,0.),"D03":("C03","JS03",.03,.03,.03)}
        if i in MAIN:
            entries.update(R03=("R03",None,.03,0.,0.),R05=("R05",None,.05,0.,0.),
                           C05=("C05",None,.05,.05,0.),D05=("C05","JS05",.05,.05,.05))
        ls={}
        for name,(origin,jskey,tn,td,tj) in entries.items():
            c=bank[origin]
            h=tj*s*s
            j=bank.get(jskey)
            y=c if j is None else c+h*j
            ls[name]=ler(y)
            if not tn and offset!=design["noise_offsets"][0]:
                continue  # No pseudoreplication of deterministic arms.
            stats=dict(**tag,arm=name,tn=tn,td=td,tj=tj,ler=ls[name],target=1-ls[name],
                       rel_fs_pp=100*(ls[name]-ls["B0"]),cos_fs=cosine(y,ref),raw_norm=size(y)/size(ref),
                       z_rel=(2*tn)**.5*s*info["noise_ratio"],drift_rel=td*s*s*info["score_ratio"])
            stats.update(component(c,j,h))
            stats.update(decomposition(ref,y))
            rows.append(stats)
        for fd,suffix in ((.01,""),(.02,"x2")):
            jp=diagnostic(bank["C03"],bank["JS03"+suffix],bank["JU03"+suffix],.03*s*s,info["ler_u"])
            checks.append(dict(**tag,fd=fd,**jp))
        if i in MAIN:
            for tau,ra,la,ot in ((.01,"B1","C01","D01"),(.03,"R03","C03","D03"),(.05,"R05","C05","D05")):
                ablation.append(dict(**tag,tau=tau,fs=ls["B0"],random=ls[ra],langevin=ls[la],ot=ls[ot],
                    random_pp=100*(ls[ra]-ls["B0"]),drift_pp=100*(ls[la]-ls[ra]),
                    jac_pp=100*(ls[ot]-ls[la]),total_pp=100*(ls[ot]-ls["B0"])))
    for arm in ("B0","B1","B2","B3","B4","B5","B6","D03"):
        a=[r for r in rows if r["arm"]==arm and r["primary"]]
        if a:
            print(arm,len(a),"LER% cos perp rotation% diff_pp",*(round(np.mean(t),6) if t else "-" for t in
               [[r[c]*factor for r in a if r[c]!=""] for c,factor in
                [("ler",100),("cos_fs",1),("r_perp",1),("j_rotation",100),("rel_fs_pp",1)]]))
    for fd in (.01,.02):
        a=[r for r in checks if r["primary"] and r["fd"]==fd]
        if a:
            print("J",fd,len(a),"sign_same",sum(r["sign_agree"] for r in a),"vjp jvp actual",
                  *(round(number([r[c] for r in a]),6) for c in ("vjp_first_pp","jvp_first_pp","jvp_actual_pp")))
    if partial:
        return
    assert len(checks)==2*(len(design["steps"])+len(MAIN)*(len(design["noise_offsets"])-1))
    for name,data in (("vectors",rows),("bilinear",checks),("components",ablation)):
        save_csv(path/f"{name}.csv",data)
    fields=("ler","target","cos_fs","raw_norm","rel_fs_pp","r_perp","r_parallel",
            "h_r_perp","j_rotation","change_ler_pp","z_rel","drift_rel","linear_pp","quadratic_pp",
            "fg_cos","bg_cos")
    out=[]
    for arm in sorted({r["arm"] for r in rows}):
        a=[r for r in rows if r["primary"] and r["arm"]==arm]
        if not a:
            continue
        for seed in ["mean"]+sorted({r["offset"] for r in a}):
            subset=[r for r in a if seed=="mean" or r["offset"]==seed]
            out.append(dict(arm=arm,offset=seed,n=len(subset),**{
                c:number([r[c] for r in subset]) if subset[0][c]!="" else "" for c in fields}))
    save_csv(path/"means.csv",out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/"data")
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    evaluate(args.out,args.partial)
