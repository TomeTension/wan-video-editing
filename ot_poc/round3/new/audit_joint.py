"""第三轮默认 Joint 的离线复核。仅依赖 NumPy，无模型前向。
python audit_joint.py --report
python audit_joint.py --run ot_poc/joint --out joint_audit.json

--report 使用附件表中的舍入值，只给出界。--run 读取已有 candidates.csv，
如有 calls.json、calls.npz、adaptive.json 还会重建预览、分解两种投影的残差，
沿既有 FS 轨迹计算 PT 和直接投影的距离。它无法推断采纳候选后的最终视频。
输出中的 ratio 为比值，pct 为百分数，pp 为百分点，均非显著性检验。
"""
import argparse, csv, json, math
from pathlib import Path
import numpy as np


def norm(x):
    return float(np.sqrt((x*x).sum(dtype=np.float64)))


def unit(x):
    n=norm(x)
    if n<1e-12 or not math.isfinite(n):
        raise ValueError("零向量或非法数值，无法归一化")
    return x/n


def dot(x,y):
    return float((x*y).sum(dtype=np.float64))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def summary(i,cosine,ra,rg,fit,M,drop_pp):
    d=drop_pp/100.
    a=abs(cosine*(ra-1.))
    # 背景能量比 B_C/B_F=M²(1-d/L)，取 L=1 得到保守单侧界。
    # 当 d<0 时，L 还受 L+d_abs<=1 限制，取 1 仍是真下界。
    ans=dict(step=int(i),response_drop_pp=drop_pp,matched_total_energy_ratio=M*M,
             raw_total_energy_ratio=(M*min(1.,ra,rg))**2,
             anchor_error_over_r=a,
             predicted_orthogonal_residual_energy_pct=100*(1.-(a/fit)**2) if fit>0 else None,
             matched_bg_ratio_bound=M*M*(1.-d),
             bound_type="upper" if d>=0 else "lower")
    if M>1 and d>0:
        ans["matched_bg_decreases_if_baseline_response_ler_below"]=M*M*d/(M*M-1)
    return ans


def report():
    rows=[(4,.694,1.00754,.97441,.2429,1.01078,2.582),
          (5,.510,1.00360,.96038,.3982,1.01994,1.287),
          (11,.108,1.01915,.94955,.5741,1.04321,-.121)]
    risk=1.-.4993/.8661
    k=math.sqrt((.2*risk/.05104)**2-1.)
    b=.04699
    w=1.-k*b
    return dict(source="Rounded values in README(3).md, uncommitted previews only",
                candidates=[summary(*row) for row in rows],
                step4_estimate=dict(k=k,w=w,b=b,scale=math.hypot(w,b),
                                    angle_deg=math.degrees(math.atan2(b,w))))


def candidates(folder):
    results={}
    with (folder/"candidates.csv").open(encoding="utf-8-sig",newline="") as f:
        for rec in csv.DictReader(f):
            def v(name):
                return float(rec[name])
            i=int(rec["step"])
            row=summary(i,v("anchor_cos"),v("anchor_ratio"),v("guard_ratio"),
                        v("fit_error"),v("matched_rms_ratio"),v("response_drop_pp"))
            L=v("response_ler_before")
            C=v("response_ler_proposed")
            if not 0<L<=1 or not 0<=C<=1:
                raise ValueError("需要 0 到 1 的响应 LER，且基准车外能量非零")
            row.update(baseline_response_ler=L,candidate_response_ler=C,
                       matched_bg_energy_change_pct=100*(row["matched_total_energy_ratio"]*C/L-1.),
                       raw_bg_energy_change_pct=100*(row["raw_total_energy_ratio"]*C/L-1.),
                       angle_deg=v("candidate_angle_deg"),scale=v("candidate_scale"),
                       proposal_vs_expected=v("proposal_vs_expected"))
            results[i]=row
    return results


def bf16(x):
    # 与 analyze.py 一致，对有限 FP32 数值使用 round-to-nearest, ties-to-even。
    a=np.ascontiguousarray(x,dtype=np.float32).view(np.uint32)
    return ((a+np.uint32(0x7fff)+((a>>16)&1)) & np.uint32(0xffff0000)).view(np.float32).astype(float)


def residual(calls,row,sigma,delta,anchor):
    if [c for c,x,v in calls]!=[3,3,2,3,3]:
        raise ValueError("只支持第三轮完整预览的调用顺序 [3,3,2,3,3]")
    w,b=float(row["proposal_w"]),float(row["proposal_b"])
    states=[calls[j][1] for j in (0,1,3,4)]
    f=[(calls[j][1]-np.float32(sigma)*calls[j][2]).astype(float) for j in (0,1,3,4)]
    def err(h):
        v0,vf,vq,vc=h
        return (vc-v0)-w*(vf-v0)-(b/delta)*(vq-vf)
    r=f[1]-f[0]
    e=err(f)
    g=unit((calls[0][2]-calls[2][2]).astype(float))
    vec=g-dot(g,anchor)*anchor
    basis=[anchor]+([unit(vec)] if norm(vec)>1e-8 else [])
    def outside(vectors):
        if norm(e)<1e-15:
            return None
        return 100*max(0.,1.-sum(dot(e,q)**2 for q in vectors)/norm(e)**2)
    y=[x.astype(float) for x in states]
    move=norm(y[3]-y[1])
    return dict(fit_error_rebuilt=norm(e)/norm(r),
                residual_outside_anchor_pct=outside([anchor]),
                residual_outside_both_readouts_pct=outside(basis),
                readout_rank=len(basis),coefficients_0_F_Q=[1-w,w-b/delta,b/delta],
                angular_probe_fraction=b/delta,
                input_secant_error_over_move=norm(err(y))/move if move>0 else None,
                bf16_input_secant_error_over_move=norm(err([bf16(x) for x in states]))/move if move>0 else None)


def blocked(x,b):
    if b==0:
        return x.reshape(1,-1)
    n,c,t,h,w=x.shape
    if n!=1 or h%b or w%b:
        raise ValueError("latent 形状与 --block 不兼容")
    return x.reshape(c,t,h//b,b,w//b,b).transpose(1,2,4,0,3,5).reshape(-1,c*b*b)


def proj(x,n):
    return x-(n*x).sum(axis=-1,keepdims=True)*n


def transport(data,b):
    # 和 wan_transport.py 的无向法线短弧公式相同。只诊断原轨迹，不改变采样。
    h=last=fixed=None
    rows=[]
    for i,(x,white,d,sigma) in enumerate(data):
        n=blocked(x+(1.-sigma)*white,b)
        lengths=np.sqrt((n*n).sum(axis=-1,keepdims=True))
        if lengths.min()<1e-8:
            return dict(stop=i,reason="degenerate_normal",rows=rows)
        n=n/lengths
        e=proj(blocked(unit(d),b),n)
        if norm(e)<.05 and i<2:
            return dict(stop=i,reason="weak_anchor",rows=rows)
        if i==0:
            h=unit(e)
        else:
            c=(last*n).sum(axis=-1,keepdims=True)
            m=np.where(c<0.,-n,n)
            moved=h-((h*m).sum(axis=-1,keepdims=True)/(1.+abs(c)))*(last+m)
            moved=unit(proj(moved,n))
            if i==1:
                if dot(moved,unit(e))<=.05:
                    return dict(stop=1,reason="unstable_anchor",rows=rows)
                h=fixed=unit(moved+unit(e))
            else:
                direct=proj(fixed,n)
                rows.append(dict(step=i,step_move=norm(moved-h),vs_frozen_l2=norm(moved-fixed),
                                 vs_project_l2=norm(moved-unit(direct)) if norm(direct)>1e-10 else None,
                                 current_vs_parallel=dot(unit(e),moved) if norm(e)>.05 else None))
                h=moved
        last=n
    return dict(rows=rows)


def audit(folder):
    output=candidates(folder)
    result=dict(source="Archived candidate values. Negative energy change indicates less background energy.",
                candidates=list(output.values()))
    req=["adaptive.json","calls.json","calls.npz"]
    if not all((folder/s).exists() for s in req):
        result["notice"]="Only candidates.csv used. Supply adaptive.json and the calls files for diagnostics."
        return result
    doc=read(folder/"adaptive.json")
    if doc["accepted"]!=0 or doc["settings"].get("fast",False):
        raise ValueError("轨迹复核仅适用于第三轮零采纳的完整 Joint")
    buckets=[[] for _ in doc["steps"]]
    with np.load(folder/"calls.npz",allow_pickle=False) as src:
        for j in read(folder/"calls.json")["calls"]:
            idx=j["n"]
            buckets[j["step"]].append((j["condition"],src[f"x{idx}"],src[f"v{idx}"]))
    traj=[]
    for i,call in enumerate(buckets):
        if [c for c,x,v in call[-2:]]!=[1,2] or not np.array_equal(call[-1][1],call[-2][1]):
            raise ValueError(f"第 {i} 步缺少同状态的主分支")
        _,x,red=call[-1]
        white,=[v for c,y,v in call if c==3 and np.array_equal(x,y)]
        traj.append((x.astype(float),white.astype(float),(red-white).astype(float),
                     float(doc["input"]["sigmas"][i])))
    anchor=-unit(unit(traj[0][2])+unit(traj[1][2]))
    for i,record in output.items():
        more=residual(buckets[i+1][:-2],doc["steps"][i],traj[i+1][3],doc["settings"]["radius"],anchor)
        if abs(more["fit_error_rebuilt"]-doc["steps"][i]["fit_error"])>1.e-4:
            raise ValueError(f"第 {i} 步的拟合误差与原日志不匹配")
        record.update(more)
    result["pt_global"]=transport(traj,0)
    result["pt_block"]=transport(traj,int(doc["settings"]["block"]))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    src=p.add_mutually_exclusive_group(required=True)
    src.add_argument("--report",action="store_true")
    src.add_argument("--run",type=Path)
    p.add_argument("--out",type=Path,help="写入新的 JSON 文件，不覆盖已有文件")
    args=p.parse_args()
    res=report() if args.report else audit(args.run)
    text=json.dumps(res,ensure_ascii=False,allow_nan=False,indent=2)
    if args.out:
        with args.out.open("x",encoding="utf-8") as f:
            f.write(text+"\n")
    else:
        print(text)
