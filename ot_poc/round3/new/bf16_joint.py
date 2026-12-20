"""BF16 Joint 单方向割线实验。放在含 ot_poc/ 和 wan_adaptive.py 的项目根目录。
  python bf16_joint.py --self-test
  python bf16_joint.py --archive ot_poc/joint --input-only --steps 4 5 11
  python bf16_joint.py --archive ot_poc/joint --steps 4 --method both --run ot_poc/bf16_check
  python bf16_joint.py --live --method grid --budget 1 --run ot_poc/bf16_live
默认 archive / live 只测试 grid。both 仅用于对照。所有 --run 都要用新目录。
--input-only 和 --self-test 只需 NumPy。模型前向继续调用原 Wan.v 的 BF16 路径。
离线复核固定原 y_C，仅用 y_C 的坐标选择探针，预测完成才读取 v_C 做检验。
live 复用第三轮 plan / assess 及第一波触发规则，不修改任何原文件。
"""
import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time
import numpy as np


def dot(x, y):
    if isinstance(x, np.ndarray):
        return float(np.sum(x*y, dtype=np.float64))
    return float((x*y).sum())


def norm(x):
    n=dot(x,x)
    if not math.isfinite(n):
        raise FloatingPointError("检测到非有限分量，停止比较")
    return math.sqrt(max(0., n))


def unit(x):
    n = norm(x)
    if n < 1.e-12 or not math.isfinite(n):
        raise ValueError("方向过小或无效")
    return x/n


def ratio(x, y):
    return x/y if y>1.e-12 else None


def quant(x):
    # 在真机上用与 Wan.v 相同的转换，再还原 FP32 以精确表示格点。
    if isinstance(x, np.ndarray):
        a = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
        b = a+np.uint32(0x7fff)+((a>>16)&1)
        return (b & np.uint32(0xffff0000)).view(np.float32)
    return x.bfloat16().float()


def equal(x,y):
    return bool((x==y).all())


def names(method):
    return ("ray","grid") if method=="both" else (method,)


def stencil(yf, yc, name):
    """候选值是留出点。ray 测量真实状态坐标的外推，grid 测量实际送进网络的坐标。"""
    qf,qc=quant(yf),quant(yc)
    if name=="ray":
        qm=quant(yc+(yc-yf))
    elif name=="grid":
        qm=quant(qc+(qc-qf))
    else:
        raise ValueError(name)
    d=qc-qf
    dy=yc-yf
    key="ok"
    if equal(qf,qc):
        key="no_bf16_move"
    elif equal(qm,qc) or equal(qm,qf):
        key="probe_collides"
    stats=dict(status=key, input_distortion=ratio(norm(d-dy),norm(dy)),
               midpoint_defect=ratio(norm(.5*(qm-qf)-d),norm(d)),
               probe_distance_ratio=ratio(norm(qm-qf),norm(d)),
               off_physical_ray=ratio(norm(qm-(yc+dy)),norm(dy)))
    return qm,stats


def predict(yf,yc,vf,r,s,eval_white,method):
    """返回相对于同一零注入基准的响应。此函数没有真实 v_C 参数。"""
    qm,stats=stencil(yf,yc,method)
    if stats["status"]!="ok":
        # 量化碰撞使得独立检验失去意义，live 保留 FS。
        return None,stats
    vm=eval_white(qm)
    pred=r+(yc-yf)-(.5*s)*(vm-vf)
    return pred,stats


def group_weights(r, block, softness):
    batch,c,t,h,w=r.shape
    if batch!=1 or h%block or w%block:
        raise ValueError("仅支持单样本。block 需整除 latent 的高与宽。")
    shape=(1,c,t,h//block,block,w//block,block)
    z=r.reshape(shape)
    eps=max(1.e-12,softness*norm(r)/math.sqrt(math.prod(r.shape)))
    scales=((z*z).sum((1,4,6))/(c*block*block)+eps**2)**.5
    def energy(d):
        dz=d.reshape(shape)
        return float(((dz*dz).sum((1,4,6))/scales).sum())
    return energy


def updated_gram(r,t,pred,dw,b,block,softness):
    """只沿候选方向作最小 Frobenius 范数的割线修正。以原径向能量为归一化单位。"""
    ds=dw*dw+b*b
    if ds<1.e-14:
        return None
    residual=(pred-r)-(dw*r+b*t)
    j0=r+(dw/ds)*residual
    j1=t+(b/ds)*residual
    W=group_weights(r,block,softness)
    base=W(r)
    if base<1.e-14:
        return None
    cross=.25*(W(j0+j1)-W(j0-j1))/base
    return [[W(j0)/base,cross],[cross,W(j1)/base]]


def summarize(r, rc, pred, a, g, dw, b, block, softness):
    delta=rc-r
    guess=pred-r
    err=pred-rc
    wnorm=group_weights(r,block,softness)
    ds=dw*dw+b*b
    gt=ratio(wnorm(delta),ds)
    gp=ratio(wnorm(guess),ds)
    return dict(fit_error=ratio(norm(err),norm(r)),
                motion_error=ratio(norm(err),norm(delta)),
                motion_cos=ratio(dot(delta,guess),norm(delta)*norm(guess)),
                predicted_metric=gp,actual_metric=gt,metric_ratio=ratio(gp,gt) if gt is not None else None,
                anchor_prediction_error=ratio(abs(dot(a,err)),abs(dot(a,r))),
                guard_prediction_error=ratio(abs(dot(g,err)),abs(dot(g,r))))


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def archive_data(root,steps):
    doc=load_json(root/"adaptive.json")
    calls=load_json(root/"calls.json")["calls"]
    if doc["settings"].get("fast") or doc["settings"].get("mode")!="joint":
        raise ValueError("需要第三轮完整 Joint 的记录")
    buckets={i:[] for i in {0,1,*[s+1 for s in steps]}}
    with np.load(root/"calls.npz",allow_pickle=False) as arr:
        for call in calls:
            i=call["step"]
            if i not in buckets:
                continue
            idx=call["n"]
            buckets[i].append((call["condition"],arr[f"x{idx}"],arr[f"v{idx}"]))
    early=[]
    for i in (0,1):
        row=buckets[i]
        if [k[0] for k in row]!=[3,1,2]:
            raise ValueError("初始调用记录与第三轮不一致")
        early.append(unit(row[2][2]-row[0][2]))
    anchor=-unit(early[0]+early[1])
    data={}
    for i in steps:
        row=buckets[i+1]
        if [c for c,x,v in row]!=[3,3,2,3,3,1,2] or not equal(row[0][1],row[2][1]):
            raise ValueError(f"第 {i} 步没有完整的 5 次候选预览")
        data[i]=row[:5]
    return doc,anchor,data


def archive_eval(doc,anchor,data,method,wan=None,to_device=lambda x:x,check=False):
    cfg=doc["settings"]
    results=[]
    for i,bucket in data.items():
        row=doc["steps"][i]
        w,b=row["proposal_w"],row["proposal_b"]
        s=float(doc["input"]["sigmas"][i+1])
        y0,yf,yq,yc=[to_device(bucket[j][1]) for j in (0,1,3,4)]
        v0,vf,vq=[to_device(bucket[j][2]) for j in (0,1,3)]
        a=to_device(anchor)
        g=unit(v0-to_device(bucket[2][2]))
        f0=y0-s*v0
        ff=yf-s*vf
        r=ff-f0
        t=((yq-s*vq)-ff)/cfg["radius"]
        old=w*r+b*t
        info=dict(step=i,w=w,b=b)
        old_qerr=(quant(yc)-quant(y0))-w*(quant(yf)-quant(y0))-(b/cfg["radius"])*(quant(yq)-quant(yf))
        info["old_input_defect"]=ratio(norm(old_qerr),norm(quant(yc)-quant(yf)))
        preds={"old":old}
        if wan is not None and check:
            # 同设备复核缓存基础预测。额外 1 次前向，避免不同模型或设备造成假改善。
            test=wan.v(yf,i+1,3)
            if not equal(test,vf):
                raise RuntimeError(f"第 {i} 步的白车重放与存档不完全相同，请核对推理环境")
        for name in names(method):
            if wan is None:
                info[name]=stencil(yf,yc,name)[1]
            else:
                pred,stats=predict(yf,yc,vf,r,s,lambda y:wan.v(y,i+1,3),name)
                info[name]=stats
                if pred is not None:
                    preds[name]=pred
        for name,pred in preds.items():
            info.setdefault(name,{})["gram"]=updated_gram(r,t,pred,w-1.,b,cfg["block"],cfg["softness"])
        # 下面才使用真实候选输出。旧误差可用于核验存档调用顺序与小数位。
        rc=yc-s*to_device(bucket[4][2])-f0
        for name,pred in preds.items():
            metrics=summarize(r,rc,pred,a,g,w-1.,b,cfg["block"],cfg["softness"])
            info.setdefault(name,{}).update(metrics)
        if abs(info["old"]["fit_error"]-row["fit_error"])>1.e-4:
            raise ValueError("旧误差与原始日志不匹配，不能比较")
        results.append(info)
    return dict(source="fixed_round3_candidates",steps=results,
                new_nfe=0 if wan is None else wan.count, input_only=wan is None)


def probe(wan,x,i,v0,vf,q,mag,a,u,risk,opt,algo,method):
    sigma=float(wan.sigmas[i+1])
    ts=wan.sch.timesteps[i]
    def state(v):
        trial=copy.deepcopy(wan.sch)
        return trial.step(v,ts,x.clone(),return_dict=False)[0]
    def white(y):
        return wan.v(y,i+1,3)
    y0,yf=state(v0),state(vf)
    white0,whitef=white(y0),white(yf)
    f0=y0-sigma*white0
    ff=yf-sigma*whitef
    r=ff-f0
    g=algo.unit(white0-wan.v(y0,i+1,2))
    if g is None or norm(r)<1.e-10 or min(dot(a,r),dot(g,r))<=.05*norm(r):
        return vf,yf,whitef,dict(reason="ambiguous_readout")
    yq=state(vf+mag*opt.radius*q)
    t=(yq-sigma*white(yq)-ff)/opt.radius
    p,info=algo.plan(r,t,a,g,risk,opt)
    if p is None:
        return vf,yf,whitef,info
    w,b=p["w"],p["b"]
    vc=v0+mag*(w*u+b*q)
    yc=state(vc)
    # 所有方法的候选控制保持一致。新预测器独立于白车真实候选输出。
    if method=="old":
        pred=p["pred"]
    else:
        pred,st=predict(yf,yc,whitef,r,sigma,white,method)
        info["stencil"]=st
        if pred is None:
            return vf,yf,whitef,dict(info,reason=st["status"])
    info["updated_gram"]=updated_gram(r,t,pred,w-1.,b,opt.block,opt.softness)
    wc=white(yc)
    rc=yc-sigma*wc-f0
    info["old_prediction"]=summarize(r,rc,p["pred"],a,g,w-1,b,opt.block,opt.softness)
    info["new_prediction"]=summarize(r,rc,pred,a,g,w-1,b,opt.block,opt.softness)
    # 复用原 assess，保持总拟合误差 10%、投影 5%、能量与代价的门槛。
    ok,verdict=algo.assess(r,rc,a,g,dict(p,pred=pred),opt)
    info.update(verdict)
    if ok:
        return vc,yc,wc,info
    return vf,yf,whitef,info


def live(wan,cfg,algo,method,budget,device="cuda"):
    """沿用第三轮的前两步参考、覆盖率、候选与试探区间。重新核算新增探针预算。"""
    opt=algo.parser().parse_args([])
    opt.budget=budget
    start=wan.count
    wan.sch.set_timesteps(20,device=device)
    if len(wan.sch.timesteps)!=20:
        raise ValueError("当前实现沿用 20 步 UniPC")
    x=wan.x0.clone()
    cache=early=first=None
    reference=0.
    taken=set()
    logs=[]
    for i,ts in enumerate(wan.sch.timesteps):
        vw=wan.v(x,i,3) if cache is None else cache
        cache=None
        vn=wan.v(x,i,1)
        vr=wan.v(x,i,2)
        d=vr-vw
        u=algo.unit(d)
        v0=vn+cfg*(vw-vn)
        vf=v0+opt.eta*d
        v=vf
        size=algo.support(d,opt.block)
        expected=None
        row=dict(step=i,support=size,reason="fs",extra_nfe=0,accepted=False,scale=1.)
        if i==0:
            first=u
        elif i==1:
            reference=.5*(size+logs[0]["support"])
            if first is not None and u is not None and dot(first,u)>.05 and reference>algo.TINY:
                early=algo.unit(first+u)
        else:
            risk=max(0.,1.-opt.trigger*reference/size) if size>algo.TINY else 0.
            band=next((j for j,(lo,hi) in enumerate(algo.BANDS) if lo<=i<=hi),None)
            row["risk"]=risk
            if (early is not None and risk>0. and band is not None and band not in taken
                    and len(taken)<budget and 0.<wan.sigmas[i+1]<1.):
                q=algo.orthogonal(u,early)
                if q is not None:
                    taken.add(band)
                    before=wan.count
                    v,expected,cache,info=probe(wan,x,i,v0,vf,q,opt.eta*norm(d),-early,u,
                                               risk,opt,algo,method)
                    row.update(info)
                    row.update(extra_nfe=wan.count-before-1,band=band)
                    if row["reason"]=="accepted":
                        row.update(accepted=True,scale=row["proposed_scale"])
        x=wan.sch.step(v,ts,x,return_dict=False)[0]
        if expected is not None and not equal(expected,x):
            raise RuntimeError("预演和主轨迹不一致，不能复用下步缓存")
        logs.append(row)
    nfe=wan.count-start
    if (cache is not None or nfe!=60+sum(row["extra_nfe"] for row in logs)
            or nfe>60+(4 if method=="old" else 5)*len(taken)):
        raise RuntimeError("前向计数或缓存异常")
    return x,dict(method=method,nfe=nfe,probed=len(taken),accepted=sum(r["accepted"] for r in logs),
                  steps=logs,settings=vars(opt),bands=algo.BANDS,cfg=float(cfg))


def self_test():
    rng=np.random.default_rng(124)
    # 构造只有 BF16 输入舍入的仿射网络，严格测试中点重建。两级值落在相同的 binade 内。
    yf=np.full((1,2,1,4,8),1.2525,dtype=np.float32)
    yc=yf.copy()
    yc[...,::2]+=.0016
    assert np.any(quant(yc)!=quant(yf))
    W=rng.standard_normal((yf.size,yf.size))/math.sqrt(yf.size)
    def mock(x):
        return (W@quant(x).reshape(-1)).reshape(yf.shape)
    s=.7
    vf=mock(yf)
    r=yf-s*vf
    truth=yc-s*mock(yc)
    ph,gh=predict(yf,yc,vf,r,s,mock,"grid")
    ray,sr=stencil(yf,yc,"ray")
    assert gh["midpoint_defect"]==0. and norm(ph-truth)<1.e-6
    assert sr["status"]=="probe_collides" and equal(ray,quant(yc))
    assert predict(yf,yf,vf,r,s,lambda y:1/0,"grid")[0] is None
    # 常规 FP32 量级与报告相近。最近舍入镜像的输入误差不能大于直接物理延长。
    results=[]
    for j in range(30):
        x=rng.standard_normal((1,4,2,16,16)).astype(np.float32)
        y=x+rng.standard_normal(x.shape).astype(np.float32)*.00036
        grid,g=stencil(x,y,"grid")
        ray,z=stencil(x,y,"ray")
        assert g["midpoint_defect"]<=z["midpoint_defect"]+1.e-6
        results.append([g["midpoint_defect"],z["midpoint_defect"]])
    print(json.dumps(dict(passed=True,affine_grid_prediction_abs_error=norm(ph-truth),
                          synthetic_input_midpoint_defect_median_grid_ray=np.median(results,axis=0).tolist(),
                          note="Input geometry only. This is not a Wan fit error."),indent=2))


def main():
    cli=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    m=cli.add_mutually_exclusive_group(required=True)
    m.add_argument("--self-test",action="store_true")
    m.add_argument("--archive",type=Path,help="run_joint.py 生成的目录")
    m.add_argument("--live",action="store_true",help="一次真实采样，默认只在首次触发时探测")
    cli.add_argument("--project",type=Path,default=Path("."),help="含 ot_poc 的工程根目录")
    cli.add_argument("--run",type=Path,help="全新的输出目录")
    cli.add_argument("--steps",type=int,nargs="+",default=[4],help="仅用于存档实验，按从 0 开始的步号")
    cli.add_argument("--method",choices=("grid","ray","both","old"),default="grid")
    cli.add_argument("--check-replay",action="store_true",help="每个存档步多做一次白车前向，核对环境")
    cli.add_argument("--input-only",action="store_true",help="只检查存档输入几何与旧误差，不加载模型")
    cli.add_argument("--budget",type=int,choices=(0,1,2,3),default=1,help="live 的探测次数上限")
    opt=cli.parse_args()
    if opt.self_test:
        self_test()
        return
    if opt.live and (opt.input_only or opt.method=="both" or opt.check_replay or opt.steps!=[4]):
        cli.error("live 用原 Joint 的自动触发，选 grid、ray 或 old。--steps 等仅用于 archive")
    if opt.archive and (opt.method=="old" or not opt.steps or len(set(opt.steps))!=len(opt.steps)
                        or not all(0<=i<19 for i in opt.steps)):
        cli.error("archive 自动包含 old 对照。请提供可用的存档位置和新估计器")
    archive=archive_data(opt.archive,opt.steps) if opt.archive else None
    if opt.input_only:
        if opt.check_replay:
            cli.error("--input-only 不执行任何模型重放")
        print(json.dumps(archive_eval(*archive,opt.method),ensure_ascii=False,indent=2,allow_nan=False))
        return
    if not opt.run or (opt.run.exists() and (not opt.run.is_dir() or any(opt.run.iterdir()))):
        cli.error("请通过 --run 使用新目录或空目录")
    project=opt.project.resolve()
    sys.path[:0]=[str(project),str(project/"ot_poc")]
    import torch
    import wan_adaptive as algo
    from experiment import Wan,CFG,STEPS,cache_clip
    if STEPS!=20:
        cli.error("需要第三轮的 20 步配置")
    root=opt.run
    root.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        wan=Wan(root)
        metadata=algo.fingerprint(wan)
        torch.cuda.synchronize()
        start=time.perf_counter()
        if archive is not None:
            if archive[0]["input"]!=metadata:
                raise ValueError("模型、种子、输入或调度器指纹与存档不同")
            result=archive_eval(*archive,opt.method,wan=wan,
                                to_device=lambda x:torch.from_numpy(x).to(wan.x0.device),
                                check=opt.check_replay)
            result.update(archive=str(opt.archive),checked_replay=opt.check_replay)
        else:
            latent,result=live(wan,float(CFG),algo,opt.method,opt.budget)
            rgb=wan.decode(latent)
        torch.cuda.synchronize()
        result.update(seconds=time.perf_counter()-start,input=metadata)
        (root/"bf16_report.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,
                                                         allow_nan=False,default=str),encoding="utf-8")
        if archive is None:
            cache_clip(root,opt.method,rgb)
            print("NFE",result["nfe"],"accepted",result["accepted"],"/",result["probed"])
        else:
            print("additional NFE",result["new_nfe"])
            print(json.dumps(result["steps"],ensure_ascii=False,indent=2,allow_nan=False))
        print(root/"bf16_report.json")


if __name__=="__main__":
    main()
