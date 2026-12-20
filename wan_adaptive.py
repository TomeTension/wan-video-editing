"""单轨迹时间自适应红白编辑。与原 ot_poc/experiment.py、engine.py 放在同目录。

在项目根目录执行
  python ot_poc/wan_adaptive.py --self-test
  python ot_poc/wan_adaptive.py --run ot_poc/joint
  python ot_poc/wan_adaptive.py --run ot_poc/fast --fast
可选消融，分别重放联合实验中的纯强度或纯角度系数
  python ot_poc/wan_adaptive.py --run ot_poc/time --mode time --replay ot_poc/joint/adaptive.json
  python ot_poc/wan_adaptive.py --run ot_poc/angle --mode angle --replay ot_poc/joint/adaptive.json
  python ot_poc/wan_adaptive.py --run ot_poc/fs --mode baseline

默认白车为基础，eta=2.8125，20 步全程注入。质量负向、红车、白车的实际
索引沿用原实验 (1,2,3)。不读取任何评测轮廓或校准结果。只对确定性 UniPC 单样本使用。
算法只做一次视频采样和一次最终解码。几何量反映下一步的预测，不代表最终视频效果。
"""
import argparse
import copy
import json
import math
from pathlib import Path
import time

import numpy as np

BANDS = ((2, 4), (5, 10), (11, 18))  # inclusive, zero based
TINY = 1.e-10


def clone(x):
    return x.clone() if hasattr(x, "clone") else x.copy()


def dot(x, y):
    return float((x * y).sum())


def norm(x):
    return math.sqrt(max(dot(x, x), 0.))


def unit(x):
    n = norm(x)
    if not math.isfinite(n) or n <= TINY:
        return None
    return x / n


def group_power(x, block):
    # [1,C,T,H,W] -> [T,H/block,W/block], 全通道的等面积小块
    b, c, t, h, w = x.shape
    if b != 1 or h % block or w % block:
        raise ValueError("block 必须整除 latent 的高度和宽度，且 batch=1")
    x = x.reshape(1, c, t, h//block, block, w//block, block)
    return (x*x).sum((1, 4, 6)) / (c * block**2)


def support(x, block):
    p = group_power(x, block)
    z = float(p.sum())
    if not math.isfinite(z) or z <= TINY:
        return 0.
    return min(1., float((p**.5).sum())**2 / (math.prod(p.shape)*z))


def cost(x, block, eps):
    return float(((group_power(x, block) + eps*eps)**.5 - eps).mean())


def wmul(x, block, denom):
    _, c, t, h, w = x.shape
    v = x.reshape(1, c, t, h//block, block, w//block, block)
    den = denom.reshape(1, 1, t, h//block, 1, w//block, 1)
    return (v / den).reshape(x.shape)


def orthogonal(u, early):
    if u is None or early is None:
        return None
    # 只探测朝向早期对比的半轴。近乎平行时不放大舍入误差。
    q = early - dot(early, u)*u
    q = q - dot(q, u)*u
    return None if norm(q) < 1.e-3 else unit(q)


def plan(r, t, a, g, risk, opt):
    """两条割线 r,t。a 为早期读出，g 为本次红白对比读出，均在干净 latent 坐标中。"""
    nr, nt = norm(r), norm(t)
    if not math.isfinite(nr + nt) or min(nr, nt) < TINY or g is None:
        return None, {"reason": "small_or_invalid_response"}
    m, mg = dot(a, r), dot(g, r)
    rec = dict(anchor_cos=m/nr, guard_cos=mg/nr)
    if min(m, mg) <= .05*nr:
        return None, dict(rec, reason="ambiguous_readout")
    k = dot(a, t) / m
    rec.update(k=k)
    if k <= 0. or not math.isfinite(k):
        return None, dict(rec, reason="no_feasible_rotation")
    eps = max(1.e-12, opt.softness*nr/math.sqrt(math.prod(r.shape)))
    den = (group_power(r, opt.block)+eps**2)**.5
    wr = wmul(r, opt.block, den)
    wt = wmul(t, opt.block, den)
    h00, h01, h11 = dot(r, wr), dot(t, wr), dot(t, wt)
    if not math.isfinite(h00+h01+h11) or h00 <= TINY:
        return None, dict(rec, reason="bad_metric")
    # 归一化的拉回矩阵。无需显式高维 Jacobian，也不要求 Jacobian 对称。
    rec["gram"] = [[1., h01/h00], [h01/h00, h11/h00]]
    z = t-k*r
    curv = dot(z, wmul(z, opt.block, den)) / h00
    slope = dot(z, wr) / h00
    predicted_guard = dot(g, z)/mg
    bmax = min(opt.radius,
               opt.radius*risk/math.sqrt(1.+k*k),
               2.*k/(1.+k*k),
               .75*opt.tol/max(abs(predicted_guard), TINY))
    b = min(bmax, max(0., -slope/(curv+opt.ridge*(1.+k*k))))
    w = 1.-k*b
    rec.update(slope=slope, curvature=curv, b_max=bmax, proposal_w=w, proposal_b=b,
               proposed_scale=math.hypot(w,b), expected_guard=1.+b*predicted_guard)
    if not math.isfinite(b+w) or b <= 1.e-5:
        return None, dict(rec, reason="no_predicted_improvement")
    return dict(w=w, b=b, m=m, mg=mg, eps=eps, pred=r+b*z), rec


def assess(r, rc, a, g, p, opt):
    f = dot(a, rc)/p["m"]
    j = dot(g, rc)/p["mg"]
    if not math.isfinite(f+j):
        return False, {"reason":"invalid_preview"}
    rec = dict(anchor_ratio=f, guard_ratio=j,
               fit_error=norm(rc-p["pred"])/max(norm(r), TINY))
    if max(abs(f-1.),abs(j-1.)) > opt.tol:
        return False, dict(rec, reason="response_drift")
    if rec["fit_error"] > .1:
        return False, dict(rec, reason="nonlinear_preview")
    # 比较相同投影的代价，同时检查原始代价。单纯等比例缩小不能通过。
    matched = rc/min(1., f, j)
    before = cost(r, opt.block, p["eps"])
    after = cost(matched, opt.block, p["eps"])
    gain = 1.-after/max(before,TINY)
    rms_ratio = norm(matched)/max(norm(r),TINY)
    if not math.isfinite(gain+rms_ratio) or before<TINY:
        return False, dict(rec, reason="tiny_cost")
    rec.update(local_gain=gain, matched_rms_ratio=rms_ratio,
               cost_before=before, cost_after_matched=after)
    if rms_ratio > 1.02:
        return False, dict(rec, reason="excess_energy")
    if gain < opt.min_gain:
        return False, dict(rec, reason="insufficient_matched_drop")
    return True, dict(rec, reason="accepted")


def probe(wan, x, i, v0, vf, q, mag, a, u, risk, opt):
    """白车支路测几何。所有临时步共用同一历史，只有返回的预测会被正式提交。"""
    sigma = float(wan.sigmas[i+1])
    time_i = wan.sch.timesteps[i]
    if not 0. < sigma < 1.:
        return vf, None, None, dict(reason="unsupported_sigma")

    def preview(v):
        trial = copy.deepcopy(wan.sch)
        y = trial.step(v, time_i, clone(x), return_dict=False)[0]
        white = wan.v(y, i+1, 3)
        return y, white, y - sigma*white

    y0, white0, f0 = preview(v0)
    yf, whitef, ff = preview(vf)
    r = ff-f0
    # fast 模式使用当前方向，默认使用下一步未加当前编辑的状态重算红白对比。
    g = -u if opt.fast else unit(white0 - wan.v(y0, i+1, 2))
    if g is None or norm(r)<TINY or min(dot(a,r), dot(g,r)) <= .05*norm(r):
        return vf, yf, whitef, dict(reason="ambiguous_readout")
    _, _, fq = preview(vf+mag*opt.radius*q)
    t = (fq-ff)/opt.radius
    p, info = plan(r, t, a, g, risk, opt)
    if p is None:
        return vf, yf, whitef, info
    vc = v0 + mag*(p["w"]*u+p["b"]*q)
    yc, whitec, fc = preview(vc)
    ok, verdict = assess(r, fc-f0, a, g, p, opt)
    info.update(verdict)
    if ok:
        return vc, yc, whitec, info
    return vf, yf, whitef, info


def rollout(wan, cfg, opt, replay=None, device="cuda"):
    if (opt.mode in ("angle","time")) != (replay is not None):
        raise ValueError("消融模式需要联合实验的 20 步记录")
    start = wan.count
    wan.sch.set_timesteps(20, device=device)
    if len(wan.sch.timesteps)!=20:
        raise ValueError("此实验使用 20 步 UniPC")
    x = clone(wan.x0)
    early = None
    u0 = None
    reference = None
    taken = set()
    cache = None
    logs = []
    for i, ts in enumerate(wan.sch.timesteps):
        white = wan.v(x, i, 3) if cache is None else cache
        cache = None
        neg = wan.v(x, i, 1)
        red = wan.v(x, i, 2)
        d = red-white
        v0 = neg+cfg*(white-neg)
        vf = v0 + opt.eta*d
        v = vf
        u = unit(d)
        if u is None and not math.isfinite(norm(d)):
            raise FloatingPointError("红白方向包含无效值")
        mag = opt.eta*norm(d)
        size = support(d, opt.block)
        risk = 0.
        expected = None
        w, b = 1., 0.
        rec = dict(step=i, sigma=float(wan.sigmas[i]), support=size,
                   extra_nfe=0, probed=False, accepted=False, reason="unchanged")
        if i == 0:
            u0 = u
            rec["reason"] = "anchor"
        elif i == 1:
            reference = .5*(size+logs[0]["support"])
            rec["reason"] = "anchor"
            if u0 is not None and u is not None:
                rec["early_cos"] = dot(u0,u)
                if rec["early_cos"] > .05 and reference > TINY:
                    early = unit(u0+u)
            u0 = None
        else:
            band = next((j for j,(lo,hi) in enumerate(BANDS) if lo<=i<=hi),None)
            if size > TINY and reference is not None:
                risk = max(0., 1.-opt.trigger*reference/size)
            if replay is not None:
                orig = replay[i]
                if orig["accepted"]:
                    w, b = float(orig["w"]), float(orig["b"])
                    scale = math.hypot(w, b)
                    if opt.mode == "time":
                        w, b = scale, 0.
                        v = v0 + opt.eta*scale*d
                    else:
                        w, b = w/scale, b/scale
                        q = orthogonal(u, early)
                        if q is None:
                            raise ValueError("角度消融在当前轨迹无法构造参考方向")
                        v = v0+mag*(w*u+b*q)
                    rec["reason"] = "replay_"+opt.mode
            elif opt.mode == "joint":
                if early is None:
                    rec["reason"] = "unstable_anchor"
                elif band is None or band in taken or len(taken)>=opt.budget:
                    rec["reason"] = "outside_budget"
                elif risk <= 0.:
                    rec["reason"] = "concentrated"
                else:
                    q = orthogonal(u,early)
                    if q is None:
                        rec["reason"] = "degenerate_plane"
                    else:
                        taken.add(band)
                        n0 = wan.count
                        v, expected, cache, obs = probe(wan, x, i, v0, vf, q, mag, -early, u, risk, opt)
                        rec.update(obs)
                        rec.update(band=band, probed=True,
                                   extra_nfe=int(wan.count-n0-int(cache is not None)))
                        if obs["reason"] == "accepted":
                            w, b = obs["proposal_w"], obs["proposal_b"]
                            rec["accepted"] = True
        x = wan.sch.step(v, ts, x, return_dict=False)[0]
        if expected is not None and not bool((x==expected).all()):
            raise RuntimeError("试探与正式 UniPC 状态不同。请确认调度器为确定性且无随机更新。")
        factor = math.hypot(w,b)
        rec.update(w=w, b=b, scale=factor, effective_eta=opt.eta*factor,
                   angle_degrees=math.degrees(math.atan2(b,w)), risk=risk)
        logs.append(rec)
    nfe = wan.count-start
    extra = sum(l["extra_nfe"] for l in logs)
    if nfe!=60+extra or extra>(3 if opt.fast else 4)*len(taken) or cache is not None:
        raise RuntimeError("前向计数或预览缓存未按预期复用")
    return x, dict(nfe=int(nfe),extra_nfe=int(extra),probed=len(taken),
                   accepted=sum(int(l["accepted"]) for l in logs),
                   anchor_available=early is not None, reference_support=reference, steps=logs)


def parser():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true", help="NumPy 自测，无需模型")
    p.add_argument("--run", type=Path, help="不存在或为空的输出目录")
    p.add_argument("--mode", choices=("baseline","joint","time","angle"), default="joint")
    p.add_argument("--replay",type=Path, help="time 或 angle 所需的联合实验 adaptive.json")
    p.add_argument("--eta",type=float,default=2.8125,help="与 T2 对齐的全程 FS 系数")
    p.add_argument("--budget",type=int,choices=(0,1,2,3),default=3,help="试探总数上限，按触发顺序使用")
    p.add_argument("--fast",action="store_true",help="使用当前文本对比进行复核，每次少一个前向")
    p.add_argument("--block",type=int,default=2,help="latent 空间分组边长")
    p.add_argument("--trigger",type=float,default=1.2,help="有效覆盖率相对早期均值的触发倍数")
    p.add_argument("--radius",type=float,default=.20,help="探测距离与最大相对校正量")
    p.add_argument("--ridge",type=float,default=.05,help="归一化二次惩罚系数")
    p.add_argument("--softness",type=float,default=.30,help="分组损失的平滑系数")
    p.add_argument("--tol",type=float,default=.05,help="两个投影的相对误差上限")
    p.add_argument("--min-gain",type=float,default=.005,help="等响应代价的最小相对改善")
    return p


def self_test():
    """数学退化情形、带历史的单轨迹缓存和两个消融。所有数据均为合成张量。"""
    opt = parser().parse_args([])
    rng = np.random.default_rng(419)
    nvalid, worst = 0, 0.
    # t 不受对称性条件限制。测试可行解保持第一投影、范数上限、代价上界。
    for _ in range(400):
        r = rng.standard_normal((1, 2, 2, 4, 4))
        t = rng.standard_normal(r.shape) + .35*r
        a = unit(r+.85*rng.standard_normal(r.shape))
        g = unit(r+.3*rng.standard_normal(r.shape))
        p, info = plan(r,t,a,g,.7,opt)
        if p is None:
            continue
        nvalid += 1
        pred = p["w"]*r + p["b"]*t
        worst = max(worst,abs(dot(a,pred)/dot(a,r)-1.))
        assert math.hypot(p["w"],p["b"]) <= 1.+1.e-10
        assert math.hypot(p["w"]-1.,p["b"]) <= .7*opt.radius+1.e-10
        assert cost(pred,2,p["eps"]) <= cost(r,2,p["eps"])+1.e-12
        assert np.linalg.eigvalsh(info["gram"])[0] >= -1.e-12
    assert nvalid>50 and worst<1.e-11
    # 只缩小 2% 不能产生等响应收益。
    m = dot(unit(r),r)
    s = dict(m=m,mg=m,eps=.1,pred=.98*r)
    ok, why = assess(r,.98*r,unit(r),unit(r),s,opt)
    assert not ok and why["reason"]=="insufficient_matched_drop"

    class Scheduler:
        def set_timesteps(self,n,device):
            self.timesteps = list(range(n))
            self.hist = []
        def step(self,v,t,x,return_dict=False):
            assert t==len(self.hist)
            y = x-.05*(v+(.1*self.hist[-1] if self.hist else 0.))
            self.hist.append(v.copy())
            return (y,)

    class Model:
        def __init__(self,drift):
            self.count = 0
            self.x0 = np.zeros((1,2,2,4,8))
            self.sch = Scheduler()
            self.sigmas = [1.-i/20 for i in range(21)]
            self.drift = drift
        def v(self,x,i,c):
            self.count += 1
            f = .1*x
            if c==2:
                f = f.copy()
                f[...,:2] -= 1.
                if i>=self.drift:
                    f[...,2:] -= .12
            return f

    def run(args, drift=2, replay=None):
        m = Model(drift)
        arr, rep = rollout(m,5.,parser().parse_args(args),replay,device="cpu")
        assert len(m.sch.hist)==20 and rep["nfe"]==m.count
        json.dumps(rep, allow_nan=False)
        return arr, rep
    x0, base = run(["--mode","baseline"])
    x, joint = run([])
    xf, fast = run(["--fast"])
    xr, reject = run(["--min-gain","1"])
    _, compact = run([],drift=20)
    _, cap = run(["--budget","2"])
    assert [base["nfe"],joint["nfe"],fast["nfe"],cap["nfe"],compact["nfe"]]==[60,72,69,68,60]
    assert joint["accepted"]==fast["accepted"]==3 and reject["accepted"]==0
    assert np.array_equal(xr,x0) and np.allclose(xf,x)
    assert np.allclose(x[...,:2],x0[...,:2]) and norm(x[...,2:])<norm(x0[...,2:])
    for mode in ("time","angle"):
        _, rr = run(["--mode",mode],replay=joint["steps"])
        assert rr["nfe"]==60
        for old,new in zip(joint["steps"],rr["steps"]):
            if mode=="time":
                assert abs(old["scale"]-new["scale"])<1.e-10 and new["b"]==0.
            else:
                assert abs(new["scale"]-1.)<1.e-10
                assert abs(new["angle_degrees"]-old["angle_degrees"])<1.e-10
    print(json.dumps(dict(passed=True, feasible_cases=nvalid,
                         max_projection_error=worst, synthetic_nfe=dict(
                             baseline=base["nfe"], joint=joint["nfe"],fast=fast["nfe"],
                             budget2=cap["nfe"],unchanged_support=compact["nfe"])),indent=2))


def fingerprint(wan):
    # 来自原 Wan 类，核对回放与原实验共用的输入、噪声、时序和条件。
    keys = ("source_sha256","noise_sha256","model","seed","frames","width","height",
            "prompts","sigmas","timesteps","cfg","diffusers","scheduler")
    return json.loads(json.dumps({k:wan.config[k] for k in keys}))


def load_replay(path, opt, meta):
    doc = json.loads(path.read_text(encoding="utf-8"))
    settings = doc["settings"]
    if settings["mode"]!="joint" or settings["eta"]!=opt.eta or doc["input"]!=meta:
        raise ValueError("请使用完全相同的模型、调度器、种子、输入和 eta 的 joint 报告")
    steps = doc["steps"]
    if len(steps)!=20 or any(row["step"]!=i for i,row in enumerate(steps)):
        raise ValueError("联合报告缺少完整的 20 步记录")
    for row in steps:
        w,b = float(row["w"]),float(row["b"])
        if not (0. < w <= 1. and 0. <= b < 1. and math.hypot(w,b)<=1.000001):
            raise ValueError("报告中的系数不合法")
    return steps


def main():
    cli = parser()
    opt = cli.parse_args()
    if opt.self_test:
        self_test()
        return
    if opt.run is None:
        cli.error("请提供 --run 新目录，或单独执行 --self-test")
    if (opt.mode in ("time","angle")) != (opt.replay is not None):
        cli.error("只有 time 和 angle 模式使用且必须提供 --replay")
    vals = (opt.eta,opt.trigger,opt.radius,opt.ridge,opt.softness,opt.tol,opt.min_gain)
    if not all(map(math.isfinite,vals)) or not (opt.eta>0 and opt.block>=1 and opt.trigger>=1.
            and 0.<opt.radius<=.5 and opt.ridge>0 and opt.softness>0
            and 0.<opt.tol<1. and 0.<opt.min_gain<=1.):
        cli.error("请检查 eta、block、trigger、radius、ridge、softness、tol 或 min-gain")
    root = opt.run
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        cli.error("请使用新目录或空目录，避免覆盖以前的实验")
    import torch
    from experiment import Wan, STEPS, CFG, cache_clip
    if STEPS!=20:
        cli.error("本实验设计只支持 20 步")
    root.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        wan = Wan(root)
        if any(s%opt.block for s in wan.x0.shape[-2:]):
            cli.error("block 必须整除 latent 高度和宽度")
        meta = fingerprint(wan)
        replay = load_replay(opt.replay,opt,meta) if opt.replay else None
        torch.cuda.synchronize()
        tic = time.perf_counter()
        x, report = rollout(wan,float(CFG),opt,replay)
        rgb = wan.decode(x)
        torch.cuda.synchronize()
        report["seconds"] = time.perf_counter()-tic
        report["settings"] = {k:str(v) if isinstance(v,Path) else v for k,v in vars(opt).items()}
        report.update(input=meta,bands=BANDS,alpha=opt.eta/float(CFG),cfg=float(CFG))
        cache_clip(root,opt.mode,rgb)
        # 原工程生成的 setup.json 包含旧 OT 配置字段。本实验的实际参数见 adaptive.json。
        (root/"adaptive.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,
                                                       allow_nan=False),encoding="utf-8")
        print(opt.mode,"NFE",report["nfe"],"accepted",report["accepted"],"/",report["probed"],
              "seconds",round(report["seconds"],2),flush=True)


if __name__=="__main__":
    main()
