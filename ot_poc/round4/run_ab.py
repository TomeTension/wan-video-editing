"""Replay an archived UniPC prefix, then change exactly one update. No evaluation masks."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
POC = HERE.parent
sys.path[:0] = [str(POC.parent), str(POC)]
from experiment import Wan, CFG, STEPS, cache_clip, log
import wan_adaptive as ad
import torch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def first_expansion(steps, trigger):
    """Causal detector. Fire once on a transition, never on sustained high coverage."""
    threshold = trigger * (steps[0]["support"] + steps[1]["support"]) / 2
    for i in range(2, len(steps)):
        if steps[i-1]["support"] <= threshold < steps[i]["support"]:
            return i, threshold
    return None, threshold


@torch.inference_mode()
def run(out):
    base = POC / "round2/data/A/T2.npy"
    joint = POC / "joint"
    doc, trace = read(joint/"adaptive.json"), read(joint/"calls.json")
    opt = doc["settings"]
    eta, radius = opt["eta"], opt["radius"]
    k, threshold = first_expansion(doc["steps"], opt["trigger"])
    if k != 4 or doc["accepted"] or opt["fast"] or trace["astd"]:
        raise ValueError("This counterfactual requires the archived unmodified trajectory and step 4.")
    step = doc["steps"][k]
    w, b = step["proposal_w"], step["proposal_b"]
    s = math.hypot(w, b)
    assert trace["baseline_sha256"] == digest(base) == trace["joint_sha256"] == digest(joint/"joint.npy")
    assert trace["sha256"] == digest(Path(ad.__file__))
    assert read(base.with_suffix(".json"))["eta"] == eta
    out.mkdir(parents=True, exist_ok=True)
    if any((out/name).exists() for name in ["ab.json","states.npz","A1.npy","A2.npy","A3.npy"]):
        raise FileExistsError("Use --out with a fresh directory to keep existing runs intact.")
    m = Wan(out)
    assert ad.fingerprint(m) == doc["input"]
    m.sch.set_timesteps(STEPS, device="cuda")
    groups = [[row for row in trace["calls"] if row["step"] == i] for i in range(STEPS)]
    bank = np.load(joint/"calls.npz", allow_pickle=False)

    def old(i, index, component="v"):
        return torch.from_numpy(bank[component+str(groups[i][index]["n"])]).cuda()

    x = m.x0.clone()
    for i in range(k+1):
        assert [r["condition"] for r in groups[i]] == [3, 1, 2]
        assert all(torch.equal(x, old(i,j,"x")) for j in range(3))
        white, neg, red = (old(i,j) for j in range(3))
        d = red - white
        v0 = neg + CFG*(white-neg)
        vf = v0 + eta*d
        u = ad.unit(d)
        if i == 0:
            u0 = u
        if i == 1:
            early = ad.unit(u0+u)
        if i < k:
            x = m.sch.step(vf,m.sch.timesteps[i],x,return_dict=False)[0]
    prefix = m.sch
    q = ad.orthogonal(u,early)
    mag = eta*ad.norm(d)
    assert q is not None and abs(ad.dot(q,u)) < 1.e-5

    def trial(v):
        sch = copy.deepcopy(prefix)
        return sch, sch.step(v,sch.timesteps[k],x.clone(),return_dict=False)[0]

    vc = v0 + mag*(w*u+b*q)
    vel = {"0":v0, "F":vf, "Q":vf+mag*radius*q, "C":vc,
           "W":v0+mag*(w*u), "B":v0+mag*(u+b*q)}
    ys = {key:trial(v)[1] for key,v in vel.items()}
    assert [row["condition"] for row in groups[k+1][:5]] == [3,3,2,3,3]
    slots = {"0":0,"F":1,"Q":3,"C":4}
    vs = {}
    for key,j in slots.items():
        assert torch.equal(ys[key],old(k+1,j,"x")), key
        vs[key] = old(k+1,j)
    assert torch.equal(ys["0"],old(k+1,2,"x"))
    guard = ad.unit(vs["0"] - old(k+1,2))
    print("Exact match for prefix and four previews. Step",k,"scale",s,"angle",math.degrees(math.atan2(b,w)),flush=True)

    def numpy(t):
        return t.detach().cpu().numpy()

    # Only these two new white evaluations are needed for B.
    for key in ("W","B"):
        vs[key] = m.v(ys[key],k+1,3)
    assert m.count == 2
    np.savez(out/"states.npz",**{"y"+l:numpy(t) for l,t in ys.items()},
             **{"v"+l:numpy(t) for l,t in vs.items()},a=numpy(-early),g=numpy(guard),
             text=numpy(m.text[3].float()),control=numpy(m.control.float()),scale=numpy(m.scale.float()),
             timestep=numpy(prefix.timesteps[k+1].expand(1)))
    meta = dict(event_step=k, threshold=threshold, eta=eta, w=w, b=b, radius=radius, scale=s,
                angle_deg=math.degrees(math.atan2(b,w)), cfg=CFG,seed=m.config["seed"],
                sigma_next=m.sigmas[k+1], prefix_matches=3*(k+1), previews_exact=list(slots),
                prefix_nfe=0, B_nfe=2, astd=False, states_sha256=digest(out/"states.npz"),
                source_trace_sha256=digest(joint/"calls.npz"), baseline_sha256=digest(base),
                runs={"A0":dict(scale=1.,angle_deg=0.,new_nfe=0,sha256=digest(base),reuse="round2/data/A/T2.npy")})
    log(out/"local.json",meta)
    bank.close()
    angle = meta["angle_deg"]
    extras = {}
    for key,v,scale,deg in [
            ("A1",v0+eta*s*d,s,0.), ("A2",v0+mag*((w/s)*u+(b/s)*q),1.,angle), ("A3",vc,s,angle)]:
        torch.cuda.synchronize()
        start, n0 = time.perf_counter(), m.count
        m.sch, z = trial(v)
        observed_scale = ad.norm(v-v0)/mag
        assert abs(observed_scale-scale) < 1.e-5
        if key == "A3":
            assert torch.equal(z,ys["C"])
        for i in range(k+1,STEPS):
            white = vs["C"] if key=="A3" and i==k+1 else m.v(z,i,3)
            if i==k+1 and key!="A3":
                extras["y"+key], extras["v"+key] = numpy(z), numpy(white)
            neg, red = m.v(z,i,1), m.v(z,i,2)
            fs = neg+CFG*(white-neg)+eta*(red-white)
            z = m.sch.step(fs,m.sch.timesteps[i],z,return_dict=False)[0]
        rgb = m.decode(z)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        cache_clip(out,key,rgb)
        np.save(out/(key+"_final.npy"),numpy(z),allow_pickle=False)
        meta["runs"][key] = dict(scale=scale,angle_deg=deg,actual_norm_ratio=observed_scale,
                new_nfe=m.count-n0,seconds=elapsed,sha256=digest(out/(key+".npy")),
                reused_white=key=="A3",suffix_fs=list(range(k+1,STEPS)))
        print(key, meta["runs"][key],flush=True)
    np.savez(out/"axes.npz",**extras)
    assert m.count == 2+3*3*(STEPS-1-k)-1
    meta.update(total_new_nfe=m.count,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    log(out/"ab.json",meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=HERE/"data")
    run(parser.parse_args().out)
