"""Run the user's Joint implementation once, with a read-only trace of model calls."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POC = HERE.parent
PROJECT = POC.parent
sys.path[:0] = [str(PROJECT), str(POC)]
import wan_adaptive as adaptive
from experiment import Wan, CFG, STEPS, cache_clip
import torch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ObservedWan(Wan):
    """Every model call passes straight through. Nothing below reads evaluation masks."""
    def __init__(self, root):
        super().__init__(root)
        self.calls = []
        self.decodes = 0

    def v(self, x, i, c):
        v = super().v(x, i, c)
        # Retain independent copies. Save them to disk only after the timed part.
        self.calls.append((int(i), int(c), x.detach().clone(), v.detach().clone()))
        return v

    def decode(self, x):
        self.decodes += 1
        return super().decode(x)


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


@torch.inference_mode()
def run():
    cli = adaptive.parser()
    opt = cli.parse_args()
    if opt.self_test:
        return adaptive.self_test()
    if opt.mode != "joint" or opt.replay or opt.fast or STEPS != 20:
        cli.error("This recorder is for the full Joint experiment only.")
    root = opt.run or POC/"joint"
    opt.run = root
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        cli.error("Please use a new output directory.")
    root.mkdir(exist_ok=True, parents=True)
    script = Path(adaptive.__file__).resolve()
    assert script == PROJECT/"wan_adaptive.py"
    print("Source SHA256", digest(script), flush=True)
    wan = ObservedWan(root)
    meta = adaptive.fingerprint(wan)
    prior = json.loads((POC/"round2/data/setup.json").read_text(encoding="utf-8"))
    for k in meta:
        old = prior[k]
        if k == "scheduler":
            old["_use_default_values"] = sorted(old.get("_use_default_values", []))
        if old != meta[k]:
            raise ValueError("T2 metadata changed: "+k)
    print("T2 model, source, noise, prompts and schedule verified. Starting Joint.", flush=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    latent, report = adaptive.rollout(wan, float(CFG), opt)
    rgb = wan.decode(latent)
    torch.cuda.synchronize()
    report["seconds"] = time.perf_counter()-start
    assert wan.decodes == 1 and len(wan.calls) == report["nfe"]
    report["settings"] = {k:str(v) if isinstance(v,Path) else v for k,v in vars(opt).items()}
    report.update(input=meta,bands=adaptive.BANDS,alpha=opt.eta/float(CFG),cfg=float(CFG))
    write(root/"adaptive.json",report)
    cache_clip(root, "joint", rgb)
    slots, bank = [], {}
    for n,(i,c,x,v) in enumerate(wan.calls):
        slots.append(dict(n=n,step=i,condition=c))
        bank[f"x{n}"] = x.cpu().numpy()
        bank[f"v{n}"] = v.cpu().numpy()
    np.savez(root/"calls.npz",**bank)
    write(root/"calls.json",dict(calls=slots,decodes=wan.decodes,astd=False,
          origin=script.name,sha256=digest(script),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
          baseline_sha256=digest(POC/"round2/data/A/T2.npy"),joint_sha256=digest(root/"joint.npy")))
    print("NFE",report["nfe"],"decodes",wan.decodes,"accepted",report["accepted"],"/",report["probed"],
          "seconds",round(report["seconds"],3),flush=True)
    for rec in report["steps"]:
        if rec["probed"] or rec["step"]<2:
            print(json.dumps(rec),flush=True)


if __name__ == "__main__":
    run()
