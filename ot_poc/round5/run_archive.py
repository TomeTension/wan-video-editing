"""Run the supplied fixed-candidate experiment. Keep the two extra probe outputs for audit."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
POC = HERE.parent
SOURCE = POC / "round3/new"
sys.path[:0] = [str(POC.parent), str(POC), str(SOURCE)]
import bf16_joint as sec
from experiment import Wan, log
import wan_adaptive as algo
import torch


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Recorded(Wan):
    def __init__(self, path):
        super().__init__(path)
        self.trace = []

    def v(self, x, i, c):
        v = super().v(x, i, c)
        self.trace.append((i, c, x.detach().clone(), v.detach().clone()))
        return v


@torch.inference_mode()
def run(root):
    root.mkdir(exist_ok=True, parents=True)
    for name in ("bf16_report.json", "probe_calls.npz", "probe_calls.json", "setup.json"):
        if (root/name).exists():
            raise FileExistsError("Use a new --out folder to preserve previous runs.")
    old = POC / "joint"
    steps = (4,5,11)
    doc, a, blocks = sec.archive_data(old, steps)
    trace = sec.load_json(old/"calls.json")
    if trace["astd"] or digest(Path(algo.__file__)) != trace["sha256"]:
        raise ValueError("Unexpected sampler or ASTD change")
    if digest(old/"calls.npz") != sec.load_json(POC/"round4/data/ab.json")["source_trace_sha256"]:
        raise ValueError("Changed R3 archive")
    m = Recorded(root)
    metadata = algo.fingerprint(m)
    if metadata != doc["input"]:
        raise ValueError("R3 and current model, seed, condition or schedule differ")
    torch.cuda.synchronize()
    start = time.perf_counter()
    # Same estimator as --method both --check-replay. Step 4 is used once for both B and C.
    report = sec.archive_eval(doc, a, blocks, "both", wan=m,
        to_device=lambda x:torch.from_numpy(x).to(m.x0.device), check=True)
    torch.cuda.synchronize()
    report.update(input=metadata,seconds=time.perf_counter()-start, archive="ot_poc/joint",
                  checked_replay=True, method="both", astd=False, probe_nfe=6, replay_nfe=3,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    if len(m.trace) != report["new_nfe"] or m.count != 9:
        raise RuntimeError("Unexpected number of predictions. Inspect for a collision.")
    bank, index = {}, []
    for n,(i,c,x,v) in enumerate(m.trace):
        step = steps[n//3]
        name = ("replay","ray","grid")[n%3]
        assert (i,c)==(step+1,3)
        yf,yc = [blocks[step][j][1] for j in (1,4)]
        expected = yf if name=="replay" else sec.stencil(yf,yc,name)[0]
        np.testing.assert_array_equal(x.cpu().numpy(),expected)
        if name=="replay":
            np.testing.assert_array_equal(v.cpu().numpy(),blocks[step][1][2])
        index.append(dict(n=n,kind=name,proposal_step=step,model_step=i,condition=c))
        bank[f"x{n}"] = x.cpu().numpy()
        bank[f"v{n}"] = v.cpu().numpy()
    np.savez(root/"probe_calls.npz",**bank)
    files = [Path(sec.__file__), SOURCE/"run_joint.py", POC/"round3/run_joint.py",
             Path(algo.__file__),old/"calls.npz",old/"calls.json",old/"adaptive.json",Path(__file__)]
    log(root/"probe_calls.json",dict(calls=index,sha256={p.relative_to(POC.parent).as_posix():digest(p)
        for p in files},probe_sha256=digest(root/"probe_calls.npz")))
    log(root/"bf16_report.json",report)
    for row in report["steps"]:
        for name in ("old","ray","grid"):
            print(row["step"],name,*(f"{row[name][k]:.7f}" for k in
                ("fit_error","motion_error","motion_cos","metric_ratio")),flush=True)
    print("New / probes / replay",report["new_nfe"],report["probe_nfe"],report["replay_nfe"],
          "seconds",report["seconds"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,default=HERE/"data")
    run(cli.parse_args().out)
