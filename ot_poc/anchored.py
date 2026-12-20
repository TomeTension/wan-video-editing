"""Supplementary control with analytically known endpoint, independent of the failed eta=1 run."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from engine import HERE, STEPS, CFG, cache_clip
from experiment import Wan, MAIN, METHODS, match, norm, cos, log


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=HERE/"run", help="Original RGB condition directory")
    p.add_argument("--out", type=Path, default=HERE/"anchor")
    args = p.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    model = Wan(args.run)
    if model.supplemental:
        raise ValueError("Expected full RGB")
    # Change the base to the white endpoint, including S_b. Quality negative stays fixed.
    model.text = (model.text[3], model.text[1], model.text[2], model.text[3])
    tau = .03
    conf = dict(model.config)
    conf["prompts"] = [conf["prompts"][3], *conf["prompts"][1:]]
    conf.update(anchor=True, active=list(range(STEPS)), eta=CFG, tau=tau, corrections=MAIN)
    log(out/"setup.json", conf)
    log(out/"geometry.json", {"selected_tau":tau, "inherited_from":"run"})
    for name, orig in (("base", "white_prompt"), ("FS", "red_prompt")):
        import json
        data = json.loads((args.run/f"{orig}.json").read_text(encoding="utf8"))
        data.update(method=name, eta=0. if name=="base" else CFG, reused=orig)
        cache_clip(out, name, np.load(args.run/f"{orig}.npy"))
        log(out/f"{name}.json", data)
    for method in METHODS[1:]:
        start, count = time.perf_counter(), model.count
        model.sch.set_timesteps(STEPS, device="cuda")
        x = model.x0.clone()
        changes = []
        for i, t in enumerate(model.sch.timesteps):
            pos, neg = model.v(x, i, 2), model.v(x, i, 1)
            # CFG(white)+5*(red-white) == CFG(red) at every x. Use the simplified
            # form on all steps, adding only the direction change on probe steps.
            out_v = neg + CFG*(pos - neg)
            if i in MAIN:
                white = model.v(x, i, 0)
                ref = pos - white
                d, _ = model.neighbors(x, i, white, tau, method)
                d = match(d, ref)
                changes.append(dict(i=i, norm_ratio=float(norm(d)/norm(ref)), cosine=cos(d,ref)))
                out_v = out_v + CFG*(d - ref)
            x = model.sch.step(out_v, t, x, return_dict=False)[0]
        rgb = model.decode(x)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        cache_clip(out, method, rgb)
        log(out/f"{method}.json", dict(method=method, eta=CFG, tau=tau, nfe=model.count-count,
                                       peak_mib=round(torch.cuda.max_memory_allocated()/2**20),
                                       seconds=elapsed, injection=changes))
        print(method, elapsed, "s", model.count-count, "NFE", flush=True)


if __name__ == "__main__":
    main()
