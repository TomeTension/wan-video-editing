"""Second-round experiments. Each stage is resumable. The first run is read-only."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from engine import CFG, SEED, STEPS, HERE, cache_clip
from experiment import Wan, log
import numpy as np
import torch


def sha(t):
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("stages", nargs="+", choices=["A", "B", "C", "control43"])
    p.add_argument("--out", type=Path, default=ROOT/"data")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    last = time.perf_counter()
    m = Wan(HERE/"run")
    old = json.loads((HERE/"run/setup.json").read_text(encoding="utf8"))
    assert sha(m.x0) == old["noise_sha256"] and m.config["source_sha256"] == old["source_sha256"]
    cfg = dict(m.config)
    cfg.update(astd=False, model_setup="ot_poc/run/setup.json", evaluation_mask_in_generation=False)
    log(args.out/"setup.json",cfg)
    print("Model ready, same source and initial noise.", round(time.perf_counter()-last,1), flush=True)
    for stage in args.stages:
        start = time.perf_counter()
        importlib.invalidate_caches()
        module = importlib.import_module({"A":"windows_a","B":"geometry_b","C":"videos_c",
                                          "control43":"controls43"}[stage])
        module.run(m,args.out)
        print(stage,"done", round(time.perf_counter()-start,1), flush=True)


if __name__ == "__main__":
    main()
