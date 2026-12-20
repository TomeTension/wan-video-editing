"""Evaluate the original gate with a one-probe budget using exact archived model outputs only."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from engine import MODEL, UniPCMultistepScheduler, torch
import wan_adaptive as ad
from run_ab import first_expansion,read
from experiment import log


class Archive:
    def __init__(self,root,doc):
        self.sch = UniPCMultistepScheduler.from_pretrained(MODEL/"scheduler",local_files_only=True)
        self.sigmas = doc["input"]["sigmas"]
        self.cache = {}
        self.count = 0
        with np.load(root/"calls.npz") as bank:
            for row in read(root/"calls.json")["calls"]:
                x,v = (torch.from_numpy(bank[key+str(row["n"])]).cuda() for key in ("x","v"))
                self.cache.setdefault((row["step"],row["condition"]),[]).append((x,v))
        self.x0 = self.cache[(0,3)][0][0]

    def v(self,x,i,c):
        predictions = [v for state,v in self.cache[(i,c)] if torch.equal(x,state)]
        if len(predictions)!=1:
            raise RuntimeError(f"Cannot uniquely replay this state at step {i}, condition {c}")
        self.count+=1
        return predictions[0].clone()


@torch.inference_mode()
def run(out):
    root = HERE.parent/"joint"
    doc = read(root/"adaptive.json")
    k,threshold = first_expansion(doc["steps"],doc["settings"]["trigger"])
    archive = Archive(root,doc)
    expected = None
    rows = []
    for budget in (0,1,doc["settings"]["budget"]):
        opt = SimpleNamespace(**{**doc["settings"],"budget":budget})
        x,res = ad.rollout(archive,doc["cfg"],opt)
        if expected is None:
            expected = x
        assert torch.equal(x,expected)
        probes = [r for r in res["steps"] if r["probed"]]
        if budget==1:
            assert [r["step"] for r in probes]==[k]
        rows.append(dict(budget=budget,probed=[r["step"] for r in probes],
                         reasons=[r["reason"] for r in probes],accepted=res["accepted"],
                         equivalent_nfe=res["nfe"],same_final_latent=True))
    out.mkdir(parents=True,exist_ok=True)
    report = dict(new_model_calls=0,first_upcrossing=k,threshold=threshold,experiments=rows)
    log(out/"budget.json",report)
    print(json.dumps(report))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=HERE/"data")
    run(parser.parse_args().out)
