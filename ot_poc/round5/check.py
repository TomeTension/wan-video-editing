"""R5 offline checks on saved Wan states, no weight loading."""
import argparse
from contextlib import closing
from pathlib import Path
import sys
import unittest

import imageio_ffmpeg
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
POC=HERE.parent
sys.path.insert(1,str(POC/"round3/new"))
import bf16_joint as sec
from analyze import load,sha,score,weights,clean,METHODS
from measure import read_csv

ROOT=HERE/"data"


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=load(ROOT/"bf16_report.json")
        cls.log=load(ROOT/"probe_calls.json")
        cls.live=load(ROOT/"live/bf16_report.json")
        cls.metrics=read_csv(ROOT/"estimators.csv")
        cls.doc,cls.anchor,cls.states=sec.archive_data(POC/"joint",(4,5,11))

    def test_sources(self):
        for filename,h in self.log["sha256"].items():
            self.assertEqual(sha(POC.parent/filename),h)
        self.assertEqual(sha(ROOT/"probe_calls.npz"),self.log["probe_sha256"])
        self.assertEqual(self.doc["input"],self.raw["input"])
        self.assertEqual(self.doc["input"],self.live["input"])
        self.assertEqual([r["step"] for r in self.raw["steps"]],[4,5,11])
        self.assertEqual(self.raw["new_nfe"],9)
        self.assertEqual(self.raw["probe_nfe"],6)
        self.assertEqual(self.raw["replay_nfe"],3)
        self.assertFalse(self.raw["astd"])
        for r in self.raw["steps"]:
            proposal=self.doc["steps"][r["step"]]
            self.assertEqual((r["w"],r["b"]),(proposal["proposal_w"],proposal["proposal_b"]))
            self.assertAlmostEqual(r["old"]["fit_error"],proposal["fit_error"],places=6)

    def test_input_geometry(self):
        inputs=load(ROOT/"input_only.json")
        self.assertEqual(inputs["new_nfe"],0)
        def quant(x):
            return torch.from_numpy(x).bfloat16().float().numpy()
        with np.load(ROOT/"probe_calls.npz") as bank:
            for r,cpu in zip(self.raw["steps"],inputs["steps"],strict=True):
                i=r["step"]
                yf,yc=[self.states[i][j][1] for j in (1,4)]
                qf,qc=quant(yf),quant(yc)
                for name,probe in [("ray",quant(2*yc-yf)),("grid",quant(2*qc-qf))]:
                    self.assertEqual(r[name]["status"],"ok")
                    self.assertFalse(np.array_equal(probe,qc) or np.array_equal(probe,qf))
                    idx=next(v["n"] for v in self.log["calls"] if v["proposal_step"]==i and v["kind"]==name)
                    np.testing.assert_array_equal(probe,bank[f"x{idx}"])
                    mid=np.linalg.norm((qf.astype(float)+probe)*.5-qc)/np.linalg.norm(qc.astype(float)-qf)
                    self.assertAlmostEqual(mid,r[name]["midpoint_defect"],places=6)
                    self.assertAlmostEqual(mid,cpu[name]["midpoint_defect"],places=6)
                self.assertLessEqual(r["grid"]["midpoint_defect"],r["ray"]["midpoint_defect"])
        self.assertTrue(load(ROOT/"self_test.json")["passed"])

    def test_truth_used_after_mirrors(self):
        # Guard transfer of each held-out v_C and replay all real saved inputs in order.
        data=self.states
        calls=self.log["calls"]
        with np.load(ROOT/"probe_calls.npz") as bank:
            class Replay:
                count=0
                def v(inner,x,i,c):
                    entry=calls[inner.count]
                    self.assertEqual((i,c),(entry["model_step"],entry["condition"]))
                    np.testing.assert_array_equal(x,bank["x"+str(inner.count)])
                    inner.count+=1
                    return bank["v"+str(inner.count-1)]
            replay=Replay()
            seen=[]
            def guard(x):
                for j,(step,group) in enumerate(data.items()):
                    if x is group[4][2]:
                        self.assertEqual(replay.count,3*(j+1))
                        seen.append(step)
                return x
            report=sec.archive_eval(self.doc,self.anchor,data,"both",wan=replay,to_device=guard,check=True)
            self.assertEqual(seen,[4,5,11])
            self.assertEqual(report["new_nfe"],9)
            for ref,test in zip(self.raw["steps"],report["steps"],strict=True):
                for name in METHODS:
                    for k in ("fit_error","motion_error","motion_cos","metric_ratio"):
                        self.assertAlmostEqual(ref[name][k],test[name][k],places=5)

    def test_metrics_and_zero(self):
        self.assertEqual(len(self.metrics),12)
        cfg=self.doc["settings"]
        with np.load(ROOT/"probe_calls.npz") as bank:
            for i,group in self.states.items():
                s=self.doc["input"]["sigmas"][i+1]
                f0,ff,fq,fc=[clean(group[j][1],group[j][2],s) for j in (0,1,3,4)]
                r=ff-f0
                wc=weights(r,cfg)
                p=self.doc["steps"][i]
                for row in [x for x in self.metrics if int(x["step"])==i]:
                    name=row["method"]
                    if name=="Zero":
                        self.assertEqual(float(row["motion_error"]),1)
                        self.assertEqual(row["motion_cos"],"")
                        continue
                    if name=="Original":
                        b=p["proposal_b"]/cfg["radius"]
                        w=p["proposal_w"]
                        pred=(1-w)*f0+(w-b)*ff+b*fq
                    else:
                        idx=next(v["n"] for v in self.log["calls"] if v["proposal_step"]==i and v["kind"]==name.lower())
                        pred=group[4][1].astype(float)-.5*s*(group[1][2].astype(float)+bank[f"v{idx}"])
                    stats=score(r,fc-ff,pred-ff,wc)
                    for field in ("fit_error","motion_error","motion_cos","metric_ratio"):
                        self.assertAlmostEqual(stats[field],float(row[field]),delta=3e-6)
                    self.assertLessEqual(float(row["best_scalar_error_floor"]),float(row["motion_error"])+1e-6)
                    self.assertEqual(stats["targets_met"],int(row["targets_met"]))

    def test_rank_one(self):
        rows=read_csv(ROOT/"gram_checks.csv")
        self.assertEqual(len(rows),9)
        for row in rows:
            self.assertGreaterEqual(float(row["min_eigenvalue"]),-1e-8)
            self.assertLess(float(row["secant_error"]),1e-10)
            self.assertLess(float(row["orthogonal_change"]),1e-10)
            self.assertLess(float(row["max_gram_error"]),1e-5)
            self.assertAlmostEqual(float(row["predicted_metric"])/float(row["reported_metric"]),1,places=5)

    def test_precision_reference(self):
        reference=read_csv(POC/"round4/data/precision.csv")
        actual=read_csv(ROOT/"r4_precision.csv")
        self.assertEqual([r["phase"] for r in actual],["C0","C1","C2"])
        for row,base in zip(actual,reference,strict=True):
            self.assertAlmostEqual(float(row["fit_error"]),float(base["fit"]),places=10)
        for k in ("fit_error","motion_error","motion_cos","metric_ratio"):
            self.assertAlmostEqual(float(actual[0][k]),self.raw["steps"][0]["old"][k],places=6)

    def test_live_policy(self):
        l=self.live
        self.assertEqual((l["method"],l["nfe"],l["probed"],l["accepted"]),("grid",65,1,0))
        self.assertEqual(l["nfe"],60+sum(x["extra_nfe"] for x in l["steps"]))
        for k in ("eta","trigger","radius","block","ridge","softness","tol","min_gain","fast"):
            self.assertEqual(l["settings"][k],self.doc["settings"][k])
        self.assertEqual(l["settings"]["budget"],1)
        row,=[r for r in l["steps"] if "band" in r]
        self.assertEqual((row["step"],row["reason"]),(4,"nonlinear_preview"))
        self.assertGreater(row["fit_error"],.1)
        self.assertEqual(row["fit_error"],self.raw["steps"][0]["grid"]["fit_error"])
        self.assertTrue(all(not x["accepted"] and x["scale"]==1 for x in l["steps"]))
        self.assertEqual((row["proposal_w"],row["proposal_b"]),(self.doc["steps"][4]["proposal_w"],self.doc["steps"][4]["proposal_b"]))

    def test_live_video(self):
        output=ROOT/"live/grid"
        baseline=POC/"round2/data/A/T2"
        for ext in (".npy",".mp4"):
            self.assertEqual(sha(output.with_suffix(ext)),sha(baseline.with_suffix(ext)))
        np.testing.assert_array_equal(np.load(output.with_suffix(".npy")),np.load(baseline.with_suffix(".npy")))
        with closing(imageio_ffmpeg.read_frames(str(output.with_suffix(".mp4")))) as stream:
            meta=next(stream)
            self.assertEqual((meta["size"],meta["fps"]),((448,256),12))
            self.assertEqual(sum(1 for _ in stream),17)
        videos=read_csv(ROOT/"videos.csv")
        for r in ("white","source"):
            fs,grid=[v for v in videos if v["reference"]==r]
            for metric in ("red_gain","bg_red_abs","bg_psnr","bg_ssim","bg_mae","color_leak","flicker"):
                self.assertEqual(fs[metric],grid[metric])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--run",type=Path,default=ROOT)
    ROOT=cli.parse_args().run
    unittest.main(argv=["check.py"],verbosity=2)
