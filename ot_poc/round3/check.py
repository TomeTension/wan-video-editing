"""Verify the recorded run offline. No diffusion network is loaded."""
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import math
import unittest
import imageio_ffmpeg
import numpy as np
import torch
from analyze import POC,PROJECT,algo,groups,load,norm,unit,read_csv,T2,FULL,evaluation_mask,measure

ROOT=POC/"joint"
HISTORICAL=False


def blocks(x,block):
    _,c,t,h,w=x.shape
    return x.reshape(c,t,h//block,block,w//block,block).transpose(1,2,4,0,3,5).reshape(-1,c*block*block)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d,cls.pre=groups(ROOT)
        cls.a=load(ROOT/"adaptive.json")
        cls.calls=load(ROOT/"calls.json")
        cls.stats=load(ROOT/"analysis.json")
        cls.traj=read_csv(ROOT/"trajectory.csv")
        cls.candidates=read_csv(ROOT/"candidates.csv") if (ROOT/"candidates.csv").exists() else []

    def test_fingerprint(self):
        self.assertEqual(digest(PROJECT/"wan_adaptive.py"),self.calls["sha256"])
        self.assertEqual(digest(T2.with_suffix(".npy")),self.calls["baseline_sha256"])
        self.assertEqual(digest(ROOT/"joint.npy"),self.calls["joint_sha256"])
        prior=load(ROOT/"setup.json")
        for k,v in self.a["input"].items():
            old=prior[k]
            if k=="scheduler":
                old["_use_default_values"]=sorted(old.get("_use_default_values",[]))
            self.assertEqual(v,old)
        settings=self.a["settings"]
        self.assertFalse(self.calls["astd"])
        self.assertEqual(settings["mode"],"joint")

    def test_timing_and_budget(self):
        self.assertEqual(self.calls["decodes"],1)
        self.assertEqual(len(self.calls["calls"]),self.a["nfe"])
        self.assertEqual(self.a["nfe"],60+sum(r["extra_nfe"] for r in self.a["steps"]))
        self.assertLessEqual(self.a["nfe"],60+self.a["settings"]["budget"]*4)
        self.assertEqual(len(self.traj),20)
        self.assertEqual(len(self.pre),self.a["probed"])
        steps=self.a["steps"]
        self.assertEqual(sorted(self.pre),[r["step"] for r in steps if r["probed"]])
        self.assertLessEqual(len(self.pre),self.a["settings"]["budget"])
        self.assertEqual(sum(r["accepted"] for r in steps),self.a["accepted"])
        self.assertEqual(sorted(int(c["step"]) for c in self.candidates),
                         sorted(i for i,v in self.pre.items() if len(v)==5))
        for i,calls in self.pre.items():
            self.assertIn([r[0] for r in calls],([3,3,2],[3,3,2,3],[3,3,2,3,3]))
            self.assertEqual(steps[i]["extra_nfe"],len(calls)-1)
            if len(calls)<5:
                self.assertFalse(steps[i]["accepted"])

    def test_proposals_against_original_solver(self):
        if not self.candidates:
            return
        a=-unit(unit(self.d[0])+unit(self.d[1]))
        opt=SimpleNamespace(**self.a["settings"])
        for i,bucket in self.pre.items():
            if len(bucket)!=5:
                continue
            row=self.a["steps"][i]
            s=self.a["input"]["sigmas"][i+1]
            z0,zf,zq,zc=[bucket[k][1]-np.float32(s)*bucket[k][2] for k in (0,1,3,4)]
            g=unit((bucket[0][2]-bucket[2][2]).astype(float))
            r,t,rc=(zf-z0).astype(float),((zq-zf)/np.float32(opt.radius)).astype(float),(zc-z0).astype(float)
            plan,stats=algo.plan(r,t,a,g,row["risk"],opt)
            self.assertIsNotNone(plan)
            self.assertAlmostEqual(plan["w"],row["proposal_w"],places=5)
            self.assertAlmostEqual(plan["b"],row["proposal_b"],places=5)
            np.testing.assert_allclose(stats["gram"],row["gram"],rtol=2e-5,atol=1e-6)
            self.assertGreaterEqual(np.linalg.eigvalsh(row["gram"])[0],0)
            result,info=algo.assess(r,rc,a,g,plan,opt)
            if HISTORICAL:
                self.assertEqual(result,row["accepted"])
                self.assertEqual(info["reason"],row["reason"])
            self.assertEqual(row["accepted"],row["reason"]=="accepted")
            self.assertLessEqual(row["proposed_scale"],1+1.e-6)
            self.assertAlmostEqual(info["fit_error"],row["fit_error"],places=5)
            # Independently group channels and spatial cells.
            def cost(x):
                xs=blocks(x,opt.block)
                return np.mean(np.sqrt(np.mean(xs*xs,axis=1)+plan["eps"]**2)-plan["eps"])
            rc_norm=rc/min(1.,info["guard_ratio"],info["anchor_ratio"])
            detail=next(z for z in self.candidates if int(z["step"])==i)
            self.assertEqual(detail["accepted"]=="True",row["accepted"])
            self.assertAlmostEqual(1-cost(rc_norm)/cost(r),float(detail["offline_local_gain"]),places=6)
            # Use the same BF16 conversion as the inputs to Wan.
            yf,yc=[bucket[k][1] for k in (1,4)]
            df=torch.from_numpy(yc).bfloat16().float()-torch.from_numpy(yf).bfloat16().float()
            self.assertAlmostEqual(float(detail["bf16_changed_fraction"]),float((df!=0).float().mean()),places=6)
            self.assertAlmostEqual(float(detail["bf16_input_delta_distortion"]),norm(df.numpy().astype(float)-(yc-yf))/norm((yc-yf).astype(float)),places=5)

    def test_support_and_ler(self):
        roi=evaluation_mask()[::4].reshape(5,32,8,56,8).mean((2,4))>=.5
        vals=[]
        for d,row in zip(self.d,self.traj,strict=True):
            e=blocks(d,self.a["settings"]["block"])
            z=np.linalg.norm(e,axis=1)
            area=np.mean(z)**2/np.mean(z**2)
            ler=(d[0][:,~roi]**2).sum()/(d*d).sum()
            vals.append((area,ler))
            self.assertAlmostEqual(area,float(row["support"]),places=5)
            self.assertAlmostEqual(ler,float(row["raw_ler"]),places=8)
        self.assertAlmostEqual(np.corrcoef(np.array(vals).T)[0,1],self.stats["support_vs_ler"]["all"]["pearson"],places=6)

    def test_commit_and_video(self):
        for row in self.a["steps"]:
            w,b=(row["proposal_w"],row["proposal_b"]) if row["accepted"] else (1.,0.)
            self.assertEqual((w,b),(row["w"],row["b"]))
            self.assertAlmostEqual(row["scale"],math.hypot(w,b))
            self.assertAlmostEqual(row["angle_degrees"],math.degrees(math.atan2(b,w)))
            if row["accepted"]:
                self.assertTrue(row["probed"])
                self.assertEqual(len(self.pre[row["step"]]),5)
        meta=self.a["input"]
        with closing(imageio_ffmpeg.read_frames(str(ROOT/"joint.mp4"))) as stream:
            info=next(stream)
            self.assertEqual(info["size"],(meta["width"],meta["height"]))
            self.assertEqual(info["fps"],load(ROOT/"setup.json")["fps"])
            self.assertEqual(len(list(stream)),meta["frames"])

    def test_scores(self):
        mask=evaluation_mask()
        video=np.load(ROOT/"joint.npy")
        rows=read_csv(ROOT/"videos.csv")
        for ref,path in [("source",POC/"input/car.npy"),("white",POC/"run/white_prompt.npy")]:
            scores,_=measure(np.load(path),video,mask)
            row=next(r for r in rows if r["reference"]==ref and r["method"]=="Joint")
            for key,v in scores.items():
                self.assertAlmostEqual(float(row[key]),v,places=9)

    def test_historical_round3(self):
        if not HISTORICAL:
            self.skipTest("Pass --historical to pin the default round-3 results.")
        self.assertEqual(sorted(self.pre),[4,5,11])
        self.assertEqual(self.a["accepted"],0)
        self.assertEqual(self.a["settings"]["eta"],load(T2.with_suffix(".json"))["eta"])
        self.assertTrue(all(row["scale"]==1 and row["angle_degrees"]==0 for row in self.a["steps"]))
        self.assertIsNone(self.stats["online_gain_vs_applied_direction_drop_pp"]["pearson"])
        np.testing.assert_array_equal(np.load(ROOT/"joint.npy"),np.load(T2.with_suffix(".npy")))
        self.assertEqual(digest(ROOT/"joint.mp4"),digest(T2.with_suffix(".mp4")))
        for band,idx in zip(self.a["bands"],sorted(self.pre)):
            self.assertEqual(idx,min(i for i in range(band[0],band[1]+1) if self.a["steps"][i]["risk"]>0))
        old=read_csv(POC/"round2/data/C/videos.csv")
        rows=read_csv(ROOT/"videos.csv")
        for label,reference in (("FS","42_0_FS"),("Joint","42_0_FS"),("FullOT","42_42000_FullOT")):
            row=next(r for r in rows if r["reference"]=="source" and r["method"]==label)
            prev=next(r for r in old if r["id"]==reference)
            for key in ("red_gain","bg_psnr","bg_mae","bg_ssim","color_leak","flicker","bg_red_abs","fg_red_abs"):
                self.assertAlmostEqual(float(row[key]),float(prev[key]),places=9)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,default=ROOT)
    parser.add_argument("--historical",action="store_true",help="Also compare against archived seed-42 results.")
    args=parser.parse_args()
    ROOT=args.run
    HISTORICAL=args.historical
    unittest.main(argv=["check.py"],verbosity=2)
