"""Check the captured counterfactual experiments and test nonhistorical plotting cases offline."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import imageio_ffmpeg
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
POC = HERE.parent
ROOT = HERE/"data"
sys.path[:0] = [str(POC/"round3"),str(POC)]
from measure import evaluation_mask, load, read_csv, save_csv
from plots import summary,maps


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = load(ROOT/"ab.json")
        cls.prec = load(ROOT/"precision_run.json")
        cls.traj = load(POC/"joint/adaptive.json")
        cls.base = POC/"round2/data/A/T2.npy"

    def test_provenance_and_prefix(self):
        m=self.meta
        self.assertEqual(sha(self.base),m["baseline_sha256"])
        self.assertEqual(sha(POC/"joint/calls.npz"),m["source_trace_sha256"])
        self.assertEqual(sha(ROOT/"states.npz"),m["states_sha256"])
        self.assertEqual(m["states_sha256"],self.prec["source_states"])
        self.assertEqual(sha(ROOT/"fp32.npz"),self.prec["fp32_sha256"])
        self.assertEqual(m["prefix_matches"],15)
        self.assertFalse(m["astd"])
        step = self.traj["steps"][m["event_step"]]
        self.assertEqual((m["w"],m["b"]),(step["proposal_w"],step["proposal_b"]))
        self.assertAlmostEqual(m["scale"],np.hypot(m["w"],m["b"]))
        self.assertAlmostEqual(m["angle_deg"],np.rad2deg(np.arctan2(m["b"],m["w"])))
        with np.load(ROOT/"states.npz") as s,np.load(POC/"joint/calls.npz") as trace:
            for key,n in zip("0FQC",(15,16,18,19)):
                np.testing.assert_array_equal(s["y"+key],trace[f"x{n}"])
                np.testing.assert_array_equal(s["v"+key],trace[f"v{n}"])

    def test_interventions(self):
        m=self.meta
        self.assertEqual(m["total_new_nfe"],sum(r["new_nfe"] for r in m["runs"].values())+m["B_nfe"])
        self.assertEqual(m["B_nfe"],2)
        for i in range(4):
            arm=m["runs"]["A"+str(i)]
            self.assertAlmostEqual(arm["scale"],m["scale"] if i in (1,3) else 1.)
            self.assertAlmostEqual(arm["angle_deg"],m["angle_deg"] if i in (2,3) else 0.)
            self.assertEqual(arm["new_nfe"],[0,45,45,44][i])
            if i:
                self.assertEqual(arm["suffix_fs"],list(range(m["event_step"]+1,20)))
                self.assertAlmostEqual(arm["actual_norm_ratio"],arm["scale"],places=6)
        with np.load(ROOT/"states.npz") as s:
            f=s["yF"].astype(float)
            w,b,c=[s["y"+k].astype(float) for k in "WBC"]
            self.assertLess(np.linalg.norm(c-w-b+f)/np.linalg.norm(c-f),.002)

    def test_fp32_and_identity(self):
        self.assertFalse(self.prec["tf32"] or self.prec["autocast"])
        self.assertEqual(self.prec["forward_per_block"],12)
        self.assertTrue(all(self.prec["C0_exact"].values()))
        data=load(ROOT/"decomposition.json")
        with np.load(ROOT/"states.npz") as bank,np.load(ROOT/"fp32.npz") as fp:
            for key in fp.files:
                self.assertTrue(np.isfinite(fp[key]).all())
                self.assertEqual(fp[key].dtype,np.float32)
                self.assertTrue(np.any((fp[key].view(np.uint32)&65535)!=0))
            for mode in ["C0","C1","C2"]:
                item=data[mode]
                F=[]
                for k in "0FQCWB":
                    v=bank["v"+k] if mode=="C0" else fp[mode+"_"+k]
                    F.append((bank["y"+k]-np.float32(self.meta["sigma_next"])*v).astype(float))
                zero,fs,q,c,w,b=F
                alpha=self.meta["w"]
                beta=self.meta["b"]/self.meta["radius"]
                pred=(1-alpha)*zero+(alpha-beta)*fs+beta*q
                err=c-pred
                norm=np.linalg.norm(fs-zero)
                self.assertAlmostEqual(np.linalg.norm(err)/norm,item["fit"],places=10)
                parts=[w-((1-alpha)*zero+alpha*fs),b-((1-beta)*fs+beta*q),c-w-b+fs]
                np.testing.assert_allclose(sum(parts),err,atol=1e-12)
                gram=np.array([[np.vdot(a,z) for z in parts] for a in parts])
                np.testing.assert_allclose(gram,item["gram"],atol=1e-12)
                self.assertAlmostEqual(gram.sum()/norm**2,item["fit"]**2,places=12)
        self.assertAlmostEqual(data["C0"]["fit"],self.traj["steps"][4]["fit_error"],places=6)

    def test_decoded_metrics(self):
        mask=evaluation_mask()
        def redness(rgb):
            x=rgb.astype(float)
            return (2*x[...,0]-x[...,1]-x[...,2])/510
        for row in read_csv(ROOT/"videos.csv"):
            source=POC/("input/car.npy" if row["reference"]=="source" else "run/white_prompt.npy")
            method=row["method"]
            file=self.base if method=="A0" else ROOT/(method+".npy")
            self.assertEqual(sha(file),self.meta["runs"][method]["sha256"])
            delta=redness(np.load(file))-redness(np.load(source))
            self.assertAlmostEqual(np.mean(delta[mask]),float(row["red_gain"]),places=10)
            self.assertAlmostEqual(np.mean(abs(delta[~mask])),float(row["bg_red_abs"]),places=10)
            self.assertAlmostEqual(np.mean(delta[~mask]**2),float(row["bg_red_sq"]),places=10)

    def test_media(self):
        for name,size in [("A1",(448,256)),("A2",(448,256)),("A3",(448,256)),("compare",(944,762))]:
            with closing(imageio_ffmpeg.read_frames(str(ROOT/(name+".mp4")))) as stream:
                info=next(stream)
                self.assertEqual(tuple(info["size"]),size)
                self.assertEqual(info["fps"],12)
                self.assertEqual(sum(1 for _ in stream),17)
        for name in ("summary","compare"):
            with Image.open(ROOT/(name+".png")) as im:
                im.verify()

    def test_event_and_budget(self):
        log=load(ROOT/"budget.json")
        self.assertEqual(log["first_upcrossing"],self.meta["event_step"])
        self.assertEqual(log["new_model_calls"],0)
        self.assertEqual([v["equivalent_nfe"] for v in log["experiments"]],[60,64,72])
        self.assertTrue(all(v["same_final_latent"] for v in log["experiments"]))
        self.assertEqual(log["experiments"][1]["probed"],[self.meta["event_step"]])

    def test_plot_cases(self):
        # Plot fixtures are temporary and never enter the archived metrics.
        joint=POC/"joint"
        for n in [0,1]:
            with tempfile.TemporaryDirectory(dir=ROOT) as temp:
                folder=Path(temp)
                info=load(joint/"adaptive.json")
                info.update(accepted=n,probed=n,nfe=60+4*n)
                info["input"]["seed"]=101
                info["settings"]["eta"]=1.5
                (folder/"adaptive.json").write_text(json.dumps(info),encoding="utf8")
                traj=read_csv(joint/"trajectory.csv")
                for row in traj:
                    row["probed"]=row["accepted"]=str(n==1 and row["step"]=="4")
                save_csv(folder/"trajectory.csv",traj)
                if n:
                    row=read_csv(joint/"candidates.csv")[0]
                    row["accepted"]="True"
                    save_csv(folder/"candidates.csv",[row])
                    with np.load(joint/"energy.npz") as bank:
                        np.savez(folder/"energy.npz",**{k:bank[k] for k in bank.files if k.endswith("_4")})
                summary(folder)
                maps(folder)
                for p in ["coverage.png","previews.png"]:
                    with Image.open(folder/p) as im:
                        im.verify()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,default=ROOT)
    ROOT=p.parse_args().run
    unittest.main(argv=["check.py"],verbosity=2)
