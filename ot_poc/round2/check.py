"""Independent consistency tests for saved second-round outputs. No GPU required."""
import argparse
from contextlib import closing
import hashlib
from pathlib import Path
import sys
import unittest
import imageio_ffmpeg as ffmpeg
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from measure import evaluation_mask,reduce_mask,load,read_csv,MAIN
from analyze_b import diagnostic,dot,ler
D=ROOT/"data"
A,B,C=(D/q for q in "ABC")


class Check(unittest.TestCase):
    def test_setup(self):
        old=load(ROOT.parent/"run/setup.json")
        new=load(D/"setup.json")
        for key in ("model","cfg","seed","source_sha256","noise_sha256","sigmas","prompts","steps","mask","scale"):
            self.assertEqual(new[key],old[key])
        self.assertFalse(new["astd"])
        self.assertTrue(load(B/"prefix.json")["equal"])
        self.assertEqual(new["source_sha256"],hashlib.sha256(np.load(ROOT.parent/"input/car.npy").tobytes()).hexdigest())

    def test_a_and_selection(self):
        opts=load(A/"grid.json")
        data={r["id"]:r for r in read_csv(A/"videos.csv")}
        for name,(base,eta,start,end,reuse) in opts.items():
            row=data[name]
            self.assertEqual([base,eta,start,end],[row["base"],float(row["eta"]),int(row["first"]),int(row["last"])])
            if not reuse:
                rec=load(A/(name+".json"))
                self.assertEqual(rec["active"],list(range(start,end+1)))
                self.assertEqual(rec["nfe"],40+(end-start+1 if eta!=5 else 0))
        result=load(C/"selection.json")
        r=data[result["key"]]
        self.assertAlmostEqual(float(r["range_fraction"]),result["fraction"],places=10)
        self.assertEqual(float(r["eta"]),load(C/"design.json")["eta"])
        self.assertTrue(.25<=result["fraction"]<=.75)
        np.testing.assert_array_equal(np.load(A/(result["key"]+".npy")),np.load(C/"42_0_FS.npy"))

    def test_vectors(self):
        rows=read_csv(B/"vectors.csv")
        from_prior={(int(r["step"]),float(r["tau"]),r["method"]):r for r in read_csv(ROOT.parent/"run/directions.csv")}
        diffs=[]
        for r in rows:
            self.assertAlmostEqual(float(r["rel_fs_pp"]),float(r["linear_pp"])+float(r["quadratic_pp"]),places=9)
            if r["r_perp"]:
                h=float(r["sigma"])**2*float(r["tj"])
                sn=1+h*float(r["r_parallel"])
                angle=np.arctan2(h*float(r["r_perp"]),sn)
                self.assertAlmostEqual(float(r["j_rotation"]),2*np.sin(angle/2),places=9)
            i=int(r["step"])
            if int(r["offset"])==42000 and i in MAIN and r["arm"] in ("D01","D03","D05","B1","R03","R05","B0"):
                k="OT" if r["arm"].startswith("D") else "FS" if r["arm"]=="B0" else "Random"
                ref=from_prior[(i,float(r["tn"]) or .03,k)]
                diffs.append(abs(float(r["ler"])-float(ref["ler"])))
        self.assertEqual(len(diffs),35)
        print("Previous LER max difference",max(diffs))
        self.assertLess(max(diffs),1e-5)
        for arm in ["B0","B1","B2","B3","B4","B5","B6"]:
            count=sum(r["arm"]==arm and int(r["primary"]) for r in rows)
            self.assertEqual(count,15 if arm in ("B1","B5","B6") else 5)

    def test_vjp_bilinear_identity(self):
        rng=np.random.default_rng(42)
        d=rng.normal(size=(1,5,32,56))
        a,b=rng.normal(size=(2,*d.shape))*.01
        g=(~reduce_mask(evaluation_mask()))[None]
        u=(g-ler(d))*d
        j=lambda v:a*dot(b,v)
        jt=lambda v:b*dot(a,v)
        h=.03
        proxy=diagnostic(d,j(d),j(u),h,ler(d))
        for name,fn in [("jvp_first_pp",j),("vjp_first_pp",jt)]:
            eps=1.e-4
            central=100*h*(ler(d+eps*fn(d))-ler(d-eps*fn(d)))/(2*eps)
            self.assertAlmostEqual(proxy[name],central,places=8)
        rows=read_csv(B/"bilinear.csv")
        self.assertEqual(len(rows),42)
        prev=read_csv(B/"vectors.csv")
        for r in rows:
            if float(r["fd"])==.01:
                p=next(x for x in prev if x["step"]==r["step"] and x["offset"]==r["offset"] and x["arm"]=="D03")
                self.assertAlmostEqual(float(p["change_ler_pp"]),float(r["jvp_actual_pp"]),places=9)

    def test_fairness(self):
        design=load(C/"design.json")
        rows=read_csv(C/"videos.csv")
        self.assertEqual(len(rows),13)
        hashes={}
        ratios=[]
        for r in rows:
            meta=load(C/(r["id"]+".json"))
            self.assertFalse(meta["astd"])
            self.assertEqual(meta["params"],design["arms"][r["method"]])
            self.assertEqual(meta["positions"],list(range(0,20,3)))
            self.assertEqual(meta["eta"],design["eta"])
            hashes.setdefault(meta["seed"],set()).add(meta["noise_sha256"])
            n,d,j=meta["params"]
            self.assertEqual(meta["nfe"],60+7*(4*bool(n)+2*bool(j)))
            if "reused" in meta:
                self.assertEqual(meta["active"],list(range(20)))
            else:
                self.assertEqual([s["i"] for s in meta["injection"]],list(range(20)))
                for a in meta["injection"]:
                    ratios.append(abs(a["ratio"]-1))
                    if a["i"] not in meta["positions"]:
                        self.assertAlmostEqual(a["cos"],1.,places=5)
        print("Max norm ratio error",max(ratios))
        self.assertLess(max(ratios),1.e-5)
        self.assertEqual(hashes[42],{load(D/"setup.json")["noise_sha256"]})
        self.assertEqual(hashes[43],{load(D/"control43/white.json")["noise_sha256"]})
        self.assertNotEqual(hashes[42],hashes[43])
        self.assertEqual(len(read_csv(C/"pairs.csv")),21)

    def test_video_scores(self):
        src=np.load(ROOT.parent/"input/car.npy")
        roi=evaluation_mask()
        def sign(a):
            r,g,b=np.moveaxis(a.astype(float),-1,0)
            return (2*r-g-b)/510
        for r in read_csv(C/"videos.csv")+read_csv(C/"vs_white.csv"):
            ref=src
            if "reference" in r:
                ref=np.load(D/"control43/white.npy" if r["reference"]=="white_43" else ROOT.parent/"run/white_prompt.npy")
            v=np.load(C/(r["id"]+".npy"))
            diff=sign(v)-sign(ref)
            self.assertAlmostEqual(diff[roi].mean(),float(r["red_gain"]),places=10)
            leak=np.abs(diff[~roi]).mean()/(np.abs(diff[roi]).mean()+1.e-12)
            self.assertAlmostEqual(leak,float(r["color_leak"]),places=10)
            mse=((v[~roi].astype(float)-ref[~roi])**2).mean()
            self.assertAlmostEqual(10*np.log10(255**2/mse),float(r["bg_psnr"]),places=9)
            series=(diff*roi).sum((1,2))/roi.sum((1,2))
            self.assertAlmostEqual(np.abs(np.diff(series)).mean(),float(r["flicker"]),places=10)

    def test_mp4(self):
        items=sorted(D.rglob("*.mp4"))
        for path in items:
            with closing(ffmpeg.read_frames(str(path))) as video:
                meta=next(video)
                self.assertEqual(meta["fps"],12.)
                self.assertEqual(sum(1 for _ in video),17)
        print("Verified mp4 count",len(items))
        self.assertEqual(len(items),28)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=D)
    args=p.parse_args()
    D=args.out
    A,B,C=(D/q for q in "ABC")
    unittest.main(argv=[sys.argv[0]],verbosity=2)
