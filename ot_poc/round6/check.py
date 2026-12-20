"""Offline verification of the R6 archive. No weights or CUDA required."""
import hashlib
import unittest
from contextlib import closing
import numpy as np
import imageio_ffmpeg
from PIL import Image
from archive import (HERE,POC,R3,R4,BASE,SOURCE,WHITE,A3,evaluation_mask,chroma,
                     read_csv,load,sha,groups,identify,reduce_mask)
from analyze import DATA,files,FACTORS,OLD,TOL

VAL=HERE/"validation"
RULE=load(HERE/"protocol.json")
ARMS=DATA/"arms"


def digest(x): return hashlib.sha256(x.tobytes()).hexdigest()


def row(path,**filters):
    match,=[r for r in read_csv(path) if all(r[k]==v for k,v in filters.items())]
    return match


def pixel_check(test,src,y,roi,measured):
    test.assertEqual(y.dtype,np.uint8)
    test.assertEqual(y.shape,(17,256,448,3))
    diff=chroma(y)-chroma(src)
    test.assertAlmostEqual(float(measured["red_gain"]),diff[roi].mean(),places=11)
    test.assertAlmostEqual(float(measured["bg_red_abs"]),np.abs(diff[~roi]).mean(),places=11)
    test.assertAlmostEqual(float(measured["bg_red_sq"]),(diff[~roi]**2).mean(),places=11)
    mae=np.abs(y.astype(np.int16)-src)[~roi].mean()/255.
    test.assertAlmostEqual(float(measured["bg_mae"]),mae,places=11)


class R6(unittest.TestCase):
    def test_01_archives(self):
        doc=load(DATA/"audit.json")
        self.assertEqual(doc["nfe"],0)
        for i,phase in enumerate(("C0","C1","C2")):
            r=row(DATA/"cross_precision.csv",predictor=phase,truth=phase)
            self.assertAlmostEqual(float(r["fit_error"]),float(read_csv(R4/"precision.csv")[i]["fit"]),places=6)
        c=doc["cross"]
        self.assertLess(c["triangle_bound"],c["norm_bound"])
        self.assertLess(c["norm_bound"],c["move_error"])
        self.assertAlmostEqual(1+c["p_over_m"]**2-2*c["cosine"]*c["p_over_m"],c["move_error"]**2,places=6)
        self.assertTrue(abs(doc["reference"]["closure"])<1e-13)
        for rec in read_csv(DATA/"residuals.csv"):
            for field in ("L1_closure","B2_closure"):
                self.assertLess(abs(float(rec[field])),1e-13)

    def test_02_event(self):
        rows=read_csv(DATA/"direction_energy.csv")
        rho=reduce_mask(evaluation_mask()).mean()
        self.assertEqual(len(rows),20)
        for i,r in enumerate(rows):
            self.assertEqual(int(r["step"]),i)
            self.assertAlmostEqual(float(r["rho"]),rho)
            ler=float(r["background"])/float(r["total"])
            self.assertAlmostEqual(ler*rho/((1-ler)*(1-rho)),float(r["bg_over_fg_density"]),places=10)
        threshold=.6*sum(float(r["coverage"]) for r in rows[:2])
        self.assertEqual(next(i for i,r in enumerate(rows) if i>=2 and float(r["coverage"])>threshold),4)
        trace=load(ARMS/"prefix.json")
        self.assertEqual(trace["matched_inputs"],15)
        self.assertEqual(len(trace["history"]),2)
        self.assertEqual(trace["previews"],["0","F","Q","C"])
        with np.load(R3/"calls.npz") as bank:
            for i,g in enumerate(groups()[:5]):
                for item in g:
                    self.assertEqual(digest(bank["x"+str(item["n"])]),trace["inputs"][i])

    def test_03_arms(self):
        recs=read_csv(DATA/"manifest.csv")
        self.assertEqual(sum(int(r["new_calls"]) for r in recs),1123)
        self.assertEqual(len(recs),29)
        for r in recs:
            key=r["arm"]
            self.assertEqual(sha(POC/r["source"]),r["sha256"])
            if key in OLD: continue
            doc=load(ARMS/(key+".json"))
            self.assertEqual((doc["astd"],doc["cfg"],doc["seed"]),(False,5.,42))
            self.assertEqual(digest(np.load(ARMS/(key+"_final.npy"))),doc["final"])
            self.assertEqual([s["step"] for s in doc["steps"]],list(range(5 if key=="reverse" else 0,20)))
            self.assertEqual(doc["nfe"],sum(2 if s["eta"] in (0,5) else 3 for s in doc["steps"]))
            for step in doc["steps"]:
                self.assertEqual(step["eta"],doc["early_eta" if step["step"]<doc["first_late"] else "late_eta"])
        for k,n in (("early",44),("late",56),("through4",45),("strong",40),("reverse",45)):
            self.assertEqual(load(ARMS/(k+".json"))["nfe"],n)

    def test_04_gate(self):
        with np.load(R3/"calls.npz") as bank:
            p=[]
            for g in groups()[:2]:
                _,w,r=identify(bank,g)
                grid=np.square((r-w).astype(float)).reshape(16,5,16,2,28,2).sum((0,3,5))
                p.append(grid/grid.sum())
        q=np.sqrt(p[0]*p[1])
        for k in ("mask","scalar","shift"):
            info=load(ARMS/(k+".json"))
            self.assertEqual(info["event"],4)
            self.assertAlmostEqual(q.sum(),info["overlap"],places=5)
            np.testing.assert_allclose(np.minimum(1.,q.size*q)[None,...],np.load(ARMS/(k+"_weights.npy")),atol=2e-6)
            for j in info["steps"][4:]:
                self.assertAlmostEqual(j["norm"]*j["kappa"]/j["applied_norm"],1.,places=5)

    def test_05_metrics(self):
        mask=evaluation_mask()
        for ref,path in (("source",SOURCE),("white",WHITE)):
            src=np.load(path)
            for k,file in files(DATA).items():
                result=row(DATA/"videos.csv",reference=ref,arm=k)
                pixel_check(self,src,np.load(file),mask,result)

    def test_06_effects(self):
        for r in read_csv(DATA/"factorial.csv"):
            if r["m00"]=="":
                self.assertEqual(r["reference"],"white")
                self.assertEqual(r["interaction"],"")
                continue
            a,b,c,d=(float(r[key]) for key in ("m00","m10","m01","m11"))
            self.assertAlmostEqual(b-a+float(r["interaction"]),d-c)
            self.assertAlmostEqual(float(r["late_given_early"])-float(r["late_alone"]),float(r["interaction"]))
            if r["metric"]=="red_gain":
                self.assertAlmostEqual((b-a)/(d-a),float(r["retention"]))
        for r in read_csv(DATA/"reverse.csv"):
            odd,even=float(r["odd"]),float(r["even"])
            self.assertAlmostEqual(float(r["plus_vs_zero"]),odd+even)
            self.assertAlmostEqual(float(r["minus_vs_zero"]),even-odd)
        for r in read_csv(DATA/"pairs.csv"):
            self.assertEqual(abs(1-float(r["net_ratio"]))<=TOL,r["match"]=="True")

    def test_07_wording(self):
        m=load(DATA/"prompts.json")
        self.assertEqual(m["nfe"],10)
        self.assertTrue(m["white_embedding_exact"])
        self.assertEqual(sha(DATA/"prompts.npz"),m["sha256"])
        self.assertEqual(sha(R3/"calls.npz"),m["trace_sha256"])
        for r in read_csv(DATA/"prompts.csv"):
            self.assertLess(abs(float(r["closure"])),1e-6)
            rec=row(DATA/"direction_energy.csv",step=r["step"])
            self.assertAlmostEqual(float(rec["background"]),float(r["old_outside"]))

    def test_08_independent(self):
        scenes=read_csv(VAL/"sources.csv")
        setup=load(DATA/"setup.json")
        self.assertEqual(len(read_csv(VAL/"videos.csv")),60)
        self.assertEqual(len(read_csv(VAL/"pairs.csv")),40)
        self.assertEqual(len(read_csv(VAL/"sensitivity.csv")),32)
        for arm in ("mask","fixed","stop","transfer"):
            primary=row(VAL/"sensitivity.csv",arm=arm,criterion="net",tolerance="0.05")
            expected=[r["scene"] for r in scenes if r[arm+"_match"]=="True"]
            self.assertEqual(primary["scenes"].split(),expected)
            self.assertEqual(int(primary["matched"]),len(expected))
        count=load(VAL/"summary.json")
        self.assertEqual(count["new_calls"]+count["transfer_calls"]+count["source_generation_calls"]+
            load(DATA/"prompts.json")["nfe"]+load(DATA/"summary.json")["new_video_calls"],2523)
        self.assertEqual([r["scene"] for r in scenes],RULE["inputs"])
        self.assertEqual(len({r["source_hash"] for r in scenes}|{setup["source_sha256"]}),6)
        for r in scenes:
            folder=VAL/r["scene"]
            doc=load(folder/"arms/trace.json")
            cov=doc["support"]
            event=next((i for i,v in enumerate(cov) if i>=2 and v>.6*(cov[0]+cov[1])),None)
            self.assertEqual(event,doc["event"])
            self.assertEqual(doc["protocol"],sha(HERE/"protocol.json"))
            self.assertEqual(doc["noise"],setup["noise_sha256"])
            self.assertEqual((doc["arms"]["W0"]["standalone"],doc["arms"]["T2"]["standalone"],
                doc["arms"]["fixed"]["standalone"]),(40,60,44))
            self.assertEqual(doc["arms"]["stop"]["standalone"],60 if event is None else 41+event)
            self.assertEqual(doc["total_calls"],sum(t["new_calls"] for t in doc["arms"].values()))
            extra=load(folder/"arms/transfer.json")
            self.assertEqual((extra["eta"],extra["first_off"],extra["new_calls"]),(2.8375,4,44))
            self.assertTrue(all(doc[k]==extra[k] for k in ("noise","source","control")))
            self.assertEqual(sha(folder/"roi.npy"),r["roi_hash"])
            self.assertEqual(digest(np.load(folder/"src.npy")),doc["source"])
            roi=np.load(folder/"roi.npy")
            self.assertTrue(roi.reshape(17,-1).any(axis=1).all())
            for k in RULE["arms"]+["transfer"]:
                rec=doc["arms"][k] if k!="transfer" else extra
                y=np.load(folder/"arms"/(k+".npy"))
                self.assertEqual(digest(y),rec["rgb"])
                if rec["alias"]: self.assertEqual(rec["rgb"],doc["arms"][rec["alias"]]["rgb"])
                for ref,path in (("source","src.npy"),("white","arms/W0.npy")):
                    pixel_check(self,np.load(folder/path),y,roi,
                        row(VAL/"videos.csv",scene=r["scene"],reference=ref,arm=k))

    def test_09_media(self):
        self.assertEqual(len(list(HERE.rglob("*.mp4"))),65)
        for f in sorted(HERE.rglob("*.mp4")):
            with closing(imageio_ffmpeg.read_frames(str(f))) as frames:
                meta=next(frames)
                self.assertAlmostEqual(meta["fps"],12)
                self.assertEqual(sum(1 for _ in frames),17,str(f))
        for path in (DATA/"summary.png",DATA/"residual_maps.png",VAL/"outlines.png",VAL/"comparison.png"):
            with Image.open(path) as img: img.verify()


if __name__=="__main__":
    unittest.main(verbosity=2)
